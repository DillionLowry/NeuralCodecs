using Microsoft.ML.OnnxRuntime;
using System.Buffers;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Container for pre-computed embeddings and masks for Talker model input.
    /// </summary>
    public class TalkerInputs : IDisposable
    {
        /// <summary>Input embeddings tensor [B, S, D] (float).</summary>
        public OrtValue InputsEmbeds { get; set; }  // float [B, S, D]
        /// <summary>Attention mask tensor [B, S] (long).</summary>
        public OrtValue AttentionMask { get; set; }  // long  [B, S]
        /// <summary>Trailing text hidden states [B, T, D] (float).</summary>
        public OrtValue TrailingTextHidden { get; set; } // float [B, T, D]
        /// <summary>TTS padding embedding [B, 1, D] (float).</summary>
        public OrtValue TtsPadEmbed { get; set; }  // float [B, 1, D]

        /// <summary>
        /// Disposes all OrtValue tensors.
        /// </summary>
        public void Dispose()
        {
            InputsEmbeds?.Dispose();
            AttentionMask?.Dispose();
            TrailingTextHidden?.Dispose();
            TtsPadEmbed?.Dispose();
        }
    }

    /// <summary>
    /// Constructs embeddings and tensors for Talker model input from text and codec data.
    /// </summary>
    public static class InputBuilder
    {
        // Reusable 3-element array for the TTS special-token embed call [bos, eos, pad].
        // Written once per BuildTalkerInputsNp call before the per-sample loop;
        // values are config-dependent so we can't make it static, but allocating once
        // per outer call (vs. once per sample) eliminates B-1 redundant allocations.
        // Not thread-safe by design — InputBuilder is stateless/static otherwise.
        private static readonly long[] _ttsSpecialBuf = new long[3];

        /// <summary>
        /// Constructs complete Talker input tensors from text and codec data.
        /// </summary>
        /// <param name="config">Model configuration.</param>
        /// <param name="embeddings">Text and codec embedding projectors.</param>
        /// <param name="inputIds">Text token IDs per batch element.</param>
        /// <param name="instructIds">Instruction token IDs per batch element.</param>
        /// <param name="refIds">Reference audio token IDs per batch element.</param>
        /// <param name="voiceClonePrompt">Voice cloning data (speaker embeddings and reference codes).</param>
        /// <param name="languages">Language codes per batch element.</param>
        /// <param name="speakers">Speaker IDs per batch element.</param>
        /// <param name="nonStreamingMode">If true, uses non-streaming generation setup.</param>
        /// <returns>Container with prepared embeddings and attention masks.</returns>
        public static TalkerInputs BuildTalkerInputsNp(
            ModelConfig config,
            TalkerEmbeddings embeddings,
            List<long[]> inputIds,
            List<long[]> instructIds,
            List<long[]> refIds,
            VoiceClonePrompt voiceClonePrompt,
            List<string> languages,
            List<string> speakers,
            bool nonStreamingMode)
        {
            int B = inputIds.Count;
            if (speakers == null) speakers = new List<string>(new string[B]);

            var seqList = new (OrtValue embed, int seqLen, int D)[B];
            var trailList = new (OrtValue embed, int seqLen)[B];
            var padEmbList = new OrtValue[B];

            // Fill special-token buffer once for all samples in this batch.
            // Same config values every iteration — no reason to re-allocate.
            _ttsSpecialBuf[0] = config.TtsBosTokenId;
            _ttsSpecialBuf[1] = config.TtsEosTokenId;
            _ttsSpecialBuf[2] = config.TtsPadTokenId;

            for (int idx = 0; idx < B; idx++)
            {
                var ids = inputIds[idx];
                var language = languages[idx];
                var speaker = speakers[idx];

                // Single TextProject call for [bos, eos, pad] — reuses _ttsSpecialBuf.
                // MakeIds2D pins the array for the duration of the Run call inside
                // TextProject, after which the OrtValue is disposed — safe to reuse.
                using var ttsSpecialOrt = MakeIds2D(_ttsSpecialBuf, 1, 3);
                using var ttsEmbedsFull = embeddings.TextProject(ttsSpecialOrt);

                var fullInfo = ttsEmbedsFull.GetTensorTypeAndShape();
                int D = (int)fullInfo.Shape[2];

                var ttsBosEmbed = TalkerEmbeddings.SliceSeqOrt(ttsEmbedsFull, 0, 1);
                var ttsEosEmbed = TalkerEmbeddings.SliceSeqOrt(ttsEmbedsFull, 1, 2);
                var ttsPadEmbed = TalkerEmbeddings.SliceSeqOrt(ttsEmbedsFull, 2, 3);
                padEmbList[idx] = ttsPadEmbed;

                ttsEmbedsFull.Dispose();

                bool speakerEmbedOwned = false;
                OrtValue speakerEmbed = null;

                if (voiceClonePrompt == null)
                {
                    if (!string.IsNullOrEmpty(speaker) &&
                        config.Talker.SpkId.TryGetValue(speaker.ToLower(), out int spkId))
                    {
                        using var spkOrt = MakeIds2DSmall(spkId, 1, 1);
                        speakerEmbed = embeddings.CodecEmbed(spkOrt);
                        speakerEmbedOwned = true;
                    }
                }
                else if (voiceClonePrompt.XVectorOnlyMode[idx] || voiceClonePrompt.IclMode[idx])
                {
                    // BUG FIX: original code copied the float[] into a flat array and used it
                    // as-is. CreateTensorValueFromMemory *pins* the caller's array — if the
                    // caller reuses or modifies that float[] between generations the OrtValue
                    // will see stale/corrupt data.  Copy into a fresh ORT-allocated buffer so
                    // this OrtValue owns its own data and is independent of the caller.
                    var spk = voiceClonePrompt.RefSpkEmbedding[idx].GetTensorMutableDataAsSpan<float>();
                    speakerEmbed = OrtTensor.AllocFloat([1, 1, spk.Length]);
                    spk.CopyTo(speakerEmbed.GetTensorMutableDataAsSpan<float>());
                    speakerEmbedOwned = true;
                }

                // Language and dialect handling
                int? languageId = null;
                if (!string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase) &&
                    config.Talker.CodecLanguageId.TryGetValue(language.ToLower(), out int langVal))
                    languageId = langVal;

                if ((string.Equals(language, "chinese", StringComparison.OrdinalIgnoreCase) ||
                     string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase)) &&
                    !string.IsNullOrEmpty(speaker) &&
                    config.Talker.SpkIsDialect.TryGetValue(speaker.ToLower(), out var dialectObj) &&
                    dialectObj is bool db && !db)
                {
                    if (config.Talker.CodecLanguageId.TryGetValue("chinese", out int dId))
                        languageId = dId;
                }

                // Build codec prefix — use MakeIds2DSmall for constant small arrays
                // to avoid allocating a new long[] for each embed call.
                OrtValue ce0;
                if (languageId.HasValue)
                {
                    // 4-element prefix: [thinkId, thinkBosId, langId, thinkEosId]
                    using var cp0Ort = MakeIds2DFromSpan([
                        config.Talker.CodecThinkId,
                        config.Talker.CodecThinkBosId,
                        languageId.Value,
                        config.Talker.CodecThinkEosId],
                        1, 4);
                    ce0 = embeddings.CodecEmbed(cp0Ort);
                }
                else
                {
                    // 3-element prefix: [nothinkId, thinkBosId, thinkEosId]
                    using var cp0Ort = MakeIds2DFromSpan([
                        config.Talker.CodecNothinkId,
                        config.Talker.CodecThinkBosId,
                        config.Talker.CodecThinkEosId],
                        1, 3);
                    ce0 = embeddings.CodecEmbed(cp0Ort);
                }

                using var cp1Ort = MakeIds2DFromSpan(
                    [config.Talker.CodecPadId, config.Talker.CodecBosId],
                    1, 2);
                var ce1 = embeddings.CodecEmbed(cp1Ort);

                OrtValue codecEmb;
                if (speakerEmbed == null)
                    codecEmb = TalkerEmbeddings.ConcatSeqOrt([ce0, ce1]);
                else
                {
                    codecEmb = TalkerEmbeddings.ConcatSeqOrt([ce0, speakerEmbed, ce1]);
                    if (speakerEmbedOwned) speakerEmbed.Dispose();
                }
                ce0.Dispose(); ce1.Dispose();

                var ceInfo = codecEmb.GetTensorTypeAndShape();
                int codecEmbSeq = (int)ceInfo.Shape[1];
                int padRepeat = codecEmbSeq - 2;

                using var roleOrt = MakeIds2DOffset(ids, 0, 3);
                var roleEmb = embeddings.TextProject(roleOrt);

                using var padBlock = TalkerEmbeddings.RepeatSeqOrt(ttsPadEmbed, padRepeat);
                using var padBos = TalkerEmbeddings.ConcatSeqOrt([padBlock, ttsBosEmbed]);
                using var codecHead = TalkerEmbeddings.SliceSeqOrt(codecEmb, 0, codecEmbSeq - 1);
                using var talkerEmbed = TalkerEmbeddings.AddOrt(padBos, codecHead);

                OrtValue talkerInput;
                using (roleEmb)
                    talkerInput = TalkerEmbeddings.ConcatSeqOrt([roleEmb, talkerEmbed]);
                int talkerInputSeq = 3 + padRepeat + 1;
                ttsBosEmbed.Dispose();

                OrtValue finalEmbed;
                int finalEmbedSeq;
                OrtValue trailEmbed;
                int trailSeq;

                if (voiceClonePrompt?.RefCode[idx] != null && voiceClonePrompt.IclMode[idx])
                {
                    if (refIds == null || refIds[idx] == null)
                        throw new InvalidOperationException("ref_text required for ICL mode");

                    var (iclOrt, iclS, trailOrt, trailS) = GenerateIclPrompt(
                        embeddings, config,
                        ids, 3, ids.Length - 5,
                        refIds[idx], 3, refIds[idx].Length - 2,
                        voiceClonePrompt.RefCode[idx],
                        ttsPadEmbed, ttsEosEmbed,
                        nonStreamingMode, D);

                    finalEmbed = TalkerEmbeddings.ConcatSeqOrt([talkerInput, iclOrt]);
                    finalEmbedSeq = talkerInputSeq + iclS;
                    trailEmbed = trailOrt;
                    trailSeq = trailS;
                    talkerInput.Dispose();
                    iclOrt.Dispose();
                }
                else
                {
                    using var tf1Ort = MakeIds2DOffset(ids, 3, 4);
                    using var tf1Emb = embeddings.TextProject(tf1Ort);
                    using var codecTail = TalkerEmbeddings.SliceSeqOrt(codecEmb, codecEmbSeq - 1, codecEmbSeq);
                    using var ttsFirst = TalkerEmbeddings.AddOrt(tf1Emb, codecTail);

                    if (nonStreamingMode)
                    {
                        using var trimmed = TalkerEmbeddings.SliceSeqOrt(talkerInput, 0, talkerInputSeq - 1);
                        talkerInput.Dispose();

                        int textTailLen = ids.Length - 8;
                        using var ttOrt = MakeIds2DOffset(ids, 3, 3 + textTailLen);
                        using var ttEmb = embeddings.TextProject(ttOrt);
                        using var textTailWithEos = TalkerEmbeddings.ConcatSeqOrt([ttEmb, ttsEosEmbed]);

                        // Embed a single pad token then repeat — avoids allocating
                        // a long[textTailLen+1] array just to fill with a constant.
                        using var singlePadEmb = EmbedConstantPad(embeddings, config, ttsPadEmbed);
                        using var padIdsEmb = TalkerEmbeddings.RepeatSeqOrt(singlePadEmb, textTailLen + 1);
                        using var textTailAdded = TalkerEmbeddings.AddOrt(textTailWithEos, padIdsEmb);

                        using var bosIdOrt = MakeIds2DFromSpan(
                            [config.Talker.CodecBosId], 1, 1);
                        using var bosEmb = embeddings.CodecEmbed(bosIdOrt);
                        using var bosBlock = TalkerEmbeddings.AddOrt(ttsPadEmbed, bosEmb);

                        finalEmbed = TalkerEmbeddings.ConcatSeqOrt([trimmed, textTailAdded, bosBlock]);
                        finalEmbedSeq = talkerInputSeq - 1 + textTailLen + 1 + 1;
                        trailEmbed = OrtTensor.CloneFloat(ttsPadEmbed);
                        trailSeq = 1;
                    }
                    else
                    {
                        int tailLen = ids.Length - 5 - 4;
                        using var tailOrt = MakeIds2DOffset(ids, 4, ids.Length - 5);
                        using var tailEmb = embeddings.TextProject(tailOrt);

                        trailEmbed = TalkerEmbeddings.ConcatSeqOrt([tailEmb, ttsEosEmbed]);
                        trailSeq = tailLen + 1;
                        finalEmbed = TalkerEmbeddings.ConcatSeqOrt([talkerInput, ttsFirst]);
                        finalEmbedSeq = talkerInputSeq + 1;
                        talkerInput.Dispose();
                    }
                }

                codecEmb.Dispose();
                ttsEosEmbed.Dispose();

                if (instructIds != null && idx < instructIds.Count && instructIds[idx] is { } inst)
                {
                    using var instOrt = MakeIds2D(inst, 1, inst.Length);
                    using var instEmb = embeddings.TextProject(instOrt);
                    var prev = finalEmbed;
                    finalEmbed = TalkerEmbeddings.ConcatSeqOrt([instEmb, prev]);
                    finalEmbedSeq += inst.Length;
                    prev.Dispose();
                }

                seqList[idx] = (finalEmbed, finalEmbedSeq, D);
                trailList[idx] = (trailEmbed, trailSeq);
            }

            // Batch and left-pad
            int maxSeq = 0, maxTrail = 0;
            int hidDim = seqList[0].D;
            for (int i = 0; i < B; i++)
            {
                if (seqList[i].seqLen > maxSeq) maxSeq = seqList[i].seqLen;
                if (trailList[i].seqLen > maxTrail) maxTrail = trailList[i].seqLen;
            }


            // BUG FIX: AllocFloat/AllocLong via CreateAllocatedTensorValue does NOT guarantee
            // zero-initialisation of the underlying native buffer.  The original code used
            // 'new float[]' / 'new long[]' which are always zero-initialised by the CLR.
            // We must explicitly zero the ORT buffers before writing partial data into them,
            // otherwise padding regions contain whatever junk was in the native allocator's
            // memory — corrupting the attention mask and embed padding.
            var paddedEmbed = OrtTensor.AllocFloat([B, maxSeq, hidDim]);
            var attnMask = OrtTensor.AllocLong([B, maxSeq]);
            var paddedTrail = OrtTensor.AllocFloat([B, maxTrail, hidDim]);
            var batchPadEmb = OrtTensor.AllocFloat([B, 1, hidDim]);

            var embedSpan = paddedEmbed.GetTensorMutableDataAsSpan<float>();
            var maskSpan = attnMask.GetTensorMutableDataAsSpan<long>();
            var trailSpan = paddedTrail.GetTensorMutableDataAsSpan<float>();
            var padSpan = batchPadEmb.GetTensorMutableDataAsSpan<float>();
            embedSpan.Clear();
            maskSpan.Clear();
            trailSpan.Clear();
            padSpan.Clear();

            for (int i = 0; i < B; i++)
            {
                var (seqOrt, seqLen, _) = seqList[i];
                int padLeft = maxSeq - seqLen;

                seqOrt.GetTensorDataAsSpan<float>()
                      .CopyTo(embedSpan.Slice((i * maxSeq + padLeft) * hidDim, seqLen * hidDim));
                maskSpan.Slice(i * maxSeq + padLeft, seqLen).Fill(1L);
                seqOrt.Dispose();

                var (trailOrt, tLen) = trailList[i];
                trailOrt.GetTensorDataAsSpan<float>()
                        .CopyTo(trailSpan.Slice(i * maxTrail * hidDim, tLen * hidDim));

                var padSrc = padEmbList[i].GetTensorDataAsSpan<float>();
                for (int t = tLen; t < maxTrail; t++)
                    padSrc.CopyTo(trailSpan.Slice((i * maxTrail + t) * hidDim, hidDim));

                trailOrt.Dispose();

                padSrc.CopyTo(padSpan.Slice(i * hidDim, hidDim));
                padEmbList[i].Dispose();
            }

            return new TalkerInputs
            {
                InputsEmbeds = paddedEmbed,
                AttentionMask = attnMask,
                TrailingTextHidden = paddedTrail,
                TtsPadEmbed = batchPadEmb
            };
        }

        private static (OrtValue iclOrt, int iclSeq, OrtValue trailOrt, int trailSeq)
            GenerateIclPrompt(
                TalkerEmbeddings embeddings,
                ModelConfig config,
                long[] ids, int textStart, int textEnd,
                long[] refIds, int refStart, int refEnd,
                (long[] Data, int Frames, int Groups) refCode,
                OrtValue ttsPadEmbed,
                OrtValue ttsEosEmbed,
                bool nonStreamingMode,
                int D)
        {
            int textLen = textEnd - textStart;
            int refLen = refEnd - refStart;

            var concatIds = new long[refLen + textLen];
            Array.Copy(refIds, refStart, concatIds, 0, refLen);
            Array.Copy(ids, textStart, concatIds, refLen, textLen);

            using var concatOrt = MakeIds2D(concatIds, 1, concatIds.Length);
            using var textEmb = embeddings.TextProject(concatOrt);
            var textWithEos = TalkerEmbeddings.ConcatSeqOrt([textEmb, ttsEosEmbed]);
            int textSeq = concatIds.Length + 1;

            int numGroups = refCode.Groups;
            int refFrames = refCode.Frames;

            // Accumulate all codec group embeds into one ORT-allocated [1, refFrames, D] buffer.
            // BUG FIX: the previous version allocated a managed float[] codecSum then copied it
            // into a second array (codecSumReshaped) — that double copy was unnecessary.
            // Now we allocate once and accumulate directly.
            var codecSumOrt = OrtTensor.AllocFloat([1, refFrames, D]);
            // Must zero explicitly — AllocFloat does not guarantee zeroed memory.
            codecSumOrt.GetTensorMutableDataAsSpan<float>().Clear();
            var sumSpan = codecSumOrt.GetTensorMutableDataAsSpan<float>();

            // Rent a column-extraction buffer from ArrayPool — avoids one new long[refFrames]
            // allocation per group (numGroups iterations, potentially large refFrames).
            long[] colRent = ArrayPool<long>.Shared.Rent(refFrames);
            try
            {
                for (int g = 0; g < numGroups; g++)
                {
                    // Extract column g from the row-major [refFrames, numGroups] codes array
                    for (int row = 0; row < refFrames; row++)
                        colRent[row] = refCode.Data[row * numGroups + g];

                    // MakeIds2D pins colRent for the duration of the embed Run call.
                    // We pass the rented array with the exact logical length — ORT only
                    // reads rows×cols elements, so the over-allocation from Rent is safe.
                    using var colOrt = MakeIds2D(colRent, refFrames, 1);
                    using var embOrt = g == 0
                        ? embeddings.CodecEmbed(colOrt)
                        : embeddings.CodePredictorEmbed(colOrt, g - 1);

                    var embSpan = embOrt.GetTensorDataAsSpan<float>();
                    for (int k = 0; k < sumSpan.Length; k++)
                        sumSpan[k] += embSpan[k];
                }
            }
            finally
            {
                ArrayPool<long>.Shared.Return(colRent);
            }

            using var bosIdOrt = MakeIds2DFromSpan(
                [config.Talker.CodecBosId], 1, 1);
            using var bosEmb = embeddings.CodecEmbed(bosIdOrt);
            var codecFull = TalkerEmbeddings.ConcatSeqOrt([bosEmb, codecSumOrt]);
            codecSumOrt.Dispose();
            int codecSeq = 1 + refFrames;

            if (nonStreamingMode)
            {
                int padN = textSeq;

                // Embed a single pad token and repeat instead of allocating long[padN].
                using var singlePadEmb = EmbedConstantPad(embeddings, config, ttsPadEmbed);
                using var padIdsEmb = TalkerEmbeddings.RepeatSeqOrt(singlePadEmb, padN);
                using var textPadded = TalkerEmbeddings.AddOrt(textWithEos, padIdsEmb);
                textWithEos.Dispose();

                OrtValue codecForAdd;
                if (codecSeq < textSeq)
                {
                    int padCount = textSeq - codecSeq;
                    using var padBlk = TalkerEmbeddings.RepeatSeqOrt(ttsPadEmbed, padCount);
                    codecForAdd = TalkerEmbeddings.ConcatSeqOrt([codecFull, padBlk]);
                    codecFull.Dispose();
                }
                else { codecForAdd = codecFull; }

                var iclOrt = TalkerEmbeddings.AddOrt(textPadded, codecForAdd);
                codecForAdd.Dispose();
                return (iclOrt, textSeq, OrtTensor.CloneFloat(ttsPadEmbed), 1);
            }

            if (textSeq > codecSeq)
            {
                using var textHead = TalkerEmbeddings.SliceSeqOrt(textWithEos, 0, codecSeq);
                var iclOrt = TalkerEmbeddings.AddOrt(textHead, codecFull);
                var trailOrt = TalkerEmbeddings.SliceSeqOrt(textWithEos, codecSeq, textSeq);
                textWithEos.Dispose(); codecFull.Dispose();
                return (iclOrt, codecSeq, trailOrt, textSeq - codecSeq);
            }
            else
            {
                OrtValue textPadded;
                int padCount = codecSeq - textSeq;
                if (padCount > 0)
                {
                    using var padBlk = TalkerEmbeddings.RepeatSeqOrt(ttsPadEmbed, padCount);
                    textPadded = TalkerEmbeddings.ConcatSeqOrt([textWithEos, padBlk]);
                    textWithEos.Dispose();
                }
                else { textPadded = textWithEos; }

                var iclOrt = TalkerEmbeddings.AddOrt(textPadded, codecFull);
                textPadded.Dispose(); codecFull.Dispose();
                return (iclOrt, codecSeq, OrtTensor.CloneFloat(ttsPadEmbed), 1);
            }
        }

        // Utilities

        /// <summary>
        /// Embeds a single CodecPad token and returns a [1, 1, D] OrtValue.
        /// Used in place of allocating a long[N] constant array when we only need
        /// a repeated pad embed — caller repeats via RepeatSeqOrt.
        /// </summary>
        private static OrtValue EmbedConstantPad(
            TalkerEmbeddings embeddings, ModelConfig config, OrtValue ttsPadEmbed)
        {
            using var padIdOrt = MakeIds2DFromSpan(
                [config.Talker.CodecPadId], 1, 1);
            return embeddings.CodecEmbed(padIdOrt);
        }

        /// <summary>
        /// Creates an ORT-allocated [rows, cols] int64 tensor from a stackalloc span.
        /// Copies the span into ORT-owned memory — safe for stack-allocated sources
        /// and avoids pinning a managed array for small constant-size id sequences.
        /// </summary>
        internal static OrtValue MakeIds2DFromSpan(ReadOnlySpan<long> ids, int rows, int cols)
        {
            var ort = OrtTensor.AllocLong([rows, cols]);
            ids.CopyTo(ort.GetTensorMutableDataAsSpan<long>());
            return ort;
        }

        /// <summary>
        /// Creates a [rows, cols] int64 OrtValue that pins the provided flat array.
        /// Use only when the array is managed and its lifetime covers the ORT run.
        /// </summary>
        internal static OrtValue MakeIds2D(long[] flat, int rows, int cols)
        {
            if (flat.Length < rows * cols)
                throw new ArgumentException($"MakeIds2D: need {rows * cols}, got {flat.Length}");
            return OrtTensor.FromLong(flat, [rows, cols]);
        }

        /// <summary>
        /// Creates a [1, end-start] int64 OrtValue by copying a sub-range of
        /// <paramref name="src"/> into an ORT-allocated buffer.
        /// ORT-allocated memory is used so no managed array is pinned.
        /// </summary>
        private static OrtValue MakeIds2DOffset(long[] src, int start, int end)
        {
            int len = end - start;
            var ort = OrtTensor.AllocLong([1, len]);
            new ReadOnlySpan<long>(src, start, len)
                .CopyTo(ort.GetTensorMutableDataAsSpan<long>());
            return ort;
        }

        /// <summary>Single scalar id as a [1, 1] int64 ORT-allocated tensor.</summary>
        private static OrtValue MakeIds2DSmall(long id, int rows, int cols)
        {
            var ort = OrtTensor.AllocLong([rows, cols]);
            ort.GetTensorMutableDataAsSpan<long>().Fill(id);
            return ort;
        }
    }
}