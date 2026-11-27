using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Container for pre-computed embeddings and masks for Talker model input.
    /// </summary>
    public class TalkerInputs : IDisposable
    {
        /// <summary>Input embeddings tensor [B, S, D] (float).</summary>
        public required OrtValue InputsEmbeds { get; init; }  // float [B, S, D]
        /// <summary>Attention mask tensor [B, S] (long).</summary>
        public required OrtValue AttentionMask { get; init; }  // long  [B, S]
        /// <summary>Trailing text hidden states [B, T, D] (float).</summary>
        public required OrtValue TrailingTextHidden { get; init; } // float [B, T, D]
        /// <summary>TTS padding embedding [B, 1, D] (float).</summary>
        public required OrtValue TtsPadEmbed { get; init; }  // float [B, 1, D]

        /// <summary>
        /// Disposes all OrtValue tensors.
        /// </summary>
        public void Dispose()
        {
            InputsEmbeds.Dispose();
            AttentionMask.Dispose();
            TrailingTextHidden.Dispose();
            TtsPadEmbed.Dispose();
        }
    }

    /// <summary>
    /// Constructs embeddings and tensors for Talker model input from text and codec data.
    /// </summary>
    public static class InputBuilder
    {
        /// <summary>
        /// Constructs complete Talker input tensors from text and codec data.
        /// </summary>
        /// <param name="config">Model configuration.</param>
        /// <param name="embeddings">Text and codec embedding projectors.</param>
        /// <param name="inputIds">Text token IDs per batch element.</param>
        /// <param name="instructIds">Instruction token IDs per batch element, or null. A null element has no instruction.</param>
        /// <param name="refIds">Reference text token IDs per batch element, or null. Required for items in ICL mode.</param>
        /// <param name="voiceClonePrompt">Voice cloning data (speaker embeddings and reference codes), or null.</param>
        /// <param name="languages">Language codes per batch element.</param>
        /// <param name="speakers">Speaker IDs per batch element, or null. A null element uses no built-in speaker.</param>
        /// <param name="nonStreamingMode">If true, uses non-streaming generation setup.</param>
        /// <returns>Container with prepared embeddings and attention masks.</returns>
        public static TalkerInputs BuildTalkerInputsNp(
            Qwen3TTSConfig config,
            ITalkerEmbeddings embeddings,
            IReadOnlyList<long[]> inputIds,
            IReadOnlyList<long[]?>? instructIds,
            IReadOnlyList<long[]?>? refIds,
            VoiceClonePrompt? voiceClonePrompt,
            IReadOnlyList<string> languages,
            IReadOnlyList<string?>? speakers,
            bool nonStreamingMode)
        {
            var scope = new OrtValueScope();
            try
            {
                int B = inputIds.Count;

                var seqList = new (OrtValue embed, int seqLen, int D)[B];
                var trailList = new (OrtValue embed, int seqLen)[B];
                var padEmbList = new OrtValue[B];

                // Special-token IDs [bos, eos, pad], shared by every sample in this batch.
                long[] ttsSpecialIds = [config.TtsBosTokenId, config.TtsEosTokenId, config.TtsPadTokenId];

                for (int idx = 0; idx < B; idx++)
                {
                    var ids = inputIds[idx];
                    var language = languages[idx];
                    var speaker = speakers != null && idx < speakers.Count ? speakers[idx] : null;

                    // Single TextProject call for [bos, eos, pad].
                    // MakeIds2D pins the array for the duration of the Run call inside
                    // TextProject, after which the OrtValue is disposed — safe to reuse.
                    using var ttsSpecialOrt = MakeIds2D(ttsSpecialIds, 1, 3);
                    using var ttsEmbedsFull = embeddings.TextProject(ttsSpecialOrt);

                    var fullInfo = ttsEmbedsFull.GetTensorTypeAndShape();
                    int D = (int)fullInfo.Shape[2];

                    var ttsBosEmbed = scope.Own(TalkerEmbeddings.SliceSeqOrt(ttsEmbedsFull, 0, 1));
                    var ttsEosEmbed = scope.Own(TalkerEmbeddings.SliceSeqOrt(ttsEmbedsFull, 1, 2));
                    var ttsPadEmbed = scope.Own(TalkerEmbeddings.SliceSeqOrt(ttsEmbedsFull, 2, 3));
                    padEmbList[idx] = ttsPadEmbed;

                    ttsEmbedsFull.Dispose();

                    bool speakerEmbedOwned = false;
                    OrtValue? speakerEmbed = null;

                    var clone = voiceClonePrompt != null &&
                        (voiceClonePrompt.XVectorOnlyMode[idx] || voiceClonePrompt.IclMode[idx])
                        ? voiceClonePrompt
                        : null;

                    if (clone == null)
                    {
                        if (!string.IsNullOrEmpty(speaker) &&
                            config.Talker.SpkId != null &&
                            config.Talker.SpkId.TryGetValue(speaker.ToLower(), out int spkId))
                        {
                            using var spkOrt = MakeIds2DSmall(spkId, 1, 1);
                            speakerEmbed = scope.Own(embeddings.CodecEmbed(spkOrt));
                            speakerEmbedOwned = true;
                        }
                    }
                    else
                    {
                        // CreateTensorValueFromMemory would pin the array, allowing the user
                        // to modify it between calls, so copy it into a new OrtValue instead.
                        var refEmbedding = clone.RefSpkEmbedding[idx]
                            ?? throw new InvalidOperationException($"Item {idx} uses a cloned voice but has no speaker embedding.");
                        var spk = refEmbedding.GetTensorMutableDataAsSpan<float>();
                        speakerEmbed = scope.Own(OrtTensor.AllocFloat([1, 1, spk.Length]));
                        spk.CopyTo(speakerEmbed.GetTensorMutableDataAsSpan<float>());
                        speakerEmbedOwned = true;
                    }

                    // Language and dialect handling
                    int? languageId = null;
                    if (!string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase) &&
                        config.Talker.CodecLanguageId?.TryGetValue(language.ToLowerInvariant(), out int langVal) == true)
                        languageId = langVal;

                    if ((string.Equals(language, "chinese", StringComparison.OrdinalIgnoreCase) ||
                         string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase)) &&
                        !string.IsNullOrEmpty(speaker) &&
                        config.Talker.SpkIsDialect?.TryGetValue(speaker.ToLower(), out var dialectObj) == true &&
                        dialectObj is string dialect &&
                        config.Talker.CodecLanguageId?.TryGetValue(dialect.ToLowerInvariant(), out int dialectId) == true)
                    {
                        // spk_is_dialect holds false for standard speakers, or the dialect's language key.
                        languageId = dialectId;
                    }

                    // Build codec prefix - use MakeIds2DSmall for constant small arrays to avoid
                    // allocating a new long[] for each embed call.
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
                        ce0 = scope.Own(embeddings.CodecEmbed(cp0Ort));
                    }
                    else
                    {
                        // 3-element prefix: [nothinkId, thinkBosId, thinkEosId]
                        using var cp0Ort = MakeIds2DFromSpan([
                            config.Talker.CodecNothinkId,
                            config.Talker.CodecThinkBosId,
                            config.Talker.CodecThinkEosId],
                            1, 3);
                        ce0 = scope.Own(embeddings.CodecEmbed(cp0Ort));
                    }

                    using var cp1Ort = MakeIds2DFromSpan(
                        [config.Talker.CodecPadId, config.Talker.CodecBosId],
                        1, 2);
                    var ce1 = scope.Own(embeddings.CodecEmbed(cp1Ort));

                    OrtValue codecEmb;
                    if (speakerEmbed == null)
                        codecEmb = scope.Own(TalkerEmbeddings.ConcatSeqOrt([ce0, ce1]));
                    else
                    {
                        codecEmb = scope.Own(TalkerEmbeddings.ConcatSeqOrt([ce0, speakerEmbed, ce1]));
                        if (speakerEmbedOwned) speakerEmbed.Dispose();
                    }
                    ce0.Dispose(); ce1.Dispose();

                    var ceInfo = codecEmb.GetTensorTypeAndShape();
                    int codecEmbSeq = (int)ceInfo.Shape[1];
                    int padRepeat = codecEmbSeq - 2;

                    using var roleOrt = MakeIds2DOffset(ids, 0, 3);
                    var roleEmb = scope.Own(embeddings.TextProject(roleOrt));

                    using var padBlock = TalkerEmbeddings.RepeatSeqOrt(ttsPadEmbed, padRepeat);
                    using var padBos = TalkerEmbeddings.ConcatSeqOrt([padBlock, ttsBosEmbed]);
                    using var codecHead = TalkerEmbeddings.SliceSeqOrt(codecEmb, 0, codecEmbSeq - 1);
                    using var talkerEmbed = TalkerEmbeddings.AddOrt(padBos, codecHead);

                    OrtValue talkerInput;
                    using (roleEmb)
                        talkerInput = scope.Own(TalkerEmbeddings.ConcatSeqOrt([roleEmb, talkerEmbed]));
                    int talkerInputSeq = 3 + padRepeat + 1;
                    ttsBosEmbed.Dispose();

                    OrtValue finalEmbed;
                    int finalEmbedSeq;
                    OrtValue trailEmbed;
                    int trailSeq;

                    if (clone != null && clone.IclMode[idx] && clone.RefCode[idx].Data != null)
                    {
                        if (refIds == null || idx >= refIds.Count || refIds[idx] is not { } refTextIds)
                            throw new InvalidOperationException("ref_text required for ICL mode");

                        var (iclOrt, iclS, trailOrt, trailS) = GenerateIclPrompt(
                            embeddings, config,
                            ids, 3, ids.Length - 5,
                            refTextIds, 3, refTextIds.Length - 2,
                            clone.RefCode[idx],
                            ttsPadEmbed, ttsEosEmbed,
                            nonStreamingMode, D);

                        scope.Own(iclOrt);
                        scope.Own(trailOrt);
                        finalEmbed = scope.Own(TalkerEmbeddings.ConcatSeqOrt([talkerInput, iclOrt]));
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
                            // The whole header stays: its last position carries tts_bos.
                            using var header = talkerInput;

                            int textTailLen = ids.Length - 8;
                            using var ttOrt = MakeIds2DOffset(ids, 3, 3 + textTailLen);
                            using var ttEmb = embeddings.TextProject(ttOrt);
                            using var textTailWithEos = TalkerEmbeddings.ConcatSeqOrt([ttEmb, ttsEosEmbed]);

                            // Embed a single pad token then repeat - avoids allocating a
                            // long[textTailLen+1] array just to fill with a constant.
                            using var singlePadEmb = EmbedConstantPad(embeddings, config, ttsPadEmbed);
                            using var padIdsEmb = TalkerEmbeddings.RepeatSeqOrt(singlePadEmb, textTailLen + 1);
                            using var textTailAdded = TalkerEmbeddings.AddOrt(textTailWithEos, padIdsEmb);

                            using var bosIdOrt = MakeIds2DFromSpan(
                                [config.Talker.CodecBosId], 1, 1);
                            using var bosEmb = embeddings.CodecEmbed(bosIdOrt);
                            using var bosBlock = TalkerEmbeddings.AddOrt(ttsPadEmbed, bosEmb);

                            finalEmbed = scope.Own(TalkerEmbeddings.ConcatSeqOrt([header, textTailAdded, bosBlock]));
                            finalEmbedSeq = talkerInputSeq + textTailLen + 1 + 1;
                            trailEmbed = scope.Own(OrtTensor.CloneFloat(ttsPadEmbed));
                            trailSeq = 1;
                        }
                        else
                        {
                            int tailLen = ids.Length - 5 - 4;
                            using var tailOrt = MakeIds2DOffset(ids, 4, ids.Length - 5);
                            using var tailEmb = embeddings.TextProject(tailOrt);

                            trailEmbed = scope.Own(TalkerEmbeddings.ConcatSeqOrt([tailEmb, ttsEosEmbed]));
                            trailSeq = tailLen + 1;
                            finalEmbed = scope.Own(TalkerEmbeddings.ConcatSeqOrt([talkerInput, ttsFirst]));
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
                        finalEmbed = scope.Own(TalkerEmbeddings.ConcatSeqOrt([instEmb, prev]));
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

                // Zero the ORT buffers so padding regions don't contain garbage
                var paddedEmbed = scope.Own(OrtTensor.AllocFloat([B, maxSeq, hidDim]));
                var attnMask = scope.Own(OrtTensor.AllocLong([B, maxSeq]));
                var paddedTrail = scope.Own(OrtTensor.AllocFloat([B, maxTrail, hidDim]));
                var batchPadEmb = scope.Own(OrtTensor.AllocFloat([B, 1, hidDim]));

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
            catch
            {
                // Release every intermediate and partial output; values already disposed are skipped.
                scope.DisposeAll();
                throw;
            }
        }

        private static (OrtValue iclOrt, int iclSeq, OrtValue trailOrt, int trailSeq)
            GenerateIclPrompt(
                ITalkerEmbeddings embeddings,
                Qwen3TTSConfig config,
                long[] ids, int textStart, int textEnd,
                long[] refIds, int refStart, int refEnd,
                (long[] Data, int Frames, int Groups) refCode,
                OrtValue ttsPadEmbed,
                OrtValue ttsEosEmbed,
                bool nonStreamingMode,
                int D)
        {
            var scope = new OrtValueScope();
            try
            {
                int textLen = textEnd - textStart;
                int refLen = refEnd - refStart;

                var concatIds = new long[refLen + textLen];
                Array.Copy(refIds, refStart, concatIds, 0, refLen);
                Array.Copy(ids, textStart, concatIds, refLen, textLen);

                using var concatOrt = MakeIds2D(concatIds, 1, concatIds.Length);
                using var textEmb = embeddings.TextProject(concatOrt);
                var textWithEos = scope.Own(TalkerEmbeddings.ConcatSeqOrt([textEmb, ttsEosEmbed]));
                int textSeq = concatIds.Length + 1;

                int refFrames = refCode.Frames;
                var codecSumOrt = scope.Own(embeddings.SumCodeEmbeddings(refCode, D));

                using var bosIdOrt = MakeIds2DFromSpan(
                    [config.Talker.CodecBosId], 1, 1);
                using var bosEmb = embeddings.CodecEmbed(bosIdOrt);
                var codecFull = scope.Own(TalkerEmbeddings.ConcatSeqOrt([bosEmb, codecSumOrt]));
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

                    // Text and reference codec frames are sequential in non-streaming mode.
                    using var codecPads = TalkerEmbeddings.RepeatSeqOrt(ttsPadEmbed, codecSeq);
                    using var codecPadded = TalkerEmbeddings.AddOrt(codecFull, codecPads);
                    codecFull.Dispose();

                    var iclOrt = scope.Own(TalkerEmbeddings.ConcatSeqOrt([textPadded, codecPadded]));
                    return (iclOrt, textSeq + codecSeq, scope.Own(OrtTensor.CloneFloat(ttsPadEmbed)), 1);
                }

                if (textSeq > codecSeq)
                {
                    using var textHead = TalkerEmbeddings.SliceSeqOrt(textWithEos, 0, codecSeq);
                    var iclOrt = scope.Own(TalkerEmbeddings.AddOrt(textHead, codecFull));
                    var trailOrt = scope.Own(TalkerEmbeddings.SliceSeqOrt(textWithEos, codecSeq, textSeq));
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
                        textPadded = scope.Own(TalkerEmbeddings.ConcatSeqOrt([textWithEos, padBlk]));
                        textWithEos.Dispose();
                    }
                    else { textPadded = textWithEos; }

                    var iclOrt = scope.Own(TalkerEmbeddings.AddOrt(textPadded, codecFull));
                    textPadded.Dispose(); codecFull.Dispose();
                    return (iclOrt, codecSeq, scope.Own(OrtTensor.CloneFloat(ttsPadEmbed)), 1);
                }
            }
            catch
            {
                // Release every intermediate; values already disposed are skipped.
                scope.DisposeAll();
                throw;
            }
        }

        /// <summary>
        /// Embeds a single CodecPad token and returns a [1, 1, D] OrtValue. Used in place of
        /// allocating a long[N] constant array when we only need a repeated pad embed - caller
        /// repeats via RepeatSeqOrt.
        /// </summary>
        private static OrtValue EmbedConstantPad(
            ITalkerEmbeddings embeddings, Qwen3TTSConfig config, OrtValue ttsPadEmbed)
        {
            using var padIdOrt = MakeIds2DFromSpan(
                [config.Talker.CodecPadId], 1, 1);
            return embeddings.CodecEmbed(padIdOrt);
        }

        /// <summary>
        /// Creates an ORT-allocated [rows, cols] int64 tensor from a stackalloc span. Copies the
        /// span into ORT-owned memory - safe for stack-allocated sources and avoids pinning a
        /// managed array for small constant-size id sequences.
        /// </summary>
        internal static OrtValue MakeIds2DFromSpan(ReadOnlySpan<long> ids, int rows, int cols)
        {
            var ort = OrtTensor.AllocLong([rows, cols]);
            ids.CopyTo(ort.GetTensorMutableDataAsSpan<long>());
            return ort;
        }

        /// <summary>
        /// Creates a [rows, cols] int64 OrtValue that pins the provided flat array. Use only when
        /// the array is managed and its lifetime covers the ORT run.
        /// </summary>
        internal static OrtValue MakeIds2D(long[] flat, int rows, int cols)
        {
            if (flat.Length < rows * cols)
                throw new ArgumentException($"MakeIds2D: need {rows * cols}, got {flat.Length}");
            return OrtTensor.FromLong(flat, [rows, cols]);
        }

        /// <summary>
        /// Creates a [1, end-start] int64 OrtValue by copying a sub-range of <paramref name="src"/>
        /// into an ORT-allocated buffer. ORT-allocated memory is used so no managed array is pinned.
        /// </summary>
        private static OrtValue MakeIds2DOffset(long[] src, int start, int end)
        {
            int len = end - start;
            var ort = OrtTensor.AllocLong([1, len]);
            new ReadOnlySpan<long>(src, start, len)
                .CopyTo(ort.GetTensorMutableDataAsSpan<long>());
            return ort;
        }

        /// <summary>
        /// Single scalar id as a [1, 1] int64 ORT-allocated tensor.
        /// </summary>
        private static OrtValue MakeIds2DSmall(long id, int rows, int cols)
        {
            var ort = OrtTensor.AllocLong([rows, cols]);
            ort.GetTensorMutableDataAsSpan<long>().Fill(id);
            return ort;
        }
    }
}