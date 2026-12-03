using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models
{
    /// <summary>
    /// The talker prompt of one request.
    /// </summary>
    internal sealed class TalkerInputs : IDisposable
    {
        /// <summary>Prompt embeddings [1, S, D].</summary>
        public required OrtValue InputsEmbeds { get; init; }
        /// <summary>Text embeddings [1, T, D] added to the first T generated frames.</summary>
        public required OrtValue TrailingTextHidden { get; init; }
        /// <summary>TTS padding embedding [1, 1, D], added to every frame after the trailing text.</summary>
        public required OrtValue TtsPadEmbed { get; init; }

        /// <summary>
        /// Disposes all OrtValue tensors.
        /// </summary>
        public void Dispose()
        {
            InputsEmbeds.Dispose();
            TrailingTextHidden.Dispose();
            TtsPadEmbed.Dispose();
        }
    }

    /// <summary>
    /// A cloned voice for one prompt.
    /// </summary>
    /// <param name="SpeakerEmbedding">Speaker embedding [1, 1, D]. The caller keeps ownership.</param>
    /// <param name="Codes">Reference codes for full cloning, or null for cloning from the speaker embedding alone.</param>
    internal readonly record struct VoiceReference(OrtValue SpeakerEmbedding, (long[] Data, int Frames, int Groups)? Codes);

    /// <summary>
    /// Builds the talker prompt of one request from its token IDs, voice and language.
    /// </summary>
    internal static class InputBuilder
    {
        /// <summary>
        /// Builds the talker prompt of one request.
        /// </summary>
        /// <param name="config">Model configuration.</param>
        /// <param name="embeddings">Text and codec embedding lookups.</param>
        /// <param name="inputIds">Token IDs of the text, formatted by <see cref="PromptBuilder.BuildAssistantText"/>.</param>
        /// <param name="instructIds">Token IDs of the instruction, or null for none.</param>
        /// <param name="refIds">Token IDs of the reference transcript. Required for full cloning.</param>
        /// <param name="voice">The cloned voice, or null.</param>
        /// <param name="language">Language name. Null or empty means auto.</param>
        /// <param name="speaker">Built-in speaker of a CustomVoice model, or null. Ignored with a cloned voice.</param>
        /// <param name="nonStreamingMode">Whether the prompt holds all of the text, instead of feeding it during generation.</param>
        /// <returns>The prompt tensors, owned by the caller.</returns>
        public static TalkerInputs BuildTalkerInputs(
            Qwen3TTSConfig config,
            Qwen3Embeddings embeddings,
            long[] inputIds,
            long[]? instructIds,
            long[]? refIds,
            VoiceReference? voice,
            string? language,
            string? speaker,
            bool nonStreamingMode)
        {
            var scope = new OrtValueScope();
            try
            {
                // Special-token IDs [bos, eos, pad].
                long[] ttsSpecialIds = [config.TtsBosTokenId, config.TtsEosTokenId, config.TtsPadTokenId];

                if (string.IsNullOrEmpty(language))
                    language = "auto";

                // Single TextProject call for [bos, eos, pad]. MakeIds2D pins the array
                // during the Run call inside TextProject, then disposes the OrtValue.
                using var ttsSpecialOrt = MakeIds2D(ttsSpecialIds, 1, 3);
                using var ttsEmbedsFull = embeddings.TextProject(ttsSpecialOrt);

                var fullInfo = ttsEmbedsFull.GetTensorTypeAndShape();
                int D = (int)fullInfo.Shape[2];

                var ttsBosEmbed = scope.Own(OrtTensor.SliceSeq(ttsEmbedsFull, 0, 1));
                var ttsEosEmbed = scope.Own(OrtTensor.SliceSeq(ttsEmbedsFull, 1, 2));
                var ttsPadEmbed = scope.Own(OrtTensor.SliceSeq(ttsEmbedsFull, 2, 3));

                ttsEmbedsFull.Dispose();

                bool speakerEmbedOwned = false;
                OrtValue? speakerEmbed = null;

                if (voice is null)
                {
                    if (!string.IsNullOrEmpty(speaker) &&
                        config.Talker.SpkId != null &&
                        config.Talker.SpkId.TryGetValue(speaker.ToLowerInvariant(), out int spkId))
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
                    var spk = voice.Value.SpeakerEmbedding.GetTensorDataAsSpan<float>();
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
                    config.Talker.SpkIsDialect?.TryGetValue(speaker.ToLowerInvariant(), out var dialectObj) == true &&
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
                    codecEmb = scope.Own(OrtTensor.ConcatSeq([ce0, ce1]));
                else
                {
                    codecEmb = scope.Own(OrtTensor.ConcatSeq([ce0, speakerEmbed, ce1]));
                    if (speakerEmbedOwned) speakerEmbed.Dispose();
                }
                ce0.Dispose(); ce1.Dispose();

                var ceInfo = codecEmb.GetTensorTypeAndShape();
                int codecEmbSeq = (int)ceInfo.Shape[1];
                int padRepeat = codecEmbSeq - 2;

                using var roleOrt = MakeIds2DOffset(inputIds, 0, 3);
                var roleEmb = scope.Own(embeddings.TextProject(roleOrt));

                using var padBlock = OrtTensor.RepeatSeq(ttsPadEmbed, padRepeat);
                using var padBos = OrtTensor.ConcatSeq([padBlock, ttsBosEmbed]);
                using var codecHead = OrtTensor.SliceSeq(codecEmb, 0, codecEmbSeq - 1);
                using var talkerEmbed = OrtTensor.Add(padBos, codecHead);

                OrtValue talkerInput;
                using (roleEmb)
                    talkerInput = scope.Own(OrtTensor.ConcatSeq([roleEmb, talkerEmbed]));
                int talkerInputSeq = 3 + padRepeat + 1;
                ttsBosEmbed.Dispose();

                OrtValue finalEmbed;
                int finalEmbedSeq;
                OrtValue trailEmbed;
                int trailSeq;

                if (voice?.Codes is { } refCode)
                {
                    if (refIds is not { } refTextIds)
                        throw new InvalidOperationException("Full voice cloning needs the reference transcript.");

                    var (iclOrt, iclS, trailOrt, trailS) = GenerateIclPrompt(
                        embeddings, config,
                        inputIds, 3, inputIds.Length - 5,
                        refTextIds, 3, refTextIds.Length - 2,
                        refCode,
                        ttsPadEmbed, ttsEosEmbed,
                        nonStreamingMode, D);

                    scope.Own(iclOrt);
                    scope.Own(trailOrt);
                    finalEmbed = scope.Own(OrtTensor.ConcatSeq([talkerInput, iclOrt]));
                    finalEmbedSeq = talkerInputSeq + iclS;
                    trailEmbed = trailOrt;
                    trailSeq = trailS;
                    talkerInput.Dispose();
                    iclOrt.Dispose();
                }
                else
                {
                    using var tf1Ort = MakeIds2DOffset(inputIds, 3, 4);
                    using var tf1Emb = embeddings.TextProject(tf1Ort);
                    using var codecTail = OrtTensor.SliceSeq(codecEmb, codecEmbSeq - 1, codecEmbSeq);
                    using var ttsFirst = OrtTensor.Add(tf1Emb, codecTail);

                    if (nonStreamingMode)
                    {
                        // The whole header stays: its last position carries tts_bos.
                        using var header = talkerInput;

                        int textTailLen = inputIds.Length - 8;
                        using var ttOrt = MakeIds2DOffset(inputIds, 3, 3 + textTailLen);
                        using var ttEmb = embeddings.TextProject(ttOrt);
                        using var textTailWithEos = OrtTensor.ConcatSeq([ttEmb, ttsEosEmbed]);

                        // Embed a single pad token then repeat - avoids allocating a
                        // long[textTailLen+1] array just to fill with a constant.
                        using var singlePadEmb = EmbedConstantPad(embeddings, config, ttsPadEmbed);
                        using var padIdsEmb = OrtTensor.RepeatSeq(singlePadEmb, textTailLen + 1);
                        using var textTailAdded = OrtTensor.Add(textTailWithEos, padIdsEmb);

                        using var bosIdOrt = MakeIds2DFromSpan(
                            [config.Talker.CodecBosId], 1, 1);
                        using var bosEmb = embeddings.CodecEmbed(bosIdOrt);
                        using var bosBlock = OrtTensor.Add(ttsPadEmbed, bosEmb);

                        finalEmbed = scope.Own(OrtTensor.ConcatSeq([header, textTailAdded, bosBlock]));
                        finalEmbedSeq = talkerInputSeq + textTailLen + 1 + 1;
                        trailEmbed = scope.Own(OrtTensor.CloneFloat(ttsPadEmbed));
                        trailSeq = 1;
                    }
                    else
                    {
                        int tailLen = inputIds.Length - 5 - 4;
                        using var tailOrt = MakeIds2DOffset(inputIds, 4, inputIds.Length - 5);
                        using var tailEmb = embeddings.TextProject(tailOrt);

                        trailEmbed = scope.Own(OrtTensor.ConcatSeq([tailEmb, ttsEosEmbed]));
                        trailSeq = tailLen + 1;
                        finalEmbed = scope.Own(OrtTensor.ConcatSeq([talkerInput, ttsFirst]));
                        finalEmbedSeq = talkerInputSeq + 1;
                        talkerInput.Dispose();
                    }
                }

                codecEmb.Dispose();
                ttsEosEmbed.Dispose();

                if (instructIds is { } inst)
                {
                    using var instOrt = MakeIds2D(inst, 1, inst.Length);
                    using var instEmb = embeddings.TextProject(instOrt);
                    var prev = finalEmbed;
                    finalEmbed = scope.Own(OrtTensor.ConcatSeq([instEmb, prev]));
                    finalEmbedSeq += inst.Length;
                    prev.Dispose();
                }

                return new TalkerInputs
                {
                    InputsEmbeds = finalEmbed,
                    TrailingTextHidden = trailEmbed,
                    TtsPadEmbed = ttsPadEmbed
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
                Qwen3Embeddings embeddings,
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
                var textWithEos = scope.Own(OrtTensor.ConcatSeq([textEmb, ttsEosEmbed]));
                int textSeq = concatIds.Length + 1;

                int refFrames = refCode.Frames;
                var codecSumOrt = scope.Own(embeddings.SumCodeEmbeddings(refCode, D));

                using var bosIdOrt = MakeIds2DFromSpan(
                    [config.Talker.CodecBosId], 1, 1);
                using var bosEmb = embeddings.CodecEmbed(bosIdOrt);
                var codecFull = scope.Own(OrtTensor.ConcatSeq([bosEmb, codecSumOrt]));
                codecSumOrt.Dispose();
                int codecSeq = 1 + refFrames;

                if (nonStreamingMode)
                {
                    int padN = textSeq;

                    // Embed a single pad token and repeat instead of allocating long[padN].
                    using var singlePadEmb = EmbedConstantPad(embeddings, config, ttsPadEmbed);
                    using var padIdsEmb = OrtTensor.RepeatSeq(singlePadEmb, padN);
                    using var textPadded = OrtTensor.Add(textWithEos, padIdsEmb);
                    textWithEos.Dispose();

                    // Text and reference codec frames are sequential in non-streaming mode.
                    using var codecPads = OrtTensor.RepeatSeq(ttsPadEmbed, codecSeq);
                    using var codecPadded = OrtTensor.Add(codecFull, codecPads);
                    codecFull.Dispose();

                    var iclOrt = scope.Own(OrtTensor.ConcatSeq([textPadded, codecPadded]));
                    return (iclOrt, textSeq + codecSeq, scope.Own(OrtTensor.CloneFloat(ttsPadEmbed)), 1);
                }

                if (textSeq > codecSeq)
                {
                    using var textHead = OrtTensor.SliceSeq(textWithEos, 0, codecSeq);
                    var iclOrt = scope.Own(OrtTensor.Add(textHead, codecFull));
                    var trailOrt = scope.Own(OrtTensor.SliceSeq(textWithEos, codecSeq, textSeq));
                    textWithEos.Dispose(); codecFull.Dispose();
                    return (iclOrt, codecSeq, trailOrt, textSeq - codecSeq);
                }
                else
                {
                    OrtValue textPadded;
                    int padCount = codecSeq - textSeq;
                    if (padCount > 0)
                    {
                        using var padBlk = OrtTensor.RepeatSeq(ttsPadEmbed, padCount);
                        textPadded = scope.Own(OrtTensor.ConcatSeq([textWithEos, padBlk]));
                        textWithEos.Dispose();
                    }
                    else { textPadded = textWithEos; }

                    var iclOrt = scope.Own(OrtTensor.Add(textPadded, codecFull));
                    textPadded.Dispose(); codecFull.Dispose();
                    return (iclOrt, codecSeq, scope.Own(OrtTensor.CloneFloat(ttsPadEmbed)), 1);
                }
            }
            catch
            {
                scope.DisposeAll();
                throw;
            }
        }

        /// <summary>
        /// Embeds a single CodecPad token and returns a [1, 1, D] OrtValue. Used in place of
        /// allocating a long[N] constant array when we only need a repeated pad embed - caller
        /// repeats via OrtTensor.RepeatSeq.
        /// </summary>
        private static OrtValue EmbedConstantPad(
            Qwen3Embeddings embeddings, Qwen3TTSConfig config, OrtValue ttsPadEmbed)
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