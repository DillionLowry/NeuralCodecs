using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Onnx.Config;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Partial class containing talker inference and prompt building logic.
/// </summary>
public partial class Qwen3TTS
{
    #region Talker Input Building

    /// <summary>
    /// Builds talker input embeddings from text tokens and voice clone prompt.
    /// </summary>
    /// <param name="inputIds">Input text token IDs.</param>
    /// <param name="refIds">Reference text token IDs (for ICL mode).</param>
    /// <param name="voiceClonePrompt">Voice clone prompt with speaker embedding.</param>
    /// <param name="language">Target language.</param>
    /// <param name="nonStreamingMode">Whether to use non-streaming mode for better quality.</param>
    /// <returns>Tuple of (input embeddings, attention mask, trailing text hidden, tts pad embed).</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private (DenseTensor<float> inputEmbeds, DenseTensor<long> attentionMask,
             DenseTensor<float> trailingTextHidden, DenseTensor<float> ttsPadEmbed)
        BuildTalkerInputs(
            long[] inputIds,
            long[]? refIds,
            VoiceClonePrompt voiceClonePrompt,
            string language,
            bool nonStreamingMode = false)
    {
        var config = _config;
        var talkerConfig = config.Talker;

        // Get special token embeddings
        var ttsSpecialIds = new long[] { config.TtsBosTokenId, config.TtsEosTokenId, config.TtsPadTokenId };
        var ttsSpecialEmbeds = TextProject(ttsSpecialIds);

        var ttsBosEmbed = SliceTensor(ttsSpecialEmbeds, 1, 0, 1);
        var ttsEosEmbed = SliceTensor(ttsSpecialEmbeds, 1, 1, 2);
        var ttsPadEmbed = SliceTensor(ttsSpecialEmbeds, 1, 2, 3);

        // Build speaker embedding tensor if available
        DenseTensor<float>? speakerEmbed = null;
        if (voiceClonePrompt.SpeakerEmbedding != null)
        {
            speakerEmbed = new DenseTensor<float>(
                voiceClonePrompt.SpeakerEmbedding,
                new[] { 1, 1, voiceClonePrompt.SpeakerEmbedding.Length });
        }

        // Determine language ID
        int? languageId = null;
        if (!string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase))
        {
            if (talkerConfig.CodecLanguageId.TryGetValue(language.ToLowerInvariant(), out var langId))
            {
                languageId = langId;
            }
        }

        // Build codec prefill sequence
        long[] codecPrefill;
        if (languageId == null)
        {
            codecPrefill = new long[]
            {
                talkerConfig.CodecNothinkId,
                talkerConfig.CodecThinkBosId,
                talkerConfig.CodecThinkEosId
            };
        }
        else
        {
            codecPrefill = new long[]
            {
                talkerConfig.CodecThinkId,
                talkerConfig.CodecThinkBosId,
                languageId.Value,
                talkerConfig.CodecThinkEosId
            };
        }

        var codecInputEmbedding0 = CodecEmbed(codecPrefill);
        var codecInputEmbedding1 = CodecEmbed(new long[] { talkerConfig.CodecPadId, talkerConfig.CodecBosId });

        // Combine codec input embeddings with optional speaker embedding
        DenseTensor<float> codecInputEmbedding;
        if (speakerEmbed == null)
        {
            codecInputEmbedding = ConcatTensors(codecInputEmbedding0, codecInputEmbedding1, 1);
        }
        else
        {
            var temp = ConcatTensors(codecInputEmbedding0, speakerEmbed, 1);
            codecInputEmbedding = ConcatTensors(temp, codecInputEmbedding1, 1);
        }

        // Build role embedding from first 3 tokens of input
        var roleIds = inputIds.Take(3).ToArray();
        Console.WriteLine($"[BuildTalkerInputs] roleIds: [{string.Join(", ", roleIds)}]");
        var roleEmbed = TextProject(roleIds);

        // Build pad block for codec prefix
        var padRepeat = codecInputEmbedding.Dimensions[1] - 2;
        var padBlock = RepeatTensor(ttsPadEmbed, padRepeat, 1);

        // Combine: pad_block + tts_bos + codec_input[:-1]
        var padBos = ConcatTensors(padBlock, ttsBosEmbed, 1);
        var codecSliced = SliceTensor(codecInputEmbedding, 1, 0, codecInputEmbedding.Dimensions[1] - 1);
        var talkerEmbed = AddTensors(padBos, codecSliced);

        // Combine role + talker embed
        var talkerInputEmbed = ConcatTensors(roleEmbed, talkerEmbed, 1);

        // Handle ICL mode vs non-ICL mode
        DenseTensor<float> trailingTextHidden;

        if (voiceClonePrompt.IsIclMode && voiceClonePrompt.RefCodes != null && refIds != null)
        {
            // ICL mode: generate ICL prompt
            var textIdSlice = inputIds.Skip(3).Take(inputIds.Length - 8).ToArray(); // [3:-5]
            var refIdSlice = refIds.Skip(3).Take(refIds.Length - 5).ToArray(); // [3:-2]

            var (iclInputEmbed, trailHidden) = GenerateIclPrompt(
                textIdSlice,
                refIdSlice,
                voiceClonePrompt.RefCodes,
                ttsPadEmbed,
                ttsEosEmbed,
                nonStreamingMode);

            talkerInputEmbed = ConcatTensors(talkerInputEmbed, iclInputEmbed, 1);
            trailingTextHidden = trailHidden;
        }
        else
        {
            // Non-ICL mode: add text embeddings
            var ttsTextFirst = TextProject(new[] { inputIds[3] });
            var codecLastSlice = SliceTensor(codecInputEmbedding, 1,
                codecInputEmbedding.Dimensions[1] - 1, codecInputEmbedding.Dimensions[1]);
            ttsTextFirst = AddTensors(ttsTextFirst, codecLastSlice);

            if (nonStreamingMode)
            {
                // Non-streaming mode: build full sequence upfront
                talkerInputEmbed = SliceTensor(talkerInputEmbed, 1, 0, talkerInputEmbed.Dimensions[1] - 1);
                var textTailIds = inputIds.Skip(3).Take(inputIds.Length - 8).ToArray(); // [3:-5]
                var textTail = TextProject(textTailIds);
                textTail = ConcatTensors(textTail, ttsEosEmbed, 1);

                // Add codec pad embeddings to text
                var padIds = Enumerable.Range(0, textTail.Dimensions[1])
                    .Select(_ => (long)talkerConfig.CodecPadId).ToArray();
                var padCodecEmbed = CodecEmbed(padIds);
                textTail = AddTensors(textTail, padCodecEmbed);

                // Add BOS block
                var bosBlock = AddTensors(ttsPadEmbed, CodecEmbed(new[] { (long)talkerConfig.CodecBosId }));
                talkerInputEmbed = ConcatTensors(talkerInputEmbed, textTail, 1);
                talkerInputEmbed = ConcatTensors(talkerInputEmbed, bosBlock, 1);
                trailingTextHidden = ttsPadEmbed;
            }
            else
            {
                // Streaming mode: first text token now, rest as trailing
                talkerInputEmbed = ConcatTensors(talkerInputEmbed, ttsTextFirst, 1);

                // Build trailing text hidden from remaining text
                var textTailIds = inputIds.Skip(4).Take(inputIds.Length - 9).ToArray(); // [4:-5]
                var textTail = TextProject(textTailIds);
                trailingTextHidden = ConcatTensors(textTail, ttsEosEmbed, 1);
            }
        }

        // Build attention mask (all ones)
        var seqLen = talkerInputEmbed.Dimensions[1];
        var attentionMask = new DenseTensor<long>(new[] { 1, seqLen });
        for (int i = 0; i < seqLen; i++)
        {
            attentionMask[0, i] = 1;
        }

        return (talkerInputEmbed, attentionMask, trailingTextHidden, ttsPadEmbed);
    }

    /// <summary>
    /// Generates ICL (In-Context Learning) prompt by combining text and reference code embeddings.
    /// Optimized to process entire codebook columns at once for better ONNX batching efficiency.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private (DenseTensor<float> iclInputEmbed, DenseTensor<float> trailingTextHidden) GenerateIclPrompt(
        long[] textIds,
        long[] refIds,
        long[,] refCodes,
        DenseTensor<float> ttsPadEmbed,
        DenseTensor<float> ttsEosEmbed,
        bool nonStreamingMode)
    {
        var talkerConfig = _config.Talker;
        var refLen = refCodes.GetLength(0);
        var numCodeGroups = talkerConfig.NumCodeGroups;

        // Combine ref + text IDs and project
        var combinedIds = refIds.Concat(textIds).ToArray();
        var textEmbed = TextProject(combinedIds);
        textEmbed = ConcatTensors(textEmbed, ttsEosEmbed, 1);

        var hiddenSize = textEmbed.Dimensions[2];

        // Build codec embedding by processing entire codebook columns at once
        // This is more efficient than processing one token at a time
        var codecEmbedParts = new List<DenseTensor<float>>(numCodeGroups);

        for (int i = 0; i < numCodeGroups; i++)
        {
            // Extract entire column i from refCodes [refLen, numCodeGroups] -> column [refLen]
            var columnCodes = new long[refLen];
            for (int t = 0; t < refLen; t++)
            {
                columnCodes[t] = refCodes[t, i];
            }

            DenseTensor<float> columnEmbed;
            if (i == 0)
            {
                // First codebook uses codec_embed
                columnEmbed = CodecEmbed(columnCodes); // [1, refLen, hidden]
            }
            else
            {
                // Subsequent codebooks use code_predictor_embed with generation_step = i-1
                columnEmbed = CodePredictorEmbed(columnCodes, i - 1); // [1, refLen, hidden]
            }

            codecEmbedParts.Add(columnEmbed);
        }

        // Sum all codebook embeddings element-wise to get [1, refLen, hidden]
        var codecEmbedSum = codecEmbedParts[0];
        for (int i = 1; i < codecEmbedParts.Count; i++)
        {
            codecEmbedSum = AddTensors(codecEmbedSum, codecEmbedParts[i]);
        }

        // Add BOS token at the beginning
        var bosEmbed = CodecEmbed(new long[] { talkerConfig.CodecBosId });
        codecEmbedSum = ConcatTensors(bosEmbed, codecEmbedSum, 1);

        var textLens = textEmbed.Dimensions[1];
        var codecLens = codecEmbedSum.Dimensions[1];

        if (nonStreamingMode)
        {
            // Non-streaming: text gets codec_pad embeddings, codec gets tts_pad embeddings
            var padIds = Enumerable.Repeat((long)talkerConfig.CodecPadId, textLens).ToArray();
            var padCodecEmbed = CodecEmbed(padIds);
            var textWithCodecPad = AddTensors(textEmbed, padCodecEmbed);

            var codecWithTtsPad = AddTensors(codecEmbedSum, RepeatTensor(ttsPadEmbed, codecLens, 1));
            var iclInputEmbed = ConcatTensors(textWithCodecPad, codecWithTtsPad, 1);

            return (iclInputEmbed, ttsPadEmbed);
        }

        if (textLens > codecLens)
        {
            // Text longer than codec: combine what we can, return rest as trailing
            var textSlice = SliceTensor(textEmbed, 1, 0, codecLens);
            var iclInputEmbed = AddTensors(textSlice, codecEmbedSum);
            var trailingHidden = SliceTensor(textEmbed, 1, codecLens, textLens);
            return (iclInputEmbed, trailingHidden);
        }

        // Codec longer or equal: pad text with tts_pad
        var padCount = codecLens - textLens;
        DenseTensor<float> paddedTextEmbed;
        if (padCount > 0)
        {
            var padBlock = RepeatTensor(ttsPadEmbed, padCount, 1);
            paddedTextEmbed = ConcatTensors(textEmbed, padBlock, 1);
        }
        else
        {
            paddedTextEmbed = textEmbed;
        }

        var result = AddTensors(paddedTextEmbed, codecEmbedSum);
        return (result, ttsPadEmbed);
    }

    #endregion

    #region Autoregressive Code Generation

    /// <summary>
    /// Generates audio codes autoregressively using the talker model.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private (List<long[,]> codesList, List<float[,]> hiddenList) GenerateCodes(
        DenseTensor<float> inputsEmbeds,
        DenseTensor<long> attentionMask,
        DenseTensor<float> trailingTextHidden,
        DenseTensor<float> ttsPadEmbed,
        Qwen3TTSGenerationOptions options,
        int eosTokenId,
        List<int> suppressTokens)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        Console.WriteLine($"[GenerateCodes] Starting - inputsEmbeds: [{string.Join(",", inputsEmbeds.Dimensions.ToArray())}], mask: [{string.Join(",", attentionMask.Dimensions.ToArray())}]");
        Console.WriteLine($"[GenerateCodes] trailingTextHidden: [{string.Join(",", trailingTextHidden.Dimensions.ToArray())}], ttsPadEmbed: [{string.Join(",", ttsPadEmbed.Dimensions.ToArray())}]");
        Console.WriteLine($"[GenerateCodes] trailingTextHidden[0,0,0:5]: [{trailingTextHidden[0,0,0]:F4}, {trailingTextHidden[0,0,1]:F4}, {trailingTextHidden[0,0,2]:F4}, {trailingTextHidden[0,0,3]:F4}, {trailingTextHidden[0,0,4]:F4}]");
        Console.WriteLine($"[GenerateCodes] ttsPadEmbed[0,0,0:5]: [{ttsPadEmbed[0,0,0]:F4}, {ttsPadEmbed[0,0,1]:F4}, {ttsPadEmbed[0,0,2]:F4}, {ttsPadEmbed[0,0,3]:F4}, {ttsPadEmbed[0,0,4]:F4}]");
        
        var rng = options.Seed.HasValue ? new Random(options.Seed.Value) : _random;
        var batch = inputsEmbeds.Dimensions[0];
        var numCodeGroups = _config.Talker.NumCodeGroups;

        var generatedSteps = new List<long[]>();
        var hiddenSteps = new List<float[]>();
        var generatedFirstCodes = new List<long>();
        var finished = false;

        // Run prefill
        var prefillInputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("inputs_embeds", inputsEmbeds),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask)
        };

        DenseTensor<float> logits;
        DenseTensor<float> lastHidden;
        var pastKvTensors = new List<DenseTensor<float>>();

        // Debug: log input embeddings for first few positions
        Console.WriteLine($"[GenerateCodes] inputsEmbeds[0,0,0:5]: [{inputsEmbeds[0,0,0]:F4}, {inputsEmbeds[0,0,1]:F4}, {inputsEmbeds[0,0,2]:F4}, {inputsEmbeds[0,0,3]:F4}, {inputsEmbeds[0,0,4]:F4}]");
        Console.WriteLine($"[GenerateCodes] inputsEmbeds[0,1,0:5]: [{inputsEmbeds[0,1,0]:F4}, {inputsEmbeds[0,1,1]:F4}, {inputsEmbeds[0,1,2]:F4}, {inputsEmbeds[0,1,3]:F4}, {inputsEmbeds[0,1,4]:F4}]");
        Console.WriteLine($"[GenerateCodes] inputsEmbeds[0,-1,0:5]: [{inputsEmbeds[0,inputsEmbeds.Dimensions[1]-1,0]:F4}, {inputsEmbeds[0,inputsEmbeds.Dimensions[1]-1,1]:F4}, {inputsEmbeds[0,inputsEmbeds.Dimensions[1]-1,2]:F4}, {inputsEmbeds[0,inputsEmbeds.Dimensions[1]-1,3]:F4}, {inputsEmbeds[0,inputsEmbeds.Dimensions[1]-1,4]:F4}]");
        
        Console.WriteLine($"[GenerateCodes] Running prefill at {sw.ElapsedMilliseconds}ms");
        
        // Run prefill and extract outputs (must clone tensors before disposal)
        using (var prefillOutputs = _talkerPrefillSession.Run(prefillInputs))
        {
            Console.WriteLine($"[GenerateCodes] Prefill completed at {sw.ElapsedMilliseconds}ms, extracting outputs...");
            var outputsList = prefillOutputs.ToList();
            Console.WriteLine($"[GenerateCodes] Prefill returned {outputsList.Count} outputs");

            // Clone logits tensor
            logits = CopyTensor(outputsList[0].AsTensor<float>());
            Console.WriteLine($"[GenerateCodes] Logits shape: [{string.Join(",", logits.Dimensions.ToArray())}]");

            // Clone last_hidden tensor and extract last position
            var fullHidden = outputsList[1].AsTensor<float>();
            var seqLenHidden = fullHidden.Dimensions[1];
            var hiddenSize = fullHidden.Dimensions[2];
            Console.WriteLine($"[GenerateCodes] fullHidden shape: [{string.Join(",", fullHidden.Dimensions.ToArray())}]");
            
            // Extract last position: [batch, seq_len, hidden] -> [batch, 1, hidden]
            lastHidden = new DenseTensor<float>(new[] { batch, 1, (int)hiddenSize });
            for (int b = 0; b < batch; b++)
            {
                for (int h = 0; h < hiddenSize; h++)
                {
                    lastHidden[b, 0, h] = fullHidden[b, seqLenHidden - 1, h];
                }
            }
            Console.WriteLine($"[GenerateCodes] lastHidden extracted shape: [{string.Join(",", lastHidden.Dimensions.ToArray())}]");

            // Clone past KV cache tensors
            Console.WriteLine($"[GenerateCodes] Cloning {outputsList.Count - 2} KV cache tensors at {sw.ElapsedMilliseconds}ms...");
            for (int i = 2; i < outputsList.Count; i++)
            {
                var kvTensor = outputsList[i].AsTensor<float>();
                if (i == 2)
                {
                    Console.WriteLine($"[GenerateCodes] First KV tensor shape: [{string.Join(",", kvTensor.Dimensions.ToArray())}]");
                }
                pastKvTensors.Add(CopyTensor(kvTensor));
            }
            Console.WriteLine($"[GenerateCodes] KV cache cloned at {sw.ElapsedMilliseconds}ms");
            
            // Log prefill output names for verification
            var prefillOutputNames = outputsList.Select(o => o.Name).ToList();
            Console.WriteLine($"[GenerateCodes] Prefill output names: {string.Join(", ", prefillOutputNames.Skip(2).Take(4))}...");
        }

        // Get decode session input names for KV cache
        var decodeInputNames = _talkerDecodeSession.InputMetadata.Keys.ToList();
        var decodePastNames = decodeInputNames.Skip(2).ToList();
        Console.WriteLine($"[GenerateCodes] Decode session expects {decodePastNames.Count} past KV inputs: {string.Join(", ", decodePastNames.Take(4))}...");

        // Track total sequence length for attention mask
        var prefillSeqLen = attentionMask.Dimensions[1];
        var totalSeqLen = prefillSeqLen;
        Console.WriteLine($"[GenerateCodes] Starting generation loop, prefillSeqLen={prefillSeqLen}, maxNewTokens={options.MaxNewTokens}");

        for (int step = 0; step < options.MaxNewTokens; step++)
        {
            var stepSw = System.Diagnostics.Stopwatch.StartNew();
            
            // Get logits for last position
            var seqLen = logits.Dimensions[1];
            var vocabSize = logits.Dimensions[2];
            var stepLogits = new float[vocabSize];
            for (int v = 0; v < vocabSize; v++)
            {
                stepLogits[v] = logits[0, seqLen - 1, v];
            }

            // Apply suppress tokens
            foreach (var tok in suppressTokens)
            {
                if (tok >= 0 && tok < vocabSize)
                {
                    stepLogits[tok] = -1e9f;
                }
            }

            // Apply repetition penalty
            if (options.RepetitionPenalty != 1.0f && generatedFirstCodes.Count > 0)
            {
                foreach (var tok in generatedFirstCodes.Distinct())
                {
                    if (tok >= 0 && tok < vocabSize)
                    {
                        if (stepLogits[tok] >= 0)
                            stepLogits[tok] /= options.RepetitionPenalty;
                        else
                            stepLogits[tok] *= options.RepetitionPenalty;
                    }
                }
            }

            // Sample next token
            var nextId = SampleToken(stepLogits, rng, options.DoSample,
                options.TopK, options.TopP, options.Temperature);

            if (finished)
            {
                nextId = eosTokenId;
            }
            
            if (step < 5 || step % 50 == 0)
            {
                Console.WriteLine($"[Step {step}] sampled token={nextId}, eosTokenId={eosTokenId}, finished={finished}, elapsed={stepSw.ElapsedMilliseconds}ms");
            }
            
            // Debug: log logits statistics for first few steps
            if (step < 3)
            {
                var logitStats = $"logits stats: min={stepLogits.Min():F4}, max={stepLogits.Max():F4}, mean={stepLogits.Average():F4}";
                var eosLogit = stepLogits[eosTokenId];
                var topLogits = stepLogits.Select((v, i) => (v, i)).OrderByDescending(x => x.v).Take(5).ToList();
                Console.WriteLine($"[Step {step} DEBUG] {logitStats}");
                Console.WriteLine($"[Step {step} DEBUG] EOS logit (id={eosTokenId}): {eosLogit:F4}, delta from max: {stepLogits.Max() - eosLogit:F4}");
                Console.WriteLine($"[Step {step} DEBUG] Top 5 logits: {string.Join(", ", topLogits.Select(x => $"{x.i}:{x.v:F4}"))}");
                Console.WriteLine($"[Step {step} DEBUG] lastHidden[0,0,0:5]: [{lastHidden[0,0,0]:F4}, {lastHidden[0,0,1]:F4}, {lastHidden[0,0,2]:F4}, {lastHidden[0,0,3]:F4}, {lastHidden[0,0,4]:F4}]");
            }
            
            // Log when EOS gets close to top
            if (step >= 3)
            {
                var eosLogit = stepLogits[eosTokenId];
                var maxLogit = stepLogits.Max();
                if (maxLogit - eosLogit < 5.0f)  // EOS is getting close
                {
                    Console.WriteLine($"[Step {step}] EOS is close! delta={maxLogit - eosLogit:F4}");
                }
            }

            generatedFirstCodes.Add(nextId);
            if (nextId == eosTokenId)
            {
                finished = true;
            }

            // Get first codebook embedding
            var firstEmbed = CodecEmbed(new[] { nextId });
            
            // Debug first embed for first few steps
            if (step < 3)
            {
                Console.WriteLine($"[Step {step}] firstEmbed[0,0,0:5]: [{firstEmbed[0,0,0]:F4}, {firstEmbed[0,0,1]:F4}, {firstEmbed[0,0,2]:F4}, {firstEmbed[0,0,3]:F4}, {firstEmbed[0,0,4]:F4}]");
            }

            // Generate sub-codebook codes (1-15)
            var embedSeq = new List<DenseTensor<float>> { CopyTensor(lastHidden), firstEmbed };
            var subcodeIds = new long[numCodeGroups - 1];
            var subEmbeds = new List<DenseTensor<float>>();

            for (int j = 0; j < numCodeGroups - 1; j++)
            {
                // Concatenate embed sequence for code predictor
                var concatEmbed = ConcatTensorList(embedSeq, 1);
                var genStep = new DenseTensor<long>(new[] { (long)j }, new[] { 1 });

                var subInputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("inputs_embeds", concatEmbed),
                    NamedOnnxValue.CreateFromTensor("generation_step", genStep)
                };

                using var subOutputs = _codePredictorSession.Run(subInputs);
                var subLogits = subOutputs.First().AsTensor<float>();

                // Sample sub-code
                var subLogitsArray = new float[subLogits.Dimensions[1]];
                for (int v = 0; v < subLogitsArray.Length; v++)
                {
                    subLogitsArray[v] = subLogits[0, v];
                }

                var subNextId = SampleToken(subLogitsArray, rng, options.SubtalkerDoSample,
                    options.SubtalkerTopK, options.SubtalkerTopP, options.SubtalkerTemperature);

                subcodeIds[j] = subNextId;

                // Get sub-code embedding
                var subEmbed = CodePredictorEmbed(new[] { subNextId }, j);
                subEmbeds.Add(subEmbed);
                embedSeq.Add(subEmbed);
            }
            
            // Log full codebook for first few steps
            if (step < 3)
            {
                Console.WriteLine($"[Step {step}] All codes: [{nextId}, {string.Join(", ", subcodeIds)}]");
            }

            // Sum all codec embeddings
            var codecSum = CopyTensor(firstEmbed);
            foreach (var subEmbed in subEmbeds)
            {
                codecSum = AddTensors(codecSum, subEmbed);
            }
            
            // Debug: log codecSum before trailing addition
            if (step < 3)
            {
                Console.WriteLine($"[Step {step}] codecSum (before trailing)[0,0,0:5]: [{codecSum[0,0,0]:F4}, {codecSum[0,0,1]:F4}, {codecSum[0,0,2]:F4}, {codecSum[0,0,3]:F4}, {codecSum[0,0,4]:F4}]");
            }

            // Add trailing text hidden or pad embed
            var trailLen = trailingTextHidden.Dimensions[1];
            if (step < trailLen)
            {
                var trailSlice = SliceTensor(trailingTextHidden, 1, step, step + 1);
                if (step < 3)
                {
                    Console.WriteLine($"[Step {step}] Adding trailSlice[0,0,0:5]: [{trailSlice[0,0,0]:F4}, {trailSlice[0,0,1]:F4}, {trailSlice[0,0,2]:F4}, {trailSlice[0,0,3]:F4}, {trailSlice[0,0,4]:F4}]");
                }
                codecSum = AddTensors(codecSum, trailSlice);
            }
            else
            {
                if (step < 3)
                {
                    Console.WriteLine($"[Step {step}] Adding ttsPadEmbed[0,0,0:5]: [{ttsPadEmbed[0,0,0]:F4}, {ttsPadEmbed[0,0,1]:F4}, {ttsPadEmbed[0,0,2]:F4}, {ttsPadEmbed[0,0,3]:F4}, {ttsPadEmbed[0,0,4]:F4}]");
                }
                codecSum = AddTensors(codecSum, ttsPadEmbed);
            }

            // Store generated step
            var stepCodes = new long[numCodeGroups];
            stepCodes[0] = nextId;
            for (int j = 0; j < numCodeGroups - 1; j++)
            {
                stepCodes[j + 1] = subcodeIds[j];
            }
            generatedSteps.Add(stepCodes);

            // Store hidden state (now lastHidden is [batch, 1, hidden])
            var hiddenSize = lastHidden.Dimensions[2];
            var hiddenStep = new float[hiddenSize];
            for (int h = 0; h < hiddenSize; h++)
            {
                hiddenStep[h] = lastHidden[0, 0, h];
            }
            hiddenSteps.Add(hiddenStep);

            if (step < 5 || step % 50 == 0)
            {
                Console.WriteLine($"[Step {step}] subcodes done, codecSum shape: [{string.Join(",", codecSum.Dimensions.ToArray())}], stepTime={stepSw.ElapsedMilliseconds}ms");
            }

            if (finished)
            {
                Console.WriteLine($"[Step {step}] Finished! Breaking loop. Total steps={generatedSteps.Count}");
                break;
            }

            // Update total sequence length for attention mask
            totalSeqLen++;
            var newMask = new DenseTensor<long>(new[] { 1, (int)totalSeqLen });
            for (int i = 0; i < totalSeqLen; i++)
            {
                newMask[0, i] = 1;
            }

            if (step < 5 || step % 50 == 0)
            {
                Console.WriteLine($"[Step {step}] Running decode, totalSeqLen={totalSeqLen}, pastKvTensors.Count={pastKvTensors.Count}");
            }

            // Run decode step with KV cache
            if (pastKvTensors.Count > 0 && decodePastNames.Count > 0)
            {
                var decodeInputs = new List<NamedOnnxValue>
                {
                    NamedOnnxValue.CreateFromTensor("inputs_embeds", codecSum),
                    NamedOnnxValue.CreateFromTensor("attention_mask", newMask)
                };

                for (int i = 0; i < decodePastNames.Count && i < pastKvTensors.Count; i++)
                {
                    decodeInputs.Add(NamedOnnxValue.CreateFromTensor(decodePastNames[i], pastKvTensors[i]));
                }

                var decodeStart = stepSw.ElapsedMilliseconds;
                
                // NOTE: We need to copy tensors because ONNX Runtime may reuse buffers
                // or the tensors become invalid after the next Run() call.
                // Clone outputs before disposal
                using (var decodeOutputs = _talkerDecodeSession.Run(decodeInputs))
                {
                    if (step < 5 || step % 50 == 0)
                    {
                        Console.WriteLine($"[Step {step}] Decode inference took {stepSw.ElapsedMilliseconds - decodeStart}ms");
                    }
                    
                    var decodeOutputsList = decodeOutputs.ToList();

                    var copyStart = stepSw.ElapsedMilliseconds;
                    
                    // Copy only logits and lastHidden (small tensors)
                    logits = CopyTensor(decodeOutputsList[0].AsTensor<float>());
                    lastHidden = CopyTensor(decodeOutputsList[1].AsTensor<float>());
                    
                    // Debug: log decode output shapes and values for first step
                    if (step == 0)
                    {
                        Console.WriteLine($"[Step 0 DECODE] logits shape: [{string.Join(",", logits.Dimensions.ToArray())}]");
                        Console.WriteLine($"[Step 0 DECODE] lastHidden shape: [{string.Join(",", lastHidden.Dimensions.ToArray())}]");
                        Console.WriteLine($"[Step 0 DECODE] lastHidden[0,0,0:5]: [{lastHidden[0,0,0]:F4}, {lastHidden[0,0,1]:F4}, {lastHidden[0,0,2]:F4}, {lastHidden[0,0,3]:F4}, {lastHidden[0,0,4]:F4}]");
                        Console.WriteLine($"[Step 0 DECODE] codecSum[0,0,0:5]: [{codecSum[0,0,0]:F4}, {codecSum[0,0,1]:F4}, {codecSum[0,0,2]:F4}, {codecSum[0,0,3]:F4}, {codecSum[0,0,4]:F4}]");
                    }

                    // Copy KV cache tensors
                    pastKvTensors.Clear();
                    for (int i = 2; i < decodeOutputsList.Count; i++)
                    {
                        pastKvTensors.Add(CopyTensor(decodeOutputsList[i].AsTensor<float>()));
                    }
                    
                    if (step < 5 || step % 50 == 0)
                    {
                        Console.WriteLine($"[Step {step}] KV copy ({decodeOutputsList.Count - 2} tensors) took {stepSw.ElapsedMilliseconds - copyStart}ms, total step={stepSw.ElapsedMilliseconds}ms");
                    }
                }
            }
            else
            {
                // Fallback: re-run prefill (inefficient but works)
                // This shouldn't happen with proper KV cache handling
                throw new InvalidOperationException("KV cache not available for decode step");
            }
        }
        
        Console.WriteLine($"[GenerateCodes] Loop finished. Generated {generatedSteps.Count} steps in {sw.ElapsedMilliseconds}ms");

        // Convert generated steps to output format
        var codesList = new List<long[,]>();
        var hiddenList = new List<float[,]>();

        if (generatedSteps.Count == 0)
        {
            codesList.Add(new long[0, numCodeGroups]);
            hiddenList.Add(new float[0, HiddenSize]);
            return (codesList, hiddenList);
        }

        // Find effective length (up to EOS)
        var effectiveLen = generatedSteps.Count;
        for (int i = 0; i < generatedSteps.Count; i++)
        {
            if (generatedSteps[i][0] == eosTokenId)
            {
                effectiveLen = i;
                break;
            }
        }

        var codes = new long[effectiveLen, numCodeGroups];
        var hidden = new float[effectiveLen, HiddenSize];

        for (int t = 0; t < effectiveLen; t++)
        {
            for (int q = 0; q < numCodeGroups; q++)
            {
                codes[t, q] = generatedSteps[t][q];
            }
            for (int h = 0; h < hiddenSteps[t].Length && h < HiddenSize; h++)
            {
                hidden[t, h] = hiddenSteps[t][h];
            }
        }

        codesList.Add(codes);
        hiddenList.Add(hidden);

        return (codesList, hiddenList);
    }

    #endregion

    #region Sampling

    /// <summary>
    /// Samples a token from logits using top-k, top-p, and temperature.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long SampleToken(float[] logits, Random rng, bool doSample, int topK, float topP, float temperature)
    {
        if (!doSample || temperature <= 0)
        {
            // Greedy: return argmax
            return Array.IndexOf(logits, logits.Max());
        }

        // Apply temperature
        var scaled = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            scaled[i] = logits[i] / temperature;
        }

        // Apply top-k filtering
        if (topK > 0 && topK < logits.Length)
        {
            var threshold = scaled.OrderByDescending(x => x).Skip(topK - 1).First();
            for (int i = 0; i < scaled.Length; i++)
            {
                if (scaled[i] < threshold)
                    scaled[i] = float.NegativeInfinity;
            }
        }

        // Softmax
        var maxVal = scaled.Max();
        var exp = scaled.Select(x => MathF.Exp(x - maxVal)).ToArray();
        var sum = exp.Sum();
        var probs = exp.Select(x => x / sum).ToArray();

        // Apply top-p (nucleus) filtering
        if (topP < 1.0f)
        {
            var sorted = probs.Select((p, i) => (p, i)).OrderByDescending(x => x.p).ToList();
            float cumSum = 0;
            var mask = new bool[probs.Length];
            foreach (var (p, i) in sorted)
            {
                cumSum += p;
                mask[i] = true;
                if (cumSum > topP)
                    break;
            }
            for (int i = 0; i < probs.Length; i++)
            {
                if (!mask[i])
                    probs[i] = 0;
            }
            // Renormalize
            sum = probs.Sum();
            if (sum > 0)
            {
                for (int i = 0; i < probs.Length; i++)
                    probs[i] /= sum;
            }
        }

        // Sample from distribution
        var r = (float)rng.NextDouble();
        float cumulative = 0;
        for (int i = 0; i < probs.Length; i++)
        {
            cumulative += probs[i];
            if (r < cumulative)
                return i;
        }

        return probs.Length - 1;
    }

    #endregion

    #region Tensor Utilities

    /// <summary>
    /// Slices a tensor along a dimension.
    /// </summary>
    private static DenseTensor<float> SliceTensor(DenseTensor<float> tensor, int dim, int start, int end)
    {
        var dims = tensor.Dimensions.ToArray();
        var newDims = dims.ToArray();
        newDims[dim] = end - start;

        var result = new DenseTensor<float>(newDims);

        if (dims.Length == 3 && dim == 1)
        {
            for (int b = 0; b < dims[0]; b++)
            {
                for (int s = start; s < end; s++)
                {
                    for (int h = 0; h < dims[2]; h++)
                    {
                        result[b, s - start, h] = tensor[b, s, h];
                    }
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Concatenates two tensors along a dimension.
    /// </summary>
    private static DenseTensor<float> ConcatTensors(DenseTensor<float> a, DenseTensor<float> b, int dim)
    {
        var aDims = a.Dimensions.ToArray();
        var bDims = b.Dimensions.ToArray();
        var newDims = aDims.ToArray();
        newDims[dim] = aDims[dim] + bDims[dim];

        var result = new DenseTensor<float>(newDims);

        if (aDims.Length == 3 && dim == 1)
        {
            for (int batch = 0; batch < aDims[0]; batch++)
            {
                for (int s = 0; s < aDims[1]; s++)
                {
                    for (int h = 0; h < aDims[2]; h++)
                    {
                        result[batch, s, h] = a[batch, s, h];
                    }
                }
                for (int s = 0; s < bDims[1]; s++)
                {
                    for (int h = 0; h < bDims[2]; h++)
                    {
                        result[batch, aDims[1] + s, h] = b[batch, s, h];
                    }
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Concatenates a list of tensors along a dimension.
    /// </summary>
    private static DenseTensor<float> ConcatTensorList(List<DenseTensor<float>> tensors, int dim)
    {
        if (tensors.Count == 0)
            throw new ArgumentException("Cannot concatenate empty list");

        var result = tensors[0];
        for (int i = 1; i < tensors.Count; i++)
        {
            result = ConcatTensors(result, tensors[i], dim);
        }
        return result;
    }

    /// <summary>
    /// Adds two tensors element-wise.
    /// </summary>
    private static DenseTensor<float> AddTensors(DenseTensor<float> a, DenseTensor<float> b)
    {
        var dims = a.Dimensions.ToArray();
        var bDims = b.Dimensions.ToArray();
        var result = new DenseTensor<float>(dims);

        if (dims.Length == 3)
        {
            // Handle broadcasting on dimension 1
            var bSeq = bDims[1];
            for (int batch = 0; batch < dims[0]; batch++)
            {
                for (int s = 0; s < dims[1]; s++)
                {
                    var bIdx = bSeq == 1 ? 0 : s;
                    for (int h = 0; h < dims[2]; h++)
                    {
                        result[batch, s, h] = a[batch, s, h] + b[batch, bIdx, h];
                    }
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Repeats a tensor along a dimension.
    /// </summary>
    private static DenseTensor<float> RepeatTensor(DenseTensor<float> tensor, int count, int dim)
    {
        if (count <= 0)
        {
            var emptyDims = tensor.Dimensions.ToArray();
            emptyDims[dim] = 0;
            return new DenseTensor<float>(emptyDims);
        }

        var dims = tensor.Dimensions.ToArray();
        var newDims = dims.ToArray();
        newDims[dim] = dims[dim] * count;

        var result = new DenseTensor<float>(newDims);

        if (dims.Length == 3 && dim == 1)
        {
            for (int batch = 0; batch < dims[0]; batch++)
            {
                for (int rep = 0; rep < count; rep++)
                {
                    for (int s = 0; s < dims[1]; s++)
                    {
                        for (int h = 0; h < dims[2]; h++)
                        {
                            result[batch, rep * dims[1] + s, h] = tensor[batch, s, h];
                        }
                    }
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Creates a copy of a tensor using fast memory operations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static DenseTensor<float> CopyTensor(Tensor<float> tensor)
    {
        var dims = tensor.Dimensions.ToArray();
        var result = new DenseTensor<float>(dims);

        // Fast path: if source is DenseTensor, use Span copy
        if (tensor is DenseTensor<float> denseTensor)
        {
            denseTensor.Buffer.Span.CopyTo(result.Buffer.Span);
        }
        else
        {
            // Slow path: iterate for non-dense tensors
            var flatIndex = 0;
            foreach (var value in tensor)
            {
                result.Buffer.Span[flatIndex++] = value;
            }
        }

        return result;
    }

    #endregion
}
