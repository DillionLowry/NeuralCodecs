using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralCodecs.Onnx.Modules.OuteTTS;

/// <summary>
/// Custom generator for OuteTTS with proper repetition penalty and min_p sampling.
/// Bypasses ONNX Runtime GenAI limitations to implement OuteTTS v1.0 requirements.
/// </summary>
public class CustomGenerator : IDisposable
{
    private readonly InferenceSession _session;
    private bool _disposed;

    // Model architecture constants for OuteTTS v1.0-1B (Llama3.2 based)
    private const int NUM_LAYERS = 16;
    private const int NUM_HEADS = 8;
    private const int HEAD_DIM = 64;

    public CustomGenerator(InferenceSession session)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
    }

    /// <summary>
    /// Generates tokens using autoregressive decoding with proper sampling.
    /// </summary>
    public long[] Generate(
        long[] promptTokens,
        int maxLength = 2048,
        float temperature = 0.4f,
        int topK = 40,
        float topP = 0.9f,
        float minP = 0.05f,
        float repetitionPenalty = 1.1f,
        long? eosTokenId = null)
    {
        if (promptTokens == null || promptTokens.Length == 0)
            throw new ArgumentException("Prompt tokens cannot be null or empty", nameof(promptTokens));

        const int batchSize = 1;
        var seqLen = promptTokens.Length;
        var generated = new List<long>(promptTokens);

        Console.WriteLine($"Starting generation from {seqLen} tokens, max_length={maxLength}");

        IDisposableReadOnlyCollection<DisposableNamedOnnxValue>? pastKeyValues = null;

        for (int step = 0; step < maxLength - seqLen; step++)
        {
            // Prepare inputs for current step
            var inputs = new List<NamedOnnxValue>();

            if (pastKeyValues == null)
            {
                // First forward pass - use full sequence
                var currentInputIds = generated.ToArray();
                var currentAttentionMask = Enumerable.Repeat(1L, generated.Count).ToArray();
                var positionIds = Enumerable.Range(0, generated.Count).Select(i => (long)i).ToArray();

                inputs.Add(CreateTensor("input_ids", currentInputIds, new[] { batchSize, generated.Count }));
                inputs.Add(CreateTensor("attention_mask", currentAttentionMask, new[] { batchSize, generated.Count }));
                inputs.Add(CreateTensor("position_ids", positionIds, new[] { batchSize, generated.Count }));

                // Add empty past key values for first forward pass
                for (int layer = 0; layer < NUM_LAYERS; layer++)
                {
                    var emptyKey = new DenseTensor<float>(new[] { batchSize, NUM_HEADS, 0, HEAD_DIM });
                    var emptyValue = new DenseTensor<float>(new[] { batchSize, NUM_HEADS, 0, HEAD_DIM });
                    inputs.Add(NamedOnnxValue.CreateFromTensor($"past_key_values.{layer}.key", emptyKey));
                    inputs.Add(NamedOnnxValue.CreateFromTensor($"past_key_values.{layer}.value", emptyValue));
                }
            }
            else
            {
                // Subsequent passes - use only last token
                var lastToken = new[] { generated[^1] };
                var totalLength = generated.Count;
                var currentAttentionMask = Enumerable.Repeat(1L, totalLength).ToArray();
                var positionIds = new[] { (long)(totalLength - 1) };

                inputs.Add(CreateTensor("input_ids", lastToken, new[] { batchSize, 1 }));
                inputs.Add(CreateTensor("attention_mask", currentAttentionMask, new[] { batchSize, totalLength }));
                inputs.Add(CreateTensor("position_ids", positionIds, new[] { batchSize, 1 }));

                // Add past key values from previous step
                foreach (var kvp in pastKeyValues)
                {
                    if (kvp.Name.StartsWith("present."))
                    {
                        var newName = kvp.Name.Replace("present.", "past_key_values.");
                        var tensor = kvp.AsTensor<float>();
                        inputs.Add(NamedOnnxValue.CreateFromTensor(newName, tensor));
                    }
                }
            }

            // Run forward pass
            var outputs = _session.Run(inputs);
            
            // Extract logits
            var logitsArray = outputs[0].AsEnumerable<float>().ToArray();
            var logitsTensorShape = outputs[0].AsTensor<float>().Dimensions.ToArray();
            var vocabSize = logitsTensorShape[logitsTensorShape.Length - 1];
            var nextTokenLogits = logitsArray.Skip(logitsArray.Length - vocabSize).Take(vocabSize).ToArray();

            // Dispose old past key values and store new ones
            pastKeyValues?.Dispose();
            pastKeyValues = outputs;

            // Apply repetition penalty to unique tokens in 64-token window (CRITICAL for OuteTTS)
            if (repetitionPenalty != 1.0f)
            {
                ApplyRepetitionPenalty(nextTokenLogits, generated, repetitionPenalty, vocabSize);
            }

            // Apply temperature
            if (temperature != 1.0f)
            {
                for (int i = 0; i < nextTokenLogits.Length; i++)
                {
                    nextTokenLogits[i] /= temperature;
                }
            }

            // Sample next token
            var nextToken = SampleToken(nextTokenLogits, topK, topP, minP);
            generated.Add(nextToken);

            // Check for EOS
            if (eosTokenId.HasValue && nextToken == eosTokenId.Value)
            {
                Console.WriteLine($"EOS token reached at step {step + 1}");
                break;
            }

            if ((step + 1) % 100 == 0)
            {
                Console.WriteLine($"Generated {step + 1} tokens");
            }
        }

        pastKeyValues?.Dispose();
        Console.WriteLine($"Generation complete: {generated.Count} total tokens");
        return generated.ToArray();
    }

    /// <summary>
    /// Applies repetition penalty to UNIQUE tokens in the 64-token window.
    /// CRITICAL: Uses HashSet to ensure each unique token is penalized exactly once.
    /// </summary>
    private void ApplyRepetitionPenalty(float[] logits, List<long> generated, float penalty, int vocabSize)
    {
        const int WINDOW_SIZE = 64;
        int startIdx = Math.Max(0, generated.Count - WINDOW_SIZE);
        
        // Use HashSet to get unique tokens in the window (CRITICAL FIX)
        var uniqueTokens = new HashSet<long>(generated.Skip(startIdx));
        
        foreach (var tokenId in uniqueTokens)
        {
            if (tokenId >= 0 && tokenId < vocabSize)
            {
                if (logits[tokenId] > 0)
                    logits[tokenId] /= penalty;
                else
                    logits[tokenId] *= penalty;
            }
        }
    }

    /// <summary>
    /// Samples next token using top-k, top-p, and min-p filtering.
    /// </summary>
    private long SampleToken(float[] logits, int topK, float topP, float minP)
    {
        // Convert to probabilities
        var maxLogit = logits.Max();
        var expLogits = logits.Select(l => (float)Math.Exp(l - maxLogit)).ToArray();
        var sumExp = expLogits.Sum();
        var probs = expLogits.Select(e => e / sumExp).ToArray();

        // Apply min-p filtering (CRITICAL for OuteTTS quality)
        var maxProb = probs.Max();
        var minPThreshold = minP * maxProb;
        for (int i = 0; i < probs.Length; i++)
        {
            if (probs[i] < minPThreshold)
                probs[i] = 0.0f;
        }

        // Renormalize after min-p filtering
        sumExp = probs.Sum();
        if (sumExp > 0)
        {
            for (int i = 0; i < probs.Length; i++)
                probs[i] /= sumExp;
        }

        // Create array of (index, probability) pairs and sort by probability descending
        var probPairs = probs.Select((p, i) => (Index: i, Prob: p))
                             .Where(pair => pair.Prob > 0)
                             .OrderByDescending(pair => pair.Prob)
                             .ToArray();

        if (probPairs.Length == 0)
        {
            // Fallback: if all probs are 0, sample from original logits
            return SampleFromLogits(logits);
        }

        // Apply top-k filtering
        if (topK > 0 && probPairs.Length > topK)
        {
            probPairs = probPairs.Take(topK).ToArray();
        }

        // Apply top-p (nucleus) filtering
        float cumulativeProb = 0.0f;
        int cutoffIndex = probPairs.Length;
        for (int i = 0; i < probPairs.Length; i++)
        {
            cumulativeProb += probPairs[i].Prob;
            if (cumulativeProb >= topP)
            {
                cutoffIndex = i + 1;
                break;
            }
        }
        probPairs = probPairs.Take(cutoffIndex).ToArray();

        // Renormalize
        var totalProb = probPairs.Sum(pair => pair.Prob);
        var normalizedProbs = probPairs.Select(pair => pair.Prob / totalProb).ToArray();

        // Sample from the filtered distribution
        var rand = new Random().NextDouble();
        cumulativeProb = 0.0f;
        for (int i = 0; i < normalizedProbs.Length; i++)
        {
            cumulativeProb += normalizedProbs[i];
            if (rand < cumulativeProb)
            {
                return probPairs[i].Index;
            }
        }

        // Fallback: return highest probability token
        return probPairs[0].Index;
    }

    /// <summary>
    /// Fallback sampling directly from logits.
    /// </summary>
    private long SampleFromLogits(float[] logits)
    {
        var maxLogit = logits.Max();
        var expLogits = logits.Select(l => (float)Math.Exp(l - maxLogit)).ToArray();
        var sumExp = expLogits.Sum();
        
        var rand = new Random().NextDouble();
        float cumProb = 0.0f;
        for (int i = 0; i < expLogits.Length; i++)
        {
            cumProb += expLogits[i] / sumExp;
            if (rand < cumProb)
                return i;
        }
        
        return expLogits.Length - 1;
    }

    /// <summary>
    /// Creates a NamedOnnxValue tensor from long array data.
    /// </summary>
    private NamedOnnxValue CreateTensor(string name, long[] data, int[] shape)
    {
        var tensor = new DenseTensor<long>(data, shape);
        return NamedOnnxValue.CreateFromTensor(name, tensor);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
        }
    }
}
