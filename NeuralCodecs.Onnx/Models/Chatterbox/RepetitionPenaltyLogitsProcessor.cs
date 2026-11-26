using System;

namespace NeuralCodecs.Onnx.Models.Chatterbox;

/// <summary>
/// Repetition penalty logits processor for Chatterbox models.
/// Implements the same logic as transformers.generation.logits_process.RepetitionPenaltyLogitsProcessor
/// 
/// Applies a penalty to tokens that have already been generated to reduce repetition.
/// If a token's score is negative, it's multiplied by the penalty (making it more negative).
/// If positive, it's divided by the penalty (making it smaller).
/// </summary>
public class RepetitionPenaltyLogitsProcessor
{
    private readonly float _penalty;

    /// <summary>
    /// Initializes a new instance of RepetitionPenaltyLogitsProcessor.
    /// </summary>
    /// <param name="penalty">Repetition penalty value (must be &gt; 0).
    /// Values &gt; 1.0 discourage repetition, values &lt; 1.0 encourage it, 1.0 has no effect.</param>
    /// <exception cref="ArgumentException">Thrown when penalty is not a positive value</exception>
    public RepetitionPenaltyLogitsProcessor(float penalty)
    {
        if (penalty <= 0)
        {
            throw new ArgumentException($"Penalty must be a strictly positive float, but is {penalty}", nameof(penalty));
        }
        _penalty = penalty;
    }

    /// <summary>
    /// Applies repetition penalty to logits based on previously generated tokens.
    /// </summary>
    /// <param name="inputIds">Previously generated token IDs [batch_size, sequence_length]</param>
    /// <param name="scores">Current logits/scores [batch_size, vocabulary_size]</param>
    /// <returns>Modified logits with repetition penalty applied</returns>
    public float[,] ProcessLogits(long[,] inputIds, float[,] scores)
    {
        var batchSize = inputIds.GetLength(0);
        var sequenceLength = inputIds.GetLength(1);
        var vocabSize = scores.GetLength(1);

        var processedScores = new float[batchSize, vocabSize];

        // Copy original scores
        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < vocabSize; j++)
            {
                processedScores[i, j] = scores[i, j];
            }
        }

        // Apply repetition penalty
        for (int batchIdx = 0; batchIdx < batchSize; batchIdx++)
        {
            // Track which tokens have been seen to avoid applying penalty multiple times
            var seenTokens = new HashSet<long>();

            for (int seqIdx = 0; seqIdx < sequenceLength; seqIdx++)
            {
                var tokenId = inputIds[batchIdx, seqIdx];

                // Skip invalid token IDs and tokens already processed
                if (tokenId < 0 || tokenId >= vocabSize || seenTokens.Contains(tokenId))
                    continue;

                seenTokens.Add(tokenId);

                var originalScore = processedScores[batchIdx, tokenId];

                // Skip if score is NaN or infinite
                if (float.IsNaN(originalScore) || float.IsInfinity(originalScore))
                    continue;

                // Apply penalty: if score < 0, multiply by penalty; otherwise divide by penalty
                var penalizedScore = originalScore < 0 ? originalScore * _penalty : originalScore / _penalty;

                processedScores[batchIdx, tokenId] = penalizedScore;
            }
        }

        return processedScores;
    }

    /// <summary>
    /// Applies repetition penalty to logits based on previously generated tokens (1D version).
    /// </summary>
    /// <param name="inputIds">Previously generated token IDs [sequence_length]</param>
    /// <param name="scores">Current logits/scores [vocabulary_size]</param>
    /// <returns>Modified logits with repetition penalty applied</returns>
    public float[] ProcessLogits(long[] inputIds, float[] scores)
    {
        var vocabSize = scores.Length;
        var processedScores = new float[vocabSize];

        // Copy original scores
        Array.Copy(scores, processedScores, vocabSize);

        // Track which tokens have been seen to avoid applying penalty multiple times
        var seenTokens = new HashSet<long>();

        // Apply repetition penalty
        foreach (var tokenId in inputIds)
        {
            // Skip invalid token IDs and tokens already processed
            if (tokenId < 0 || tokenId >= vocabSize || seenTokens.Contains(tokenId))
                continue;

            seenTokens.Add(tokenId);

            var originalScore = processedScores[tokenId];

            // Skip if score is NaN or infinite
            if (float.IsNaN(originalScore) || float.IsInfinity(originalScore))
                continue;

            // Apply penalty: if score < 0, multiply by penalty; otherwise divide by penalty
            var penalizedScore = originalScore < 0 ? originalScore * _penalty : originalScore / _penalty;

            processedScores[tokenId] = penalizedScore;
        }

        return processedScores;
    }

    /// <summary>
    /// Applies repetition penalty in place. Each distinct token is penalized once.
    /// </summary>
    /// <param name="inputIds">Previously generated token IDs.</param>
    /// <param name="scores">Logits of one sequence, modified in place.</param>
    public void Apply(ReadOnlySpan<long> inputIds, Span<float> scores)
    {
        var vocabSize = scores.Length;
        var seenTokens = new HashSet<long>();

        foreach (var tokenId in inputIds)
        {
            if (tokenId < 0 || tokenId >= vocabSize || !seenTokens.Add(tokenId))
                continue;

            var originalScore = scores[(int)tokenId];
            if (!float.IsFinite(originalScore))
                continue;

            scores[(int)tokenId] = originalScore < 0 ? originalScore * _penalty : originalScore / _penalty;
        }
    }

    /// <summary>
    /// Gets the penalty value.
    /// </summary>
    public float Penalty => _penalty;
}
