using System;

namespace NeuralCodecs.Onnx.Modules.Chatterbox;

/// <summary>
/// Repetition penalty logits processor for Chatterbox model.
/// Based on the Python implementation from the Chatterbox example.
/// </summary>
public class RepetitionPenaltyLogitsProcessor
{
    private readonly float _penalty;

    /// <summary>
    /// Initializes a new instance of RepetitionPenaltyLogitsProcessor.
    /// </summary>
    /// <param name="penalty">Repetition penalty value (must be > 0)</param>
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
            for (int seqIdx = 0; seqIdx < sequenceLength; seqIdx++)
            {
                var tokenId = inputIds[batchIdx, seqIdx];
                if (tokenId >= 0 && tokenId < vocabSize)
                {
                    var originalScore = processedScores[batchIdx, tokenId];
                    
                    // Apply penalty: if score < 0, multiply by penalty; otherwise divide by penalty
                    var penalizedScore = originalScore < 0 ? originalScore * _penalty : originalScore / _penalty;
                    
                    processedScores[batchIdx, tokenId] = penalizedScore;
                }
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

        // Apply repetition penalty
        foreach (var tokenId in inputIds)
        {
            if (tokenId >= 0 && tokenId < vocabSize)
            {
                var originalScore = processedScores[tokenId];
                
                // Apply penalty: if score < 0, multiply by penalty; otherwise divide by penalty
                var penalizedScore = originalScore < 0 ? originalScore * _penalty : originalScore / _penalty;
                
                processedScores[tokenId] = penalizedScore;
            }
        }

        return processedScores;
    }

    /// <summary>
    /// Gets the penalty value.
    /// </summary>
    public float Penalty => _penalty;
}