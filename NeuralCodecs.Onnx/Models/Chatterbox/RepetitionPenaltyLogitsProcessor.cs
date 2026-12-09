namespace NeuralCodecs.Onnx.Models;

/// <summary>Repetition penalty logits processor for Chatterbox models, with the same logic as transformers' <c>RepetitionPenaltyLogitsProcessor</c>.</summary>
/// <remarks>Applies a penalty to tokens that were already generated, to reduce repetition. A negative score is multiplied by the penalty, which makes it more negative. A positive score is divided by the penalty, which makes it smaller.</remarks>
internal class RepetitionPenaltyLogitsProcessor
{
    private readonly float _penalty;

    /// <summary>Initializes a new RepetitionPenaltyLogitsProcessor.</summary>
    /// <param name="penalty">Repetition penalty, which must be above 0. Values above 1.0 discourage repetition, values below 1.0 encourage it, and 1.0 has no effect</param>
    /// <exception cref="ArgumentException">The penalty is not a positive value</exception>
    public RepetitionPenaltyLogitsProcessor(float penalty)
    {
        if (penalty <= 0)
        {
            throw new ArgumentException($"Penalty must be a strictly positive float, but is {penalty}", nameof(penalty));
        }
        _penalty = penalty;
    }

    /// <summary>Applies the repetition penalty to logits based on previously generated tokens.</summary>
    /// <param name="inputIds">Previously generated token IDs, shape [batch_size, sequence_length]</param>
    /// <param name="scores">Logits or scores, shape [batch_size, vocabulary_size]</param>
    /// <returns>Logits with the repetition penalty applied</returns>
    public float[,] ProcessLogits(long[,] inputIds, float[,] scores)
    {
        var batchSize = inputIds.GetLength(0);
        var sequenceLength = inputIds.GetLength(1);
        var vocabSize = scores.GetLength(1);

        var processedScores = new float[batchSize, vocabSize];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < vocabSize; j++)
            {
                processedScores[i, j] = scores[i, j];
            }
        }

        for (int batchIdx = 0; batchIdx < batchSize; batchIdx++)
        {
            var seenTokens = new HashSet<long>();

            for (int seqIdx = 0; seqIdx < sequenceLength; seqIdx++)
            {
                var tokenId = inputIds[batchIdx, seqIdx];

                if (tokenId < 0 || tokenId >= vocabSize || seenTokens.Contains(tokenId))
                    continue;

                seenTokens.Add(tokenId);

                var originalScore = processedScores[batchIdx, tokenId];

                if (float.IsNaN(originalScore) || float.IsInfinity(originalScore))
                    continue;

                var penalizedScore = originalScore < 0 ? originalScore * _penalty : originalScore / _penalty;

                processedScores[batchIdx, tokenId] = penalizedScore;
            }
        }

        return processedScores;
    }

    /// <summary>Applies the repetition penalty to logits based on previously generated tokens, for a single sequence.</summary>
    /// <param name="inputIds">Previously generated token IDs, shape [sequence_length]</param>
    /// <param name="scores">Logits or scores, shape [vocabulary_size]</param>
    /// <returns>Logits with the repetition penalty applied</returns>
    public float[] ProcessLogits(long[] inputIds, float[] scores)
    {
        var vocabSize = scores.Length;
        var processedScores = new float[vocabSize];

        Array.Copy(scores, processedScores, vocabSize);

        var seenTokens = new HashSet<long>();

        foreach (var tokenId in inputIds)
        {
            if (tokenId < 0 || tokenId >= vocabSize || seenTokens.Contains(tokenId))
                continue;

            seenTokens.Add(tokenId);

            var originalScore = processedScores[tokenId];

            if (float.IsNaN(originalScore) || float.IsInfinity(originalScore))
                continue;

            var penalizedScore = originalScore < 0 ? originalScore * _penalty : originalScore / _penalty;

            processedScores[tokenId] = penalizedScore;
        }

        return processedScores;
    }

    // Marks tokens already penalized in the current Apply call. All entries are false between calls.
    private bool[] _seen = [];

    /// <summary>Applies the repetition penalty in place. Each distinct token is penalized once. Reuses one buffer between calls, so an instance must not be shared between threads.</summary>
    /// <param name="inputIds">Previously generated token IDs</param>
    /// <param name="scores">Logits of one sequence, modified in place</param>
    public void Apply(ReadOnlySpan<long> inputIds, Span<float> scores)
    {
        var vocabSize = scores.Length;
        if (_seen.Length < vocabSize)
            _seen = new bool[vocabSize];

        foreach (var tokenId in inputIds)
        {
            if (tokenId < 0 || tokenId >= vocabSize || _seen[tokenId])
                continue;

            _seen[tokenId] = true;
            var originalScore = scores[(int)tokenId];
            if (!float.IsFinite(originalScore))
                continue;

            scores[(int)tokenId] = originalScore < 0 ? originalScore * _penalty : originalScore / _penalty;
        }

        foreach (var tokenId in inputIds)
        {
            if (tokenId >= 0 && tokenId < vocabSize)
                _seen[tokenId] = false;
        }
    }

    /// <summary>
    /// Gets the penalty value.
    /// </summary>
    public float Penalty => _penalty;
}