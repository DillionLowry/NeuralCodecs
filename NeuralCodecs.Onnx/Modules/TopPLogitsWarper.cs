using System;

namespace NeuralCodecs.Onnx.Modules;
    /// <summary>
/// Top-P (nucleus) logits warper that keeps the smallest set of tokens whose cumulative probability >= p.
/// </summary>
public class TopPLogitsWarper
{
    private readonly float _topP;

    public TopPLogitsWarper(float topP)
    {
        if (topP < 0 || topP > 1)
        {
            throw new ArgumentException($"Top-P must be in [0, 1], but is {topP}", nameof(topP));
        }
        _topP = topP;
    }

    public float[,] ProcessLogits(float[,] scores)
    {
        if (_topP >= 1.0f)
            return scores;

        var batchSize = scores.GetLength(0);
        var vocabSize = scores.GetLength(1);
        var result = new float[batchSize, vocabSize];

        for (int batch = 0; batch < batchSize; batch++)
        {
            var batchScores = new (float score, int index)[vocabSize];
            for (int i = 0; i < vocabSize; i++)
            {
                batchScores[i] = (scores[batch, i], i);
            }

            Array.Sort(batchScores, (a, b) => b.score.CompareTo(a.score));

            // Compute softmax probabilities
            var maxScore = batchScores[0].score;
            var expSum = 0.0;
            for (int i = 0; i < vocabSize; i++)
            {
                expSum += Math.Exp(batchScores[i].score - maxScore);
            }

            // Find cutoff index
            var cumProb = 0.0;
            var cutoffIndex = vocabSize - 1;
            for (int i = 0; i < vocabSize; i++)
            {
                var prob = Math.Exp(batchScores[i].score - maxScore) / expSum;
                cumProb += prob;
                if (cumProb >= _topP)
                {
                    cutoffIndex = i;
                    break;
                }
            }

            // Create set of allowed indices
            var allowedIndices = new HashSet<int>();
            for (int i = 0; i <= cutoffIndex; i++)
            {
                allowedIndices.Add(batchScores[i].index);
            }

            // Apply filtering
            for (int i = 0; i < vocabSize; i++)
            {
                result[batch, i] = allowedIndices.Contains(i) ? scores[batch, i] : float.NegativeInfinity;
            }
        }

        return result;
    }

    public float[] ProcessLogits(float[] scores)
    {
        if (_topP >= 1.0f)
            return scores;

        var vocabSize = scores.Length;
        var result = new float[vocabSize];
        Array.Copy(scores, result, vocabSize);

        var indexedScores = new (float score, int index)[vocabSize];
        for (int i = 0; i < vocabSize; i++)
        {
            indexedScores[i] = (scores[i], i);
        }

        Array.Sort(indexedScores, (a, b) => b.score.CompareTo(a.score));

        // Compute softmax probabilities
        var maxScore = indexedScores[0].score;
        var expSum = 0.0;
        for (int i = 0; i < vocabSize; i++)
        {
            expSum += Math.Exp(indexedScores[i].score - maxScore);
        }

        // Find cutoff index
        var cumProb = 0.0;
        var cutoffIndex = vocabSize - 1;
        for (int i = 0; i < vocabSize; i++)
        {
            var prob = Math.Exp(indexedScores[i].score - maxScore) / expSum;
            cumProb += prob;
            if (cumProb >= _topP)
            {
                cutoffIndex = i;
                break;
            }
        }

        // Create set of allowed indices
        var allowedIndices = new HashSet<int>();
        for (int i = 0; i <= cutoffIndex; i++)
        {
            allowedIndices.Add(indexedScores[i].index);
        }

        // Apply filtering
        for (int i = 0; i < vocabSize; i++)
        {
            if (!allowedIndices.Contains(i))
            {
                result[i] = float.NegativeInfinity;
            }
        }

        return result;
    }

    public float TopP => _topP;
}