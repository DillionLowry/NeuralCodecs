using System;

namespace NeuralCodecs.Onnx.Modules;
    /// <summary>
/// Min-P logits warper that filters tokens with probability less than min_p * max_probability.
/// </summary>
public class MinPLogitsWarper
{
    private readonly float _minP;

    public MinPLogitsWarper(float minP)
    {
        if (minP < 0 || minP > 1)
        {
            throw new ArgumentException($"Min-P must be in [0, 1], but is {minP}", nameof(minP));
        }
        _minP = minP;
    }

    public float[,] ProcessLogits(float[,] scores)
    {
        if (_minP <= 0)
            return scores;

        var batchSize = scores.GetLength(0);
        var vocabSize = scores.GetLength(1);
        var result = new float[batchSize, vocabSize];

        for (int batch = 0; batch < batchSize; batch++)
        {
            // Find max score for this batch
            var maxScore = float.NegativeInfinity;
            for (int i = 0; i < vocabSize; i++)
            {
                if (scores[batch, i] > maxScore)
                {
                    maxScore = scores[batch, i];
                }
            }

            // Compute threshold in probability space
            var maxProb = Math.Exp(maxScore - maxScore); // = 1.0
            var threshold = (float)Math.Log(_minP * maxProb) + maxScore;

            // Filter
            for (int i = 0; i < vocabSize; i++)
            {
                result[batch, i] = scores[batch, i] < threshold ? float.NegativeInfinity : scores[batch, i];
            }
        }

        return result;
    }

    public float[] ProcessLogits(float[] scores)
    {
        if (_minP <= 0)
            return scores;

        var vocabSize = scores.Length;
        var result = new float[vocabSize];
        Array.Copy(scores, result, vocabSize);

        var maxScore = float.NegativeInfinity;
        for (int i = 0; i < vocabSize; i++)
        {
            if (scores[i] > maxScore)
            {
                maxScore = scores[i];
            }
        }

        var threshold = (float)Math.Log(_minP) + maxScore;

        for (int i = 0; i < vocabSize; i++)
        {
            if (result[i] < threshold)
            {
                result[i] = float.NegativeInfinity;
            }
        }

        return result;
    }

    public float MinP => _minP;
}