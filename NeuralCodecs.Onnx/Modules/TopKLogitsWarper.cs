using System;

namespace NeuralCodecs.Onnx.Modules;
    /// <summary>
/// Top-K logits warper that keeps only the top k tokens with highest probability.
/// </summary>
public class TopKLogitsWarper
{
    private readonly int _topK;

    public TopKLogitsWarper(int topK)
    {
        if (topK < 0)
        {
            throw new ArgumentException($"Top-K must be non-negative, but is {topK}", nameof(topK));
        }
        _topK = topK;
    }

    public float[,] ProcessLogits(float[,] scores)
    {
        if (_topK == 0)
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

            var threshold = _topK < vocabSize ? batchScores[_topK - 1].score : float.NegativeInfinity;

            for (int i = 0; i < vocabSize; i++)
            {
                result[batch, i] = scores[batch, i] < threshold ? float.NegativeInfinity : scores[batch, i];
            }
        }

        return result;
    }

    public float[] ProcessLogits(float[] scores)
    {
        if (_topK == 0)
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

        var threshold = _topK < vocabSize ? indexedScores[_topK - 1].score : float.NegativeInfinity;

        for (int i = 0; i < vocabSize; i++)
        {
            if (result[i] < threshold)
            {
                result[i] = float.NegativeInfinity;
            }
        }

        return result;
    }

    public int TopK => _topK;
}