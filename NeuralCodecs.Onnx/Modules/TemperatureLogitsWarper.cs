namespace NeuralCodecs.Onnx.Modules;

/// <summary>
/// Temperature logits warper that scales logits by temperature.
/// Lower temperature makes the distribution sharper (more confident), higher makes it flatter (more random).
/// </summary>
public class TemperatureLogitsWarper
{
    private readonly float _temperature;

    public TemperatureLogitsWarper(float temperature)
    {
        if (temperature <= 0)
        {
            throw new ArgumentException($"Temperature must be strictly positive, but is {temperature}", nameof(temperature));
        }
        _temperature = temperature;
    }

    public float[,] ProcessLogits(float[,] scores)
    {
        if (Math.Abs(_temperature - 1.0f) < 1e-6f)
            return scores;

        var batchSize = scores.GetLength(0);
        var vocabSize = scores.GetLength(1);
        var result = new float[batchSize, vocabSize];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < vocabSize; j++)
            {
                result[i, j] = scores[i, j] / _temperature;
            }
        }

        return result;
    }

    public float[] ProcessLogits(float[] scores)
    {
        if (Math.Abs(_temperature - 1.0f) < 1e-6f)
            return scores;

        var result = new float[scores.Length];
        for (int i = 0; i < scores.Length; i++)
        {
            result[i] = scores[i] / _temperature;
        }
        return result;
    }

    public float Temperature => _temperature;
}