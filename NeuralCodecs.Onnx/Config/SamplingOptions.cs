namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Per-call sampling settings shared by token-generating models.
/// </summary>
/// <remarks>Each model supplies its own tuned defaults through the constructor.</remarks>
public abstract class SamplingOptions
{
    /// <summary>
    /// Initializes the options with a model's tuned defaults.
    /// </summary>
    protected SamplingOptions(float temperature, int topK, float topP, float repetitionPenalty)
    {
        Temperature = temperature;
        TopK = topK;
        TopP = topP;
        RepetitionPenalty = repetitionPenalty;
    }

    /// <summary>
    /// Sampling temperature. Higher values produce more varied output.
    /// </summary>
    public float Temperature { get; set; }

    /// <summary>
    /// Number of highest-probability tokens considered when sampling.
    /// </summary>
    public int TopK { get; set; }

    /// <summary>
    /// Nucleus sampling threshold.
    /// </summary>
    public float TopP { get; set; }

    /// <summary>
    /// Penalty applied to previously generated tokens.
    /// </summary>
    public float RepetitionPenalty { get; set; }

    /// <summary>
    /// Uses sampling when true and greedy decoding when false.
    /// </summary>
    public bool DoSample { get; set; } = true;

    /// <summary>
    /// Seed for reproducible sampling. Null uses non-deterministic sampling.
    /// </summary>
    public int? Seed { get; set; }
}