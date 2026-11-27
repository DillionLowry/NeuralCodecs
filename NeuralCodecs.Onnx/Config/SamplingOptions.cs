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
    /// Sampling temperature. Higher values produce more varied output. Must be greater than 0
    /// when <see cref="DoSample"/> is true.
    /// </summary>
    public float Temperature { get; set; }

    /// <summary>
    /// Number of highest-probability tokens considered when sampling. 0 turns the filter off.
    /// </summary>
    public int TopK { get; set; }

    /// <summary>
    /// Nucleus sampling threshold, greater than 0 and at most 1. 1 turns the filter off.
    /// </summary>
    public float TopP { get; set; }

    /// <summary>
    /// Penalty applied to previously generated tokens. Must be greater than 0. 1 turns it off.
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

    /// <summary>
    /// Checks the sampling settings. Models call this before generating; subclasses add their
    /// own settings.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    public virtual void Validate()
    {
        OptionChecks.Sampling(DoSample, Temperature, TopK, TopP);
        OptionChecks.Positive(RepetitionPenalty, nameof(RepetitionPenalty));
    }
}