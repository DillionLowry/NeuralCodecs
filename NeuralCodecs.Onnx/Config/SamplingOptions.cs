namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Token sampling settings shared by the autoregressive models. Each model derives its own options
/// from this record. A null value uses the loaded model's default, which the model's
/// <c>DefaultOptions</c> property shows.
/// </summary>
public abstract record SamplingOptions
{
    /// <summary>Softmax temperature. Higher values give more varied output.</summary>
    public float? Temperature { get; init; }

    /// <summary>Samples only from this many most likely tokens. 0 disables the limit.</summary>
    public int? TopK { get; init; }

    /// <summary>Samples only from the most likely tokens whose probabilities add up to this value (0 to 1].</summary>
    public float? TopP { get; init; }

    /// <summary>Divides the scores of tokens that were already generated. 1 disables it.</summary>
    public float? RepetitionPenalty { get; init; }

    /// <summary>Samples tokens when true, and picks the most likely token when false.</summary>
    public bool? DoSample { get; init; }

    /// <summary>Random seed for reproducible sampling. Null uses a new seed for each call.</summary>
    public int? Seed { get; init; }

    /// <summary>Creates options with every value unset.</summary>
    protected SamplingOptions()
    {
    }

    /// <summary>
    /// Copies the sampling values of <paramref name="options"/>, taking each unset one from
    /// <paramref name="defaults"/>.
    /// </summary>
    protected SamplingOptions(SamplingOptions options, SamplingOptions defaults)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(defaults);
        Temperature = options.Temperature ?? defaults.Temperature;
        TopK = options.TopK ?? defaults.TopK;
        TopP = options.TopP ?? defaults.TopP;
        RepetitionPenalty = options.RepetitionPenalty ?? defaults.RepetitionPenalty;
        DoSample = options.DoSample ?? defaults.DoSample;
        Seed = options.Seed ?? defaults.Seed;
    }

    /// <summary>
    /// Checks the values that are set. A model checks its merged options, where every value is set.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public virtual void Validate()
    {
        OptionChecks.Sampling(DoSample, Temperature, TopK, TopP);
        if (RepetitionPenalty is { } penalty)
            OptionChecks.Positive(penalty, nameof(RepetitionPenalty));
    }
}
