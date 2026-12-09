using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call Chatterbox settings. A null value uses the model default, shown in
/// <see cref="Chatterbox.DefaultOptions"/>. Standard decodes greedily, as the reference ONNX
/// script does, with temperature 0.8, top-k 50, top-p 0.9 and repetition penalty 1.2 for
/// sampling. Turbo samples with temperature 0.8, top-k 1000, top-p 0.95, repetition penalty 1.2
/// and 2 decoder steps, and normalizes the reference voice to -27 LUFS.
/// <see cref="SamplingOptions.Seed"/> fixes the speech tokens. The audio still differs between
/// runs, because the decoder exports draw unseeded noise.
/// </summary>
public sealed record ChatterboxGenerationOptions : SamplingOptions
{
    /// <summary>
    /// Path to a reference audio file to clone the voice from. Only the first 10 seconds are used,
    /// as upstream does. Default: null, which uses default_voice.wav in the model directory.
    /// </summary>
    public string? TargetVoicePath { get; init; }

    /// <summary>
    /// Most speech tokens to generate. Default: 2048. Standard allows at most 4100 (its speech
    /// position table). In both models the voice conditioning, the prompt and MaxNewTokens must
    /// fit the language model's positions, or generation is rejected with <see
    /// cref="ArgumentException"/> before it starts.
    /// </summary>
    public int? MaxNewTokens { get; init; }

    /// <summary>
    /// Fewest speech tokens to generate: the stop token is suppressed until this many tokens
    /// exist. Default: 0.
    /// </summary>
    public int? MinNewTokens { get; init; }

    /// <summary>
    /// Emotion exaggeration for the cloned voice, 0 or more. Default: 0.5 (neutral). Higher values
    /// make the voice more expressive but less stable. Used by Standard only.
    /// </summary>
    public float? Exaggeration { get; init; }

    /// <summary>
    /// Min-p sampling: tokens less likely than <c>MinP</c> times the most likely token are dropped
    /// after temperature, top-k and top-p. Applies when <see cref="SamplingOptions.DoSample"/> is
    /// true. Zero turns it off. Default: 0.
    /// </summary>
    public float? MinP { get; init; }

    /// <summary>
    /// Whether to scale the reference voice to <see cref="TargetLoudnessLufs"/> before encoding it,
    /// as the Python Chatterbox Turbo pipeline does with pyloudnorm. Default: true for Turbo, to
    /// match that pipeline, and false for Standard, which feeds the reference audio unchanged.
    /// </summary>
    public bool? NormalizeLoudness { get; init; }

    /// <summary>
    /// Integrated loudness, in LUFS, that <see cref="NormalizeLoudness"/> scales the reference
    /// voice to. Default: -27, the Python Chatterbox Turbo target.
    /// </summary>
    public double? TargetLoudnessLufs { get; init; }

    /// <summary>
    /// Number of CFM decoder steps, for exports that take <c>n_timesteps</c>. It has no effect on
    /// the published Standard and Turbo exports, which bake the schedule into the graph.
    /// Default: 10 for Standard, 2 for Turbo.
    /// </summary>
    public int? CfmSteps { get; init; }

    /// <summary>Creates options with every value unset.</summary>
    public ChatterboxGenerationOptions()
    {
    }

    private ChatterboxGenerationOptions(ChatterboxGenerationOptions options, ChatterboxGenerationOptions defaults)
        : base(options, defaults)
    {
        TargetVoicePath = options.TargetVoicePath ?? defaults.TargetVoicePath;
        MaxNewTokens = options.MaxNewTokens ?? defaults.MaxNewTokens;
        MinNewTokens = options.MinNewTokens ?? defaults.MinNewTokens;
        Exaggeration = options.Exaggeration ?? defaults.Exaggeration;
        MinP = options.MinP ?? defaults.MinP;
        NormalizeLoudness = options.NormalizeLoudness ?? defaults.NormalizeLoudness;
        TargetLoudnessLufs = options.TargetLoudnessLufs ?? defaults.TargetLoudnessLufs;
        CfmSteps = options.CfmSteps ?? defaults.CfmSteps;
    }

    /// <summary>The defaults of Standard models.</summary>
    internal static ChatterboxGenerationOptions StandardDefaults { get; } = new()
    {
        Temperature = 0.8f,
        TopK = 50,
        TopP = 0.9f,
        RepetitionPenalty = 1.2f,
        DoSample = false,
        MaxNewTokens = 2048,
        MinNewTokens = 0,
        Exaggeration = 0.5f,
        MinP = 0f,
        NormalizeLoudness = false,
        TargetLoudnessLufs = -27.0,
        CfmSteps = 10
    };

    /// <summary>The defaults of Turbo models.</summary>
    internal static ChatterboxGenerationOptions TurboDefaults { get; } = StandardDefaults with
    {
        TopK = 1000,
        TopP = 0.95f,
        DoSample = true,
        NormalizeLoudness = true,
        CfmSteps = 2
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal ChatterboxGenerationOptions WithDefaults(ChatterboxGenerationOptions defaults) => new(this, defaults);

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        if (MaxNewTokens is { } max)
            OptionChecks.Positive(max, nameof(MaxNewTokens));
        if (MinNewTokens is { } min)
        {
            OptionChecks.NonNegative(min, nameof(MinNewTokens));
            if (MaxNewTokens is { } limit && min > limit)
            {
                throw new ArgumentOutOfRangeException(nameof(MinNewTokens), min,
                    $"MinNewTokens must be between 0 and MaxNewTokens ({limit}).");
            }
        }
        if (Exaggeration is { } exaggeration)
            OptionChecks.NonNegative(exaggeration, nameof(Exaggeration));
        if (MinP is { } minP)
            OptionChecks.InRange(minP, 0, 1, nameof(MinP));
        if (CfmSteps is { } steps)
            OptionChecks.Positive(steps, nameof(CfmSteps));
        if (TargetLoudnessLufs is { } lufs)
            OptionChecks.Finite(lufs, nameof(TargetLoudnessLufs));
    }

    /// <summary>
    /// Checks the values that are set, then <see cref="MaxNewTokens"/> against the positions of
    /// <paramref name="config"/>.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    internal void Validate(ChatterboxConfig config)
    {
        Validate();
        var limit = config.MaxNewTokensLimit;
        if (MaxNewTokens > limit)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxNewTokens), MaxNewTokens,
                $"MaxNewTokens ({MaxNewTokens}) exceeds the model limit ({limit}).");
        }
    }

    /// <summary>Sampling with temperature 1 and exaggeration 0.3.</summary>
    public static ChatterboxGenerationOptions Fast => new()
    {
        DoSample = true,
        Temperature = 1.0f,
        Exaggeration = 0.3f
    };

    /// <summary>Sampling with temperature 0.6, top-p 0.95 and exaggeration 0.7.</summary>
    public static ChatterboxGenerationOptions HighQuality => new()
    {
        DoSample = true,
        Temperature = 0.6f,
        Exaggeration = 0.7f,
        TopP = 0.95f
    };

    /// <summary>
    /// Sampling with temperature 0.7, exaggeration 0.2 and repetition penalty 1.1, for a stable
    /// cloned voice.
    /// </summary>
    public static ChatterboxGenerationOptions Conservative => new()
    {
        DoSample = true,
        Temperature = 0.7f,
        Exaggeration = 0.2f,
        RepetitionPenalty = 1.1f
    };
}
