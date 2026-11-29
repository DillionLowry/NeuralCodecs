using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call Supertonic settings. A null value uses the model default, shown in
/// <see cref="Supertonic.DefaultOptions"/>: 5 denoising steps, speed 1.05, 0.3 s of silence
/// between chunks and chunks of at most 300 characters.
/// </summary>
public sealed record SupertonicGenerationOptions
{
    /// <summary>
    /// A loaded voice style. Takes precedence over <see cref="VoiceStylePath"/> and avoids
    /// reloading the JSON on every call. Default: null.
    /// </summary>
    public SupertonicVoiceStyle? VoiceStyle { get; init; }

    /// <summary>
    /// Path to a voice style JSON file. Default: null. When neither this nor <see
    /// cref="VoiceStyle"/> is set, M1.json (or the first style) in a voice_styles folder inside or
    /// next to the model directory is used.
    /// </summary>
    public string? VoiceStylePath { get; init; }

    /// <summary>
    /// Number of denoising steps. More steps improve quality and take longer. Default: 5.
    /// Recommended range: 3 to 10.
    /// </summary>
    public int? TotalSteps { get; init; }

    /// <summary>
    /// Speech speed factor. Lower values speak slower. Default: 1.05. Recommended range: 0.9 to 1.5.
    /// </summary>
    public float? Speed { get; init; }

    /// <summary>Seconds of silence between text chunks. Default: 0.3.</summary>
    public float? SilenceDuration { get; init; }

    /// <summary>Longest text chunk in characters. Longer texts are split. Default: 300.</summary>
    public int? MaxChunkLength { get; init; }

    /// <summary>Seed of the initial noise. Default: null, which uses a different seed per call.</summary>
    public int? Seed { get; init; }

    /// <summary>The defaults of every Supertonic model.</summary>
    internal static SupertonicGenerationOptions ModelDefaults { get; } = new()
    {
        TotalSteps = 5,
        Speed = 1.05f,
        SilenceDuration = 0.3f,
        MaxChunkLength = 300
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal SupertonicGenerationOptions WithDefaults(SupertonicGenerationOptions defaults) => new()
    {
        VoiceStyle = VoiceStyle ?? defaults.VoiceStyle,
        VoiceStylePath = VoiceStylePath ?? defaults.VoiceStylePath,
        TotalSteps = TotalSteps ?? defaults.TotalSteps,
        Speed = Speed ?? defaults.Speed,
        SilenceDuration = SilenceDuration ?? defaults.SilenceDuration,
        MaxChunkLength = MaxChunkLength ?? defaults.MaxChunkLength,
        Seed = Seed ?? defaults.Seed
    };

    /// <summary>
    /// Checks the values that are set: <see cref="TotalSteps"/>, <see cref="Speed"/> and <see
    /// cref="MaxChunkLength"/> must be greater than 0, and <see cref="SilenceDuration"/> 0 or more.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public void Validate()
    {
        if (TotalSteps is { } steps)
            OptionChecks.Positive(steps, nameof(TotalSteps));
        if (Speed is { } speed)
            OptionChecks.Positive(speed, nameof(Speed));
        if (SilenceDuration is { } silence)
            OptionChecks.NonNegative(silence, nameof(SilenceDuration));
        if (MaxChunkLength is { } length)
            OptionChecks.Positive(length, nameof(MaxChunkLength));
    }

    /// <summary>10 denoising steps, speed 1.0 and 0.35 s of silence between chunks.</summary>
    public static SupertonicGenerationOptions HighQuality => new()
    {
        TotalSteps = 10,
        Speed = 1.0f,
        SilenceDuration = 0.35f
    };

    /// <summary>3 denoising steps, speed 1.1 and 0.25 s of silence between chunks.</summary>
    public static SupertonicGenerationOptions Fast => new()
    {
        TotalSteps = 3,
        Speed = 1.1f,
        SilenceDuration = 0.25f
    };
}
