using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call KittenTTS settings. A null value uses the model default, shown in
/// <see cref="KittenTts.DefaultOptions"/>.
/// </summary>
public sealed record KittenTtsGenerationOptions
{
    /// <summary>
    /// Friendly voice name or underlying voice identifier. See <see cref="KittenTts.Voices"/>.
    /// Default: expr-voice-5-m.
    /// </summary>
    public string? Voice { get; init; }

    /// <summary>
    /// Speech rate multiplier, applied on top of the voice's speed prior. Default: 1.0.
    /// </summary>
    public float? Speed { get; init; }

    /// <summary>
    /// Applies the reference text cleanup (numbers, abbreviations) before chunking. Default: true.
    /// </summary>
    public bool? CleanText { get; init; }

    /// <summary>The defaults of every KittenTTS model.</summary>
    internal static KittenTtsGenerationOptions ModelDefaults { get; } = new()
    {
        Voice = "expr-voice-5-m",
        Speed = 1f,
        CleanText = true
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal KittenTtsGenerationOptions WithDefaults(KittenTtsGenerationOptions defaults) => new()
    {
        Voice = Voice ?? defaults.Voice,
        Speed = Speed ?? defaults.Speed,
        CleanText = CleanText ?? defaults.CleanText
    };

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><see cref="Speed"/> is not greater than 0.</exception>
    public void Validate()
    {
        // OptionChecks.Positive also rejects NaN.
        if (Speed is { } speed)
            OptionChecks.Positive(speed, nameof(Speed));
    }
}
