namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call Kokoro settings. A null value uses the model default, shown in
/// <see cref="KokoroTts.DefaultOptions"/>.
/// </summary>
public sealed record KokoroGenerationOptions
{
    /// <summary>
    /// Voice name from the voice bank. Default: <see cref="KokoroTts.DefaultVoice"/>.
    /// </summary>
    public string? Voice { get; init; }

    /// <summary>
    /// Speech rate, from 0.5 to 2.0. Some exports accept only whole numbers and reject
    /// fractional values at generation time. Default: 1.0.
    /// </summary>
    public float? Speed { get; init; }

    /// <summary>
    /// espeak-ng language for phonemization. Default: the language of <see cref="Voice"/>,
    /// from its first letter (see <see cref="KokoroLanguages.FromVoice"/>).
    /// </summary>
    public string? Language { get; init; }

    /// <summary>Treats the input as phonemes and skips phonemization. Default: false.</summary>
    public bool? IsPhonemes { get; init; }

    /// <summary>Trims leading and trailing silence from each phoneme batch. Default: true.</summary>
    public bool? Trim { get; init; }

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal KokoroGenerationOptions WithDefaults(KokoroGenerationOptions defaults) => new()
    {
        Voice = Voice ?? defaults.Voice,
        Speed = Speed ?? defaults.Speed,
        Language = Language ?? defaults.Language,
        IsPhonemes = IsPhonemes ?? defaults.IsPhonemes,
        Trim = Trim ?? defaults.Trim
    };

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><see cref="Speed"/> is outside 0.5 to 2.0.</exception>
    /// <exception cref="ArgumentException"><see cref="Voice"/> or <see cref="Language"/> is empty.</exception>
    public void Validate()
    {
        // The negated range also rejects NaN.
        if (Speed is { } speed && !(speed >= 0.5f && speed <= 2.0f))
            throw new ArgumentOutOfRangeException(nameof(Speed), speed, "Speed must be between 0.5 and 2.0.");
        if (Voice is { Length: 0 })
            throw new ArgumentException("Voice cannot be empty.", nameof(Voice));
        if (Language is { Length: 0 })
            throw new ArgumentException("Language cannot be empty.", nameof(Language));
    }
}
