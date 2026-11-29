using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call Piper settings. A null value uses the voice default, shown in
/// <see cref="PiperSynthesizer.DefaultOptions"/>: speaker 0 and the scales of the voice config.
/// </summary>
public sealed record PiperGenerationOptions
{
    /// <summary>Speaker of a multi-speaker voice. Default: 0.</summary>
    public long? SpeakerId { get; init; }

    /// <summary>
    /// Duration multiplier, greater than 0. Above 1 speaks more slowly. Default: the voice config's
    /// length_scale, or 1.
    /// </summary>
    public float? LengthScale { get; init; }

    /// <summary>Variation of the audio, 0 or more. Default: the voice config's noise_scale, or 0.667.</summary>
    public float? NoiseScale { get; init; }

    /// <summary>
    /// Variation of phoneme durations, 0 or more. Default: the voice config's noise_w, or 0.8.
    /// </summary>
    public float? NoiseWScale { get; init; }

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal PiperGenerationOptions WithDefaults(PiperGenerationOptions defaults) => new()
    {
        SpeakerId = SpeakerId ?? defaults.SpeakerId,
        LengthScale = LengthScale ?? defaults.LengthScale,
        NoiseScale = NoiseScale ?? defaults.NoiseScale,
        NoiseWScale = NoiseWScale ?? defaults.NoiseWScale
    };

    /// <summary>
    /// Checks the values that are set. The speaker is checked against the voice when generation
    /// starts.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public void Validate()
    {
        if (SpeakerId is < 0)
            throw new ArgumentOutOfRangeException(nameof(SpeakerId), SpeakerId, "SpeakerId must be 0 or more.");
        if (LengthScale is { } length)
            OptionChecks.Positive(length, nameof(LengthScale));
        if (NoiseScale is { } noise)
            OptionChecks.NonNegative(noise, nameof(NoiseScale));
        if (NoiseWScale is { } noiseW)
            OptionChecks.NonNegative(noiseW, nameof(NoiseWScale));
    }
}
