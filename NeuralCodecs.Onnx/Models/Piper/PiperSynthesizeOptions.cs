namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Settings for one Piper synthesis. The default value is valid: speaker 0 with the voice's own scales.
/// </summary>
/// <param name="SpeakerId">Speaker of a multi-speaker voice.</param>
/// <param name="LengthScale">
/// Duration multiplier, greater than 0. Above 1 speaks more slowly. Null uses the voice config.
/// </param>
/// <param name="NoiseScale">Variation of the audio, 0 or more. Null uses the voice config.</param>
/// <param name="NoiseWScale">Variation of phoneme durations, 0 or more. Null uses the voice config.</param>
public readonly record struct PiperSynthesizeOptions(
    long SpeakerId = 0,
    float? LengthScale = null,
    float? NoiseScale = null,
    float? NoiseWScale = null);
