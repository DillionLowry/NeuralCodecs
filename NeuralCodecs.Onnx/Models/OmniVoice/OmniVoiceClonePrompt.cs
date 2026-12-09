namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Reusable voice-clone conditioning created from reference audio by <see
/// cref="OmniVoiceTts.CreateVoice(string, string?, bool)"/>.
/// </summary>
public sealed class OmniVoiceClonePrompt
{
    /// <summary>Reference codes shaped (codebooks, frames).</summary>
    public required long[,] RefAudioTokens { get; init; }

    /// <summary>Transcript of the reference audio.</summary>
    public required string RefText { get; init; }

    /// <summary>
    /// RMS level of the reference audio before normalization. Output is scaled by rms / 0.1 when it
    /// is below 0.1.
    /// </summary>
    public required float RefRms { get; init; }
}
