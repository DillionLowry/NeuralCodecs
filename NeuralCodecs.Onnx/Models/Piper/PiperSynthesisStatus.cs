namespace NeuralCodecs.Onnx.Models.Piper;

/// <summary>
/// Result of <see cref="PiperSynthesizer.SynthesizeNext"/>.
/// </summary>
public enum PiperSynthesisStatus
{
    /// <summary>A sentence was synthesized.</summary>
    Ok,
    /// <summary>No sentences remain. The chunk is empty.</summary>
    Done,
}