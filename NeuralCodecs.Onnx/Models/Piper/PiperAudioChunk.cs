namespace NeuralCodecs.Onnx.Models.Piper;

/// <summary>
/// A chunk of synthesized audio. Backed by the owning <see cref="PiperSynthesizer"/>'s internal
/// buffers, which are overwritten on the next call to <see cref="PiperSynthesizer.SynthesizeNext"/>
/// - do not retain spans past that call.
/// </summary>
public readonly ref struct PiperAudioChunk
{
    public required ReadOnlySpan<float> Samples { get; init; }
    public required int SampleRate { get; init; }
    public required bool IsLast { get; init; }

    /// <summary>
    /// Phoneme codepoints aligned with <see cref="PhonemeIds"/>, grouped and separated by 0.
    /// </summary>
    public required ReadOnlySpan<int> Phonemes { get; init; }

    public required ReadOnlySpan<int> PhonemeIds { get; init; }
    public required ReadOnlySpan<int> Alignments { get; init; }
}