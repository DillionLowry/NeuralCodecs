namespace NeuralCodecs.Onnx.Models.Piper;

/// <summary>
/// Represents a chunk of synthesized audio backed by the owning <see cref="PiperSynthesizer"/>'s internal
/// buffers. The buffers are overwritten on the next call to <see cref="PiperSynthesizer.SynthesizeNext"/>.
/// Do not retain spans after that call.
/// </summary>
public readonly ref struct PiperAudioChunk
{
    public required ReadOnlySpan<float> Samples { get; init; }
    public required int SampleRate { get; init; }
    public required bool IsLast { get; init; }

    /// <summary>
    /// Contains phoneme codepoints aligned with <see cref="PhonemeIds"/>.
    /// Groups are separated by zero.
    /// </summary>
    public required ReadOnlySpan<int> Phonemes { get; init; }

    public required ReadOnlySpan<int> PhonemeIds { get; init; }
    public required ReadOnlySpan<int> Alignments { get; init; }
}