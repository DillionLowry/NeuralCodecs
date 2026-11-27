namespace NeuralCodecs.Onnx.Models.Piper;

/// <summary>
/// Represents a chunk of synthesized audio backed by the owning <see cref="PiperSynthesizer"/>'s internal
/// buffers. The buffers are overwritten on the next call to <see cref="PiperSynthesizer.SynthesizeNext"/>.
/// Do not retain spans after that call.
/// </summary>
public readonly ref struct PiperAudioChunk
{
    /// <summary>
    /// Audio of one sentence.
    /// </summary>
    public required ReadOnlySpan<float> Samples { get; init; }
    /// <summary>
    /// Sample rate of <see cref="Samples"/>, in Hz.
    /// </summary>
    public required int SampleRate { get; init; }
    /// <summary>
    /// Whether this is the last sentence of the text.
    /// </summary>
    public required bool IsLast { get; init; }

    /// <summary>
    /// Contains phoneme codepoints aligned with <see cref="PhonemeIds"/>.
    /// Groups are separated by zero.
    /// </summary>
    public required ReadOnlySpan<int> Phonemes { get; init; }

    /// <summary>
    /// Phoneme IDs the model received for this sentence.
    /// </summary>
    public required ReadOnlySpan<int> PhonemeIds { get; init; }
    /// <summary>
    /// Number of audio samples for each phoneme ID. Empty when the voice model does not output
    /// alignments.
    /// </summary>
    public required ReadOnlySpan<int> Alignments { get; init; }
}