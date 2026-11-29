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
    /// The phoneme codepoint behind each entry of <see cref="PhonemeIds"/>, in the grouped layout
    /// of libpiper: a group repeats one codepoint once per id it produced (usually the phoneme id
    /// and the following pad) and ends with a zero. Without the zeros there is exactly one
    /// codepoint per id, so this span is longer than <see cref="PhonemeIds"/> and is not indexed
    /// like it. The sentence start and end appear as <c>^</c> and <c>$</c>.
    /// </summary>
    public required ReadOnlySpan<int> Phonemes { get; init; }

    /// <summary>
    /// Phoneme IDs the model received for this sentence.
    /// </summary>
    public required ReadOnlySpan<int> PhonemeIds { get; init; }
    /// <summary>
    /// Number of audio samples for each entry of <see cref="PhonemeIds"/>. Empty unless the voice
    /// model has a second output with the frame count of each id, as models patched with
    /// upstream's <c>piper.patch_voice_with_alignment</c> do.
    /// </summary>
    public required ReadOnlySpan<int> Alignments { get; init; }
}