namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// One sentence of generated audio, backed by the owning <see cref="PiperSynthesizer"/>'s internal
/// buffers. The next call to <see cref="PiperSynthesizer.TryGenerateNext"/> overwrites them, so spans
/// must not be kept past that call.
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
    /// Phoneme codepoints in libpiper's grouped layout. Each group repeats one codepoint per id it
    /// produced (usually the phoneme id and the following pad) and ends with a zero. This span is
    /// longer than <see cref="PhonemeIds"/> and cannot be indexed with it. The sentence start and
    /// end appear as <c>^</c> and <c>$</c>.
    /// </summary>
    public required ReadOnlySpan<int> Phonemes { get; init; }

    /// <summary>
    /// Phoneme IDs the model received for this sentence.
    /// </summary>
    public required ReadOnlySpan<int> PhonemeIds { get; init; }
    /// <summary>
    /// Sample count for each entry of <see cref="PhonemeIds"/>. Empty unless the voice has a second
    /// output with the frame count of each id, as models patched with upstream's
    /// <c>piper.patch_voice_with_alignment</c> do.
    /// </summary>
    public required ReadOnlySpan<int> Alignments { get; init; }
}