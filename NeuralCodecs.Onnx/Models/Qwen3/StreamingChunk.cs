namespace NeuralCodecs.Onnx.Models.Qwen3;

/// <summary>
/// Represents a chunk of generated audio during streaming synthesis. Each chunk contains a batch of
/// codec codes and optionally decoded audio.
/// </summary>
public class StreamingChunk
{
    /// <summary>
    /// Decoded audio samples for this chunk (null if <see cref="StreamingOptions.DecodeChunks"/> is false).
    /// </summary>
    public float[]? Audio { get; set; }

    /// <summary>
    /// Codec codes for this chunk: [frames, groups]. Null when the chunk has no frames.
    /// </summary>
    public long[,]? Codes { get; set; }

    /// <summary>
    /// Audio sample rate (matches the tokenizer output rate).
    /// </summary>
    public int SampleRate { get; set; }

    /// <summary>
    /// 0-based index of this chunk in the stream.
    /// </summary>
    public int ChunkIndex { get; set; }

    /// <summary>
    /// Total codec frames generated so far (across all chunks).
    /// </summary>
    public int TotalFramesSoFar { get; set; }

    /// <summary>
    /// True when this is the final chunk (EOS reached or max tokens hit).
    /// </summary>
    public bool IsLast { get; set; }
}

/// <summary>
/// A single chunk of codec codes emitted by the Talker during streaming generation. Carries the
/// flat code buffer and shape info for one batch element.
/// </summary>
internal readonly struct CodeChunk
{
    /// <summary>
    /// Flat codec codes for this chunk: length = <see cref="Frames"/> * <see cref="Groups"/>.
    /// </summary>
    public readonly long[] Codes;

    /// <summary>
    /// Number of time frames in this chunk.
    /// </summary>
    public readonly int Frames;

    /// <summary>
    /// Number of codec groups per frame.
    /// </summary>
    public readonly int Groups;

    /// <summary>
    /// Total frames generated since the start of generation (cumulative).
    /// </summary>
    public readonly int TotalFramesSoFar;

    /// <summary>
    /// True when generation is complete (EOS or max tokens reached).
    /// </summary>
    public readonly bool IsLast;

    public CodeChunk(long[] codes, int frames, int groups, int totalFramesSoFar, bool isLast)
    {
        Codes = codes;
        Frames = frames;
        Groups = groups;
        TotalFramesSoFar = totalFramesSoFar;
        IsLast = isLast;
    }
}