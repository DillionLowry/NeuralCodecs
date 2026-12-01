using NeuralCodecs.Core;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A chunk from <see cref="Qwen3TTS.GenerateStreaming"/>: the codec codes of a run of frames and,
/// when <see cref="Qwen3StreamingSettings.DecodeChunks"/> is true, their audio.
/// </summary>
public sealed class Qwen3StreamingChunk
{
    /// <summary>
    /// Decoded audio of this chunk. Null when <see cref="Qwen3StreamingSettings.DecodeChunks"/> is false.
    /// </summary>
    public float[]? Audio { get; init; }

    /// <summary>
    /// Codec codes of this chunk as a [codebooks, frames] grid. Null when the chunk has no frames.
    /// </summary>
    public AudioCodes? Codes { get; init; }

    /// <summary>Sample rate of <see cref="Audio"/>. 0 when the chunk has no audio.</summary>
    public int SampleRate { get; init; }

    /// <summary>0-based index of this chunk in the stream.</summary>
    public int ChunkIndex { get; init; }

    /// <summary>Codec frames generated so far, across all chunks.</summary>
    public int TotalFramesSoFar { get; init; }

    /// <summary>Whether this is the final chunk (end of speech or the frame limit).</summary>
    public bool IsLast { get; init; }

    /// <summary>
    /// True on the final chunk when generation stopped at <see cref="Qwen3GenerationOptions.MaxNewTokens"/>
    /// before the end of speech, so the audio is likely cut off.
    /// </summary>
    public bool ReachedLengthLimit { get; init; }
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
