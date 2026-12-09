using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Decodes SNAC 24 kHz frames in chunks while a model generates them.
/// </summary>
/// <remarks>
/// Each chunk is decoded together with <see cref="ContextFrames"/> frames on each side, the
/// decoder's receptive field, so the chunks join into the same audio as one decode of every frame,
/// apart from the decoder's random noise. Decoding each chunk alone left jumps of several times the
/// signal RMS at every join. The cost is <see cref="ContextFrames"/> frames of extra latency and up
/// to 2 * <see cref="ContextFrames"/> extra frames decoded per chunk.
/// </remarks>
internal sealed class SnacStreamDecoder
{
    /// <summary>
    /// Frames of context on each side of a chunk. Measured on the SNAC 24 kHz decoder with its
    /// noise removed: 4 frames on each side reproduce a full decode to 3e-7, 2 frames leave errors
    /// of 2.6e-3, and none leaves 0.66 (4.5 times the RMS of the test clip).
    /// </summary>
    public const int ContextFrames = 4;

    private readonly SNAC _decoder;
    private readonly List<long> _level0 = [];
    private readonly List<long> _level1 = [];
    private readonly List<long> _level2 = [];
    private int _emittedFrames;

    public SnacStreamDecoder(SNAC decoder)
    {
        ArgumentNullException.ThrowIfNull(decoder);
        _decoder = decoder;
    }

    /// <summary>
    /// Frames added so far.
    /// </summary>
    public int Frames => _level0.Count;

    /// <summary>
    /// Adds one frame of seven codes in <see cref="SnacFrames"/> order.
    /// </summary>
    /// <exception cref="ArgumentException">The frame does not have seven valid codes.</exception>
    public void AddFrame(ReadOnlySpan<long> frameCodes)
    {
        if (frameCodes.Length != SnacFrames.CodesPerFrame)
            throw new ArgumentException($"A SNAC frame has {SnacFrames.CodesPerFrame} codes, got {frameCodes.Length}.", nameof(frameCodes));
        if (!SnacFrames.IsValid(frameCodes))
            throw new ArgumentException($"SNAC codes must be between 0 and {SnacFrames.CodebookSize - 1}.", nameof(frameCodes));

        _level0.Add(frameCodes[0]);
        _level1.Add(frameCodes[1]);
        _level1.Add(frameCodes[4]);
        _level2.Add(frameCodes[2]);
        _level2.Add(frameCodes[3]);
        _level2.Add(frameCodes[5]);
        _level2.Add(frameCodes[6]);
    }

    /// <summary>
    /// Decodes the next <paramref name="chunkFrames"/> frames once the <see cref="ContextFrames"/>
    /// frames after them have been added.
    /// </summary>
    /// <returns>The chunk's audio, or null when not enough frames have been added yet.</returns>
    public float[]? TryDecodeChunk(int chunkFrames)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunkFrames);
        int end = _emittedFrames + chunkFrames;
        if (Frames < end + ContextFrames)
            return null;
        return Decode(end, end + ContextFrames);
    }

    /// <summary>
    /// Decodes every frame not yet returned. Call once generation has finished.
    /// </summary>
    public float[] Flush() => Frames == _emittedFrames ? [] : Decode(Frames, Frames);

    private float[] Decode(int end, int windowEnd)
    {
        int start = _emittedFrames;
        int windowStart = Math.Max(0, start - ContextFrames);
        int frames = windowEnd - windowStart;

        var level0 = CollectionsMarshal.AsSpan(_level0).Slice(windowStart, frames).ToArray();
        var level1 = CollectionsMarshal.AsSpan(_level1).Slice(2 * windowStart, 2 * frames).ToArray();
        var level2 = CollectionsMarshal.AsSpan(_level2).Slice(4 * windowStart, 4 * frames).ToArray();

        var codes = SnacFrames.CreateOrtValues(level0, level1, level2, frames);
        float[] audio;
        try
        {
            audio = _decoder.DecodeOrt(codes);
        }
        finally
        {
            foreach (var value in codes)
                value.Dispose();
        }

        if (audio.Length % frames != 0)
            throw new InvalidOperationException($"The SNAC decoder returned {audio.Length} samples for {frames} frames, which is not a whole number per frame.");

        int samplesPerFrame = audio.Length / frames;
        _emittedFrames = end;
        return audio.AsSpan((start - windowStart) * samplesPerFrame, (end - start) * samplesPerFrame).ToArray();
    }
}