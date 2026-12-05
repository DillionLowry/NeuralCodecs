using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Decodes NeuTTS speech codes in chunks while they are generated, the way the upstream neutts
/// streaming loop does (neutts.py, <c>_infer_stream_ggml</c>).
/// </summary>
/// <remarks>
/// <para>
/// The NeuCodec decoder uses attention, so every sample depends on all the codes it is given,
/// and a chunk decoded alone does not join smoothly with the next. Each chunk is therefore decoded
/// with up to <see cref="LookbackFrames"/> earlier codes (starting with the reference codes) and
/// <see cref="LookforwardFrames"/> later codes. Consecutive chunks overlap by
/// 2 * <see cref="OverlapFrames"/> frames, which are crossfaded with the linear weights the
/// upstream overlap-add gives.
/// </para>
/// <para>
/// The joined stream has the same length as one decode of all generated codes. Decoding each
/// chunk alone, as before, lost one frame (480 samples) per chunk and left larger jumps at the
/// joins.
/// </para>
/// </remarks>
internal sealed class NeuTTSStreamDecoder
{
    /// <summary>New frames per chunk (0.5 s). Upstream default.</summary>
    public const int FramesPerChunk = 25;

    /// <summary>Earlier frames decoded with each chunk. Upstream default.</summary>
    public const int LookbackFrames = 50;

    /// <summary>Later frames decoded with each chunk. Upstream default.</summary>
    public const int LookforwardFrames = 5;

    /// <summary>Frames on each side of a join that are crossfaded. Upstream default.</summary>
    public const int OverlapFrames = 1;

    private const int Hop = NeuCodec.HopLength;
    private const int CrossfadeSamples = 2 * OverlapFrames * Hop;

    private readonly NeuCodec _decoder;
    private readonly List<long> _codes;
    private int _emitted;
    private float[]? _tail;

    /// <summary>Creates a decoder for one generation stream.</summary>
    /// <param name="decoder">The NeuCodec decoder.</param>
    /// <param name="context">
    /// Codes that precede the generated ones (the reference codes). They give the first chunk its
    /// lookback and are not decoded into the output.
    /// </param>
    public NeuTTSStreamDecoder(NeuCodec decoder, ReadOnlySpan<long> context)
    {
        ArgumentNullException.ThrowIfNull(decoder);
        _decoder = decoder;
        _codes = new List<long>(context.Length + 512);
        _codes.AddRange(context);
        _emitted = context.Length;
    }

    /// <summary>Adds one generated speech code.</summary>
    public void Add(long code) => _codes.Add(code);

    /// <summary>
    /// Decodes the next <see cref="FramesPerChunk"/> generated frames once enough later frames
    /// have been generated.
    /// </summary>
    /// <returns>The chunk's audio, or null when not enough codes have been generated yet.</returns>
    public float[]? TryDecodeChunk()
    {
        int windowEnd = _emitted + FramesPerChunk + LookforwardFrames + OverlapFrames;
        if (_codes.Count < windowEnd)
            return null;

        int windowStart = Math.Max(0, _emitted - LookbackFrames);
        var audio = Decode(windowStart, windowEnd);

        // The chunk plus the overlap with the next chunk. The window keeps at least two later
        // frames beyond it, so the slice is inside the decoder output.
        int offset = (_emitted - windowStart) * Hop;
        var piece = audio.AsSpan(offset, (FramesPerChunk + 2 * OverlapFrames) * Hop).ToArray();
        Crossfade(piece);

        _tail = piece[(FramesPerChunk * Hop)..];
        _emitted += FramesPerChunk;
        return piece[..(FramesPerChunk * Hop)];
    }

    /// <summary>
    /// Decodes every generated frame not yet returned. Call once generation has finished.
    /// </summary>
    public float[] Flush()
    {
        // A chunk is decoded only when LookforwardFrames + OverlapFrames frames follow it, so
        // after any chunk at least that many remain here, more than the crossfade needs.
        if (_codes.Count == _emitted)
            return [];

        int windowStart = Math.Max(0, _emitted - LookbackFrames);
        var audio = Decode(windowStart, _codes.Count);

        int offset = Math.Min((_emitted - windowStart) * Hop, audio.Length);
        var piece = audio[offset..];
        Crossfade(piece);

        _tail = null;
        _emitted = _codes.Count;
        return piece;
    }

    private float[] Decode(int start, int end) =>
        _decoder.DecodeToMonoAudio(CollectionsMarshal.AsSpan(_codes)[start..end]);

    /// <summary>
    /// Blends the start of <paramref name="piece"/> with the end of the previous chunk. The
    /// upstream overlap-add uses a triangle window over each chunk and normalizes by the summed
    /// weights, which over the overlap reduces to this linear fade.
    /// </summary>
    private void Crossfade(Span<float> piece)
    {
        if (_tail is null)
            return;

        int count = Math.Min(CrossfadeSamples, piece.Length);
        for (int i = 0; i < count; i++)
        {
            float fadeIn = (i + 1f) / (CrossfadeSamples + 1f);
            piece[i] = _tail[i] * (1f - fadeIn) + piece[i] * fadeIn;
        }
    }
}
