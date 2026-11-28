namespace NeuralCodecs.Core;

/// <summary>
/// Discrete codec codes laid out as one grid of [codebooks, frames].
/// </summary>
/// <remarks>
/// <see cref="Data"/> is row-major: codebook <c>q</c> occupies <c>Data[q * Frames .. (q + 1) * Frames]</c>.
/// A codec with a single codebook, such as NeuCodec, has <see cref="Codebooks"/> = 1.
/// </remarks>
public sealed class AudioCodes
{
    /// <summary>
    /// Wraps <paramref name="data"/> without copying it.
    /// </summary>
    /// <param name="data">Codes in row-major [codebooks, frames] order.</param>
    /// <param name="codebooks">Number of codebooks, at least 1.</param>
    /// <param name="frames">Number of frames, at least 0.</param>
    /// <exception cref="ArgumentNullException"><paramref name="data"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="codebooks"/> is below 1 or <paramref name="frames"/> is negative.</exception>
    /// <exception cref="ArgumentException"><paramref name="data"/> does not hold <paramref name="codebooks"/> times <paramref name="frames"/> values.</exception>
    public AudioCodes(long[] data, int codebooks, int frames)
    {
        ArgumentNullException.ThrowIfNull(data);
        ArgumentOutOfRangeException.ThrowIfLessThan(codebooks, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(frames);
        if (data.Length != (long)codebooks * frames)
            throw new ArgumentException(
                $"Expected {codebooks} x {frames} = {(long)codebooks * frames} codes, got {data.Length}.", nameof(data));

        Data = data;
        Codebooks = codebooks;
        Frames = frames;
    }

    /// <summary>
    /// Copies a [codebooks, frames] array.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="codes"/> has no codebooks.</exception>
    public static AudioCodes FromArray(long[,] codes)
    {
        ArgumentNullException.ThrowIfNull(codes);
        var data = new long[codes.Length];
        Buffer.BlockCopy(codes, 0, data, 0, data.Length * sizeof(long));
        return new AudioCodes(data, codes.GetLength(0), codes.GetLength(1));
    }

    /// <summary>
    /// Gets the codes in row-major [codebooks, frames] order. The array is shared, not copied.
    /// </summary>
    public long[] Data { get; }

    /// <summary>
    /// Gets the number of codebooks.
    /// </summary>
    public int Codebooks { get; }

    /// <summary>
    /// Gets the number of frames.
    /// </summary>
    public int Frames { get; }

    /// <summary>
    /// Gets the code of <paramref name="codebook"/> at <paramref name="frame"/>.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">An index is out of range.</exception>
    public long this[int codebook, int frame]
    {
        get
        {
            ArgumentOutOfRangeException.ThrowIfNegative(codebook);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(codebook, Codebooks);
            ArgumentOutOfRangeException.ThrowIfNegative(frame);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(frame, Frames);
            return Data[codebook * Frames + frame];
        }
    }

    /// <summary>
    /// Gets the codes of one codebook across all frames.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="codebook"/> is out of range.</exception>
    public ReadOnlySpan<long> GetCodebook(int codebook)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(codebook);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(codebook, Codebooks);
        return Data.AsSpan(codebook * Frames, Frames);
    }

    /// <summary>
    /// Copies the codes into a new [codebooks, frames] array.
    /// </summary>
    public long[,] ToArray()
    {
        var codes = new long[Codebooks, Frames];
        Buffer.BlockCopy(Data, 0, codes, 0, Data.Length * sizeof(long));
        return codes;
    }
}
