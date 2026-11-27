using System.IO.Compression;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// A float32 array read from an .npy file, in row-major order.
/// </summary>
internal sealed class NpyArray
{
    public NpyArray(int[] shape, float[] data)
    {
        Shape = shape;
        Data = data;
    }

    /// <summary>The array shape as stored in the file. A scalar has an empty shape.</summary>
    public int[] Shape { get; }

    public float[] Data { get; }

    /// <summary>
    /// Gets one row along the first axis. An array of rank 0 or 1 is a single row.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="rowIndex"/> is outside the first axis.</exception>
    public ReadOnlySpan<float> Row(int rowIndex)
    {
        int rows = Shape.Length > 1 ? Shape[0] : 1;
        ArgumentOutOfRangeException.ThrowIfNegative(rowIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(rowIndex, rows);

        int rowLength = Shape.Length > 1 ? Data.Length / rows : Data.Length;
        return Data.AsSpan(rowIndex * rowLength, rowLength);
    }
}

/// <summary>
/// Reads .npy streams and .npz archives of float arrays (see <see cref="NpyParser"/> for the supported dtypes).
/// </summary>
internal static class NpyReader
{
    /// <summary>
    /// Reads an .npy array from the stream's current position to its end.
    /// </summary>
    /// <exception cref="InvalidDataException">The bytes are not a well-formed .npy file.</exception>
    /// <exception cref="NotSupportedException">The dtype is not float32 or float64.</exception>
    public static NpyArray ReadNpy(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        (int[] Shape, float[] Data) parsed;
        if (stream is MemoryStream memory && memory.TryGetBuffer(out var buffer))
        {
            parsed = NpyParser.Parse(buffer.AsSpan((int)memory.Position));
        }
        else
        {
            using var copy = new MemoryStream();
            stream.CopyTo(copy);
            parsed = NpyParser.Parse(copy.GetBuffer().AsSpan(0, (int)copy.Length));
        }

        return new NpyArray(parsed.Shape, parsed.Data);
    }

    /// <summary>
    /// Reads every .npy entry of an .npz archive. Keys are the entry paths without the .npy extension,
    /// which is how <c>numpy.load</c> names them. Entries of other types are skipped.
    /// </summary>
    /// <exception cref="InvalidDataException">The archive or one of its .npy entries is malformed.</exception>
    /// <exception cref="NotSupportedException">An entry's dtype is not float32 or float64.</exception>
    public static Dictionary<string, NpyArray> ReadNpz(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);

        var result = new Dictionary<string, NpyArray>(StringComparer.Ordinal);
        using var archive = ZipFile.OpenRead(path);
        foreach (var entry in archive.Entries)
        {
            if (!entry.FullName.EndsWith(".npy", StringComparison.OrdinalIgnoreCase))
                continue;

            using var entryStream = entry.Open();
            using var buffered = new MemoryStream();
            entryStream.CopyTo(buffered);
            buffered.Position = 0;
            result[entry.FullName[..^4]] = ReadNpy(buffered);
        }
        return result;
    }
}
