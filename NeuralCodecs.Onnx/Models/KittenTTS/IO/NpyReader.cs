using System.IO.Compression;
using NeuralCodecs.Onnx.Utils;

namespace NeuralCodecs.Onnx.Models.KittenTTS.IO;

public sealed class NpyArray
{
    public required float[] Data { get; init; }
    public required int[] Shape { get; init; }

    public ReadOnlySpan<float> Row(int rowIndex)
    {
        int cols = Shape.Length > 1 ? Shape[1] : Data.Length;
        return Data.AsSpan(rowIndex * cols, cols);
    }
}

public static class NpyReader
{
    /// <summary>
    /// Reads an .npy array from the stream's current position to its end.
    /// </summary>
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

        return Create(parsed.Shape, parsed.Data);
    }

    // A scalar array is exposed as a one-element vector.
    private static NpyArray Create(int[] shape, float[] data) =>
        new() { Data = data, Shape = shape.Length == 0 ? [1] : shape };

    public static Dictionary<string, NpyArray> ReadNpz(string path)
    {
        var result = new Dictionary<string, NpyArray>();
        using var archive = ZipFile.OpenRead(path);
        foreach (var entry in archive.Entries)
        {
            string name = entry.Name.EndsWith(".npy") ? entry.Name[..^4] : entry.Name;
            using var entryStream = entry.Open();
            using var buffered = new MemoryStream();
            entryStream.CopyTo(buffered);
            buffered.Position = 0;
            result[name] = ReadNpy(buffered);
        }
        return result;
    }
}
