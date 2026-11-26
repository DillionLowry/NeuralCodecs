using System.IO.Compression;
using System.Text;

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

public static partial class NpyReader
{
    public static NpyArray ReadNpy(Stream stream)
    {
        using var reader = new BinaryReader(stream, Encoding.ASCII, leaveOpen: true);

        byte[] magic = reader.ReadBytes(6);
        if (magic is not [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'])
            throw new InvalidDataException("Not a valid .npy file.");

        byte major = reader.ReadByte();
        reader.ReadByte();

        int headerLen = major == 1 ? reader.ReadUInt16() : (int)reader.ReadUInt32();
        string header = Encoding.ASCII.GetString(reader.ReadBytes(headerLen));

        var shapeMatch = NpyShapeRegex().Match(header);
        int[] shape = [.. shapeMatch.Groups[1].Value
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(int.Parse)];
        if (shape.Length == 0) shape = [1];

        var descrMatch = NpyDescrRegex().Match(header);
        string descr = descrMatch.Groups[1].Value;

        int count = shape.Aggregate(1, (a, b) => a * b);
        var data = new float[count];

        if (descr.Contains("f4"))
        {
            for (int i = 0; i < count; i++) data[i] = reader.ReadSingle();
        }
        else if (descr.Contains("f8"))
        {
            for (int i = 0; i < count; i++) data[i] = (float)reader.ReadDouble();
        }
        else
        {
            throw new NotSupportedException($"Unsupported npy dtype: {descr}");
        }

        return new NpyArray { Data = data, Shape = shape };
    }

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

    [System.Text.RegularExpressions.GeneratedRegex(@"'shape':\s*\(([^)]*)\)")]
    private static partial System.Text.RegularExpressions.Regex NpyShapeRegex();
    [System.Text.RegularExpressions.GeneratedRegex(@"'descr':\s*'([^']*)'")]
    private static partial System.Text.RegularExpressions.Regex NpyDescrRegex();
}