using System.IO.Compression;
using System.Text;

namespace NeuralCodecs.Onnx.Models.Kokoro;

public sealed class VoiceBank
{
    private readonly Dictionary<string, NpyArray> _voices;

    private VoiceBank(Dictionary<string, NpyArray> voices) => _voices = voices;

    public IReadOnlyList<string> Names => _voices.Keys.OrderBy(k => k, StringComparer.Ordinal).ToList();

    public NpyArray GetStyleBank(string name) =>
        _voices.TryGetValue(name, out var arr)
            ? arr
            : throw new ArgumentException($"Voice {name} not found in available voices");

    /// <summary>
    /// Loads voices from an .npz-style archive or a directory of raw float32 .bin files.
    /// </summary>
    public static VoiceBank Load(string path)
    {
        var voices = new Dictionary<string, NpyArray>();
        if (Directory.Exists(path))
        {
            foreach (var file in Directory.EnumerateFiles(path, "*.bin"))
                voices[Path.GetFileNameWithoutExtension(file)] = NpyArray.FromRawStyles(File.ReadAllBytes(file));

            if (voices.Count == 0)
                throw new InvalidDataException($"No .bin voices found in {path}");

            return new VoiceBank(voices);
        }

        using var archive = ZipFile.OpenRead(path);

        foreach (var entry in archive.Entries)
        {
            if (!entry.FullName.EndsWith(".npy", StringComparison.OrdinalIgnoreCase)) continue;

            using var stream = entry.Open();
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            voices[entry.FullName[..^4]] = NpyArray.Parse(ms.ToArray());
        }

        return new VoiceBank(voices);
    }
}

public sealed class NpyArray
{
    private const int StyleDimension = 256;

    public int[] Shape { get; }
    public float[] Data { get; }

    private NpyArray(int[] shape, float[] data)
    {
        Shape = shape;
        Data = data;
    }

    public ReadOnlySpan<float> Style(int tokenCount) => StyleMemory(tokenCount).Span;

    /// <summary>
    /// Gets the style for a phoneme count, using the reference pipeline's pack[count - 1] index.
    /// </summary>
    public Memory<float> StyleMemory(int tokenCount)
    {
        var styleLen = Shape[^1];
        var rows = Data.Length / styleLen;
        if (tokenCount < 1 || tokenCount > rows)
            throw new ArgumentOutOfRangeException(nameof(tokenCount), $"Token count must be between 1 and {rows}.");

        return Data.AsMemory((tokenCount - 1) * styleLen, styleLen);
    }

    internal static NpyArray FromRawStyles(byte[] bytes)
    {
        var rowBytes = StyleDimension * sizeof(float);
        if (bytes.Length == 0 || bytes.Length % rowBytes != 0)
            throw new InvalidDataException($"Raw voice size {bytes.Length} is not a multiple of {rowBytes} bytes.");

        var data = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
        return new NpyArray([data.Length / StyleDimension, StyleDimension], data);
    }

    public static NpyArray Parse(byte[] bytes)
    {
        if (bytes.Length < 10 || bytes[0] != 0x93 ||
            bytes[1] != (byte)'N' || bytes[2] != (byte)'U' || bytes[3] != (byte)'M' ||
            bytes[4] != (byte)'P' || bytes[5] != (byte)'Y')
            throw new InvalidDataException("Not a valid NPY file");

        var majorVersion = bytes[6];
        var headerLenSize = majorVersion >= 2 ? 4 : 2;
        var headerLenOffset = 8;
        var headerLen = headerLenSize == 2
            ? BitConverter.ToUInt16(bytes, headerLenOffset)
            : (int)BitConverter.ToUInt32(bytes, headerLenOffset);

        var headerStart = headerLenOffset + headerLenSize;
        var header = Encoding.ASCII.GetString(bytes, headerStart, headerLen);
        var dataStart = headerStart + headerLen;

        var shape = ParseShape(header);
        var descr = ParseDescr(header);
        var elementCount = shape.Aggregate(1, (a, b) => a * b);
        var data = new float[elementCount];

        switch (descr)
        {
            case "<f4" or "|f4" or "=f4":
                Buffer.BlockCopy(bytes, dataStart, data, 0, elementCount * sizeof(float));
                break;
            case "<f8" or "=f8":
                for (var i = 0; i < elementCount; i++)
                    data[i] = (float)BitConverter.ToDouble(bytes, dataStart + i * sizeof(double));
                break;
            default:
                throw new NotSupportedException($"Unsupported npy dtype: {descr}");
        }

        return new NpyArray(shape, data);
    }

    private static string ParseDescr(string header)
    {
        var idx = header.IndexOf("'descr'", StringComparison.Ordinal);
        var colon = header.IndexOf(':', idx);
        var quoteStart = header.IndexOf('\'', colon);
        var quoteEnd = header.IndexOf('\'', quoteStart + 1);
        return header.Substring(quoteStart + 1, quoteEnd - quoteStart - 1);
    }

    private static int[] ParseShape(string header)
    {
        var idx = header.IndexOf("'shape'", StringComparison.Ordinal);
        var parenStart = header.IndexOf('(', idx);
        var parenEnd = header.IndexOf(')', parenStart);
        var content = header[(parenStart + 1)..parenEnd];
        return content.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(int.Parse)
            .ToArray();
    }
}
