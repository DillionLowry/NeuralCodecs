using System.IO.Compression;
using NeuralCodecs.Onnx.Utils;

namespace NeuralCodecs.Onnx.Models.Kokoro;

public sealed class VoiceBank
{
    private readonly Dictionary<string, NpyArray> _voices;

    private VoiceBank(Dictionary<string, NpyArray> voices) => _voices = voices;

    public IReadOnlyList<string> Names => [.. _voices.Keys.OrderBy(k => k, StringComparer.Ordinal)];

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
        ArgumentNullException.ThrowIfNull(bytes);
        var (shape, data) = NpyParser.Parse(bytes);
        if (shape.Length == 0)
            throw new InvalidDataException("A voice style bank cannot be a scalar array.");
        return new NpyArray(shape, data);
    }
}
