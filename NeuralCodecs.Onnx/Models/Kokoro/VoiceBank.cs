using NeuralCodecs.Onnx.Utils;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The style banks of a Kokoro voices file, keyed by voice name.
/// </summary>
internal sealed class VoiceBank
{
    private readonly Dictionary<string, StyleBank> _voices;

    private VoiceBank(Dictionary<string, StyleBank> voices)
    {
        _voices = voices;
        Names = [.. voices.Keys.Order(StringComparer.Ordinal)];
    }

    /// <summary>Voice names in ordinal order.</summary>
    public IReadOnlyList<string> Names { get; }

    /// <summary>Returns the style bank of the named voice.</summary>
    /// <exception cref="ArgumentException">No voice has this name.</exception>
    public StyleBank GetStyleBank(string name) =>
        _voices.TryGetValue(name, out var bank)
            ? bank
            : throw new ArgumentException($"Voice {name} not found in available voices");

    /// <summary>
    /// Loads voices from an .npz archive or a directory of raw float32 .bin files.
    /// </summary>
    /// <exception cref="InvalidDataException">The archive or a voice in it is malformed, or no voices were found.</exception>
    public static VoiceBank Load(string path)
    {
        var voices = new Dictionary<string, StyleBank>(StringComparer.Ordinal);
        if (Directory.Exists(path))
        {
            foreach (var file in Directory.EnumerateFiles(path, "*.bin"))
                voices[Path.GetFileNameWithoutExtension(file)] = StyleBank.FromRawStyles(File.ReadAllBytes(file));

            if (voices.Count == 0)
                throw new InvalidDataException($"No .bin voices found in {path}");

            return new VoiceBank(voices);
        }

        foreach (var (name, array) in NpyReader.ReadNpz(path))
            voices[name] = StyleBank.FromNpy(array);

        if (voices.Count == 0)
            throw new InvalidDataException($"No .npy voices found in {path}");

        return new VoiceBank(voices);
    }
}

/// <summary>
/// One voice's style vectors, one row per phoneme count.
/// </summary>
internal sealed class StyleBank
{
    private const int StyleDimension = 256;

    private StyleBank(int[] shape, float[] data)
    {
        Shape = shape;
        Data = data;
    }

    public int[] Shape { get; }
    public float[] Data { get; }

    /// <summary>
    /// Gets the style for a phoneme count, using the reference pipeline's pack[count - 1] index.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="tokenCount"/> is below 1 or above the bank's row count.</exception>
    public Memory<float> StyleMemory(int tokenCount)
    {
        var styleLen = Shape[^1];
        var rows = Data.Length / styleLen;
        if (tokenCount < 1 || tokenCount > rows)
            throw new ArgumentOutOfRangeException(nameof(tokenCount), $"Token count must be between 1 and {rows}.");

        return Data.AsMemory((tokenCount - 1) * styleLen, styleLen);
    }

    public static StyleBank FromRawStyles(byte[] bytes)
    {
        var rowBytes = StyleDimension * sizeof(float);
        if (bytes.Length == 0 || bytes.Length % rowBytes != 0)
            throw new InvalidDataException($"Raw voice size {bytes.Length} is not a multiple of {rowBytes} bytes.");

        var data = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
        return new StyleBank([data.Length / StyleDimension, StyleDimension], data);
    }

    public static StyleBank FromNpy(NpyArray array)
    {
        if (array.Shape.Length == 0)
            throw new InvalidDataException("A voice style bank cannot be a scalar array.");
        return new StyleBank(array.Shape, array.Data);
    }
}
