using NeuralCodecs.Onnx.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models.Kokoro;

/// <summary>
/// Per-call Kokoro settings.
/// </summary>
public sealed class KokoroOptions
{
    /// <summary>
    /// Voice name from the voice bank. Null uses <see cref="KokoroTts.DefaultVoice"/>.
    /// </summary>
    public string? Voice { get; set; }

    /// <summary>
    /// Speech rate, from 0.5 to 2.0. Default: 1.0.
    /// </summary>
    public float Speed { get; set; } = 1.0f;

    /// <summary>
    /// espeak-ng language used to phonemize the text. Default: en-us.
    /// </summary>
    public string Language { get; set; } = "en-us";

    /// <summary>
    /// Treats the input as phonemes and skips phonemization. Default: false.
    /// </summary>
    public bool IsPhonemes { get; set; }

    /// <summary>
    /// Trims leading and trailing silence from each phoneme batch. Default: true.
    /// </summary>
    public bool Trim { get; set; } = true;
}

internal sealed class KokoroConfig
{
    public const int MaxPhonemeLength = 510;
    public const int SampleRate = 24000;

    public string ModelPath { get; }
    public string VoicesPath { get; }
    public EspeakConfig? EspeakConfig { get; }

    public KokoroConfig(string modelPath, string voicesPath, EspeakConfig? espeakConfig = null)
    {
        ModelPath = modelPath;
        VoicesPath = voicesPath;
        EspeakConfig = espeakConfig;
    }

    public void Validate()
    {
        if (!File.Exists(VoicesPath) && !Directory.Exists(VoicesPath))
            throw new FileNotFoundException(
                $"Voices file not found at {VoicesPath}\n" +
                "Download it with:\n" +
                "wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin");

        if (!File.Exists(ModelPath))
            throw new FileNotFoundException(
                $"Model file not found at {ModelPath}\n" +
                "Download it from https://github.com/thewh1teagle/kokoro-onnx/releases");
    }
}

internal static class VocabLoader
{
    public static Dictionary<string, int> LoadFromFile(string path)
    {
        using var stream = File.OpenRead(path);
        using var doc = JsonDocument.Parse(stream);
        var root = doc.RootElement;
        var vocabElement = root.TryGetProperty("vocab", out var direct)
            ? direct
            : root.GetProperty("model").GetProperty("vocab");

        var vocab = new Dictionary<string, int>();
        foreach (var prop in vocabElement.EnumerateObject())
        {
            vocab[prop.Name] = prop.Value.ValueKind == JsonValueKind.Array
                ? prop.Value[0].GetInt32()
                : prop.Value.GetInt32();
        }

        return vocab;
    }
}