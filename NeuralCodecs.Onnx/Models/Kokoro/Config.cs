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
    /// <summary>
    /// Loads the vocabulary from a config.json (<c>vocab</c>) or tokenizer.json (<c>model.vocab</c>).
    /// </summary>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is not JSON, has no vocabulary, or an entry is not a token id.</exception>
    public static Dictionary<string, int> LoadFromFile(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Kokoro vocabulary file not found: {path}", path);
        return TryLoad(path, out var vocab)
            ? vocab
            : throw new InvalidDataException($"{path} has no Kokoro vocabulary: expected a \"vocab\" object or \"model.vocab\".");
    }

    /// <summary>
    /// Loads the vocabulary, or returns false when the file has no <c>vocab</c> object.
    /// </summary>
    /// <exception cref="InvalidDataException">The file is not JSON, or an entry is not a token id.</exception>
    public static bool TryLoad(string path, out Dictionary<string, int> vocab)
    {
        vocab = [];
        JsonDocument document;
        try
        {
            using var stream = File.OpenRead(path);
            document = JsonDocument.Parse(stream);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"{path} is not valid JSON: {ex.Message}", ex);
        }

        using (document)
        {
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                return false;

            JsonElement vocabElement;
            if (root.TryGetProperty("vocab", out var direct) && direct.ValueKind == JsonValueKind.Object)
                vocabElement = direct;
            else if (root.TryGetProperty("model", out var model) && model.ValueKind == JsonValueKind.Object &&
                     model.TryGetProperty("vocab", out var nested) && nested.ValueKind == JsonValueKind.Object)
                vocabElement = nested;
            else
                return false;

            foreach (var prop in vocabElement.EnumerateObject())
            {
                // Entries are an id or an array whose first element is the id.
                var value = prop.Value.ValueKind == JsonValueKind.Array && prop.Value.GetArrayLength() > 0
                    ? prop.Value[0]
                    : prop.Value;
                if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out var id))
                    throw new InvalidDataException($"{path}: vocabulary entry '{prop.Name}' is not a token id.");
                vocab[prop.Name] = id;
            }
            return true;
        }
    }
}
