using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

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
