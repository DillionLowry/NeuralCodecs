using System.Text.Json;
using NeuralCodecs.Core.Exceptions;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Finds and reads the Hugging Face <c>config.json</c> that describes an exported model.
/// </summary>
internal static class ModelConfigFile
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true
    };

    /// <summary>
    /// Returns the first <paramref name="fileName"/> found next to <paramref name="modelPath"/> or in
    /// its parent folder, which is where Hugging Face exports keep it (<c>onnx/model.onnx</c>
    /// with <c>config.json</c> one level up). Returns null when there is none.
    /// </summary>
    public static string? Find(string modelPath, string fileName = "config.json")
    {
        var directory = Path.GetDirectoryName(Path.GetFullPath(modelPath));
        for (var i = 0; i < 2 && directory is not null; i++)
        {
            var candidate = Path.Combine(directory, fileName);
            if (File.Exists(candidate))
                return candidate;
            directory = Path.GetDirectoryName(directory);
        }
        return null;
    }

    /// <summary>
    /// Reads <paramref name="path"/> as <typeparamref name="T"/>. Unknown keys are ignored.
    /// </summary>
    /// <exception cref="ConfigurationException">The file cannot be read or parsed.</exception>
    public static T Read<T>(string path) where T : class
    {
        try
        {
            using var stream = File.OpenRead(path);
            return JsonSerializer.Deserialize<T>(stream, JsonOptions)
                ?? throw new ConfigurationException($"{path} is empty.");
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            throw new ConfigurationException($"Could not read {path}: {ex.Message}", ex);
        }
    }
}
