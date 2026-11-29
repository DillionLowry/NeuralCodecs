using NeuralCodecs.Core.Exceptions;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Chatterbox model variant.
/// </summary>
public enum ChatterboxVersion
{
    /// <summary>The original Chatterbox model, Llama-based.</summary>
    Standard,

    /// <summary>Chatterbox Turbo, GPT-2-based with a meanflow decoder.</summary>
    Turbo
}

/// <summary>
/// Settings of a Chatterbox export. <see cref="LoadFromDirectory"/> reads them from the model's
/// config.json. Based on the onnx-community/chatterbox-ONNX exports.
/// </summary>
public sealed record ChatterboxConfig
{
    /// <summary>Standard Chatterbox (Llama-based, 30 layers).</summary>
    public static ChatterboxConfig Standard { get; } = new()
    {
        Version = ChatterboxVersion.Standard,
        VocabSize = 8194,
        HiddenSize = 1024,
        MaxPositionEmbeddings = 131072,
        TextPositionEmbeddings = 2050,
        SpeechPositionEmbeddings = 4100,
        UseMeanflow = false
    };

    /// <summary>Chatterbox Turbo (GPT-2-based, 24 layers, meanflow decoder).</summary>
    public static ChatterboxConfig Turbo { get; } = new()
    {
        Version = ChatterboxVersion.Turbo,
        VocabSize = 6563,
        HiddenSize = 1024,
        MaxPositionEmbeddings = 8196,
        TextPositionEmbeddings = 0,
        SpeechPositionEmbeddings = 0,
        UseMeanflow = true
    };

    /// <summary>Model variant.</summary>
    public ChatterboxVersion Version { get; init; }

    /// <summary>Sample rate of the generated audio. Default: 24000.</summary>
    public int SampleRate { get; init; } = 24000;

    /// <summary>Language model vocabulary size. Standard: 8194, Turbo: 6563.</summary>
    public int VocabSize { get; init; }

    /// <summary>
    /// Hidden size of the language model, used when the embed_tokens export does not state it.
    /// </summary>
    public int HiddenSize { get; init; }

    /// <summary>
    /// Maximum sequence length of the language model, voice conditioning and prompt included.
    /// </summary>
    public int MaxPositionEmbeddings { get; init; }

    /// <summary>
    /// Rows of the learned text position table in Standard's embed_tokens export (2050, upstream
    /// max_text_tokens + 2). The prompt's text positions must stay below it. 0 when the export
    /// has no such table (Turbo).
    /// </summary>
    public int TextPositionEmbeddings { get; init; }

    /// <summary>
    /// Rows of the learned speech position table in Standard's embed_tokens export (4100, upstream
    /// max_speech_tokens + 4). Generated token i is embedded at position i, so
    /// <see cref="ChatterboxGenerationOptions.MaxNewTokens"/> cannot exceed it. 0 when the export
    /// has no such table (Turbo).
    /// </summary>
    public int SpeechPositionEmbeddings { get; init; }

    /// <summary>Token that starts the speech tokens.</summary>
    public long StartSpeechToken { get; init; } = 6561;

    /// <summary>Token that ends the speech tokens.</summary>
    public long StopSpeechToken { get; init; } = 6562;

    /// <summary>Silence token, appended three times before Turbo decodes.</summary>
    public long SilenceToken { get; init; } = 4299;

    /// <summary>Whether the decoder is a meanflow model that takes a step count (Turbo).</summary>
    public bool UseMeanflow { get; init; }

    /// <summary>Whether this is the Turbo variant.</summary>
    public bool IsTurbo => Version == ChatterboxVersion.Turbo;

    /// <summary>
    /// Most new tokens the language model positions allow: the speech position table when the
    /// export has one, otherwise the whole context.
    /// </summary>
    internal int MaxNewTokensLimit => SpeechPositionEmbeddings > 0
        ? Math.Min(SpeechPositionEmbeddings, MaxPositionEmbeddings)
        : MaxPositionEmbeddings;

    /// <summary>
    /// Loads the settings from a model directory and detects Standard or Turbo from the text
    /// model type or vocabulary size. A directory without config.json uses <see cref="Standard"/>.
    /// </summary>
    /// <exception cref="ConfigurationException">config.json exists but could not be parsed.</exception>
    public static ChatterboxConfig LoadFromDirectory(string modelDirectory)
    {
        var configPath = Path.Combine(modelDirectory, "config.json");
        if (!File.Exists(configPath))
            return Standard;

        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(configPath));
            if (!doc.RootElement.TryGetProperty("text_config", out var text))
                return Standard;

            var modelType = text.TryGetProperty("model_type", out var mt) ? mt.GetString() : null;
            var vocabSize = text.TryGetProperty("vocab_size", out var vs) ? vs.GetInt32() : Standard.VocabSize;

            if (modelType == "gpt2" || vocabSize == Turbo.VocabSize)
            {
                return Turbo with
                {
                    VocabSize = vocabSize,
                    HiddenSize = Int(text, "n_embd") ?? Turbo.HiddenSize,
                    MaxPositionEmbeddings = Int(text, "n_positions") ?? Turbo.MaxPositionEmbeddings
                };
            }

            return Standard with
            {
                VocabSize = vocabSize,
                HiddenSize = Int(text, "hidden_size") ?? Standard.HiddenSize,
                MaxPositionEmbeddings = Int(text, "max_position_embeddings") ?? Standard.MaxPositionEmbeddings
            };
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or FormatException or IOException)
        {
            // Throw instead of substituting settings that would be wrong for the model.
            throw new ConfigurationException($"Could not parse Chatterbox config.json at {configPath}: {ex.Message}", ex);
        }
    }

    private static int? Int(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number ? value.GetInt32() : null;
}
