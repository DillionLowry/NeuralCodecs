using System.Text.Json.Serialization;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Describes a NeuralCodecs Qwen3-TTS export variant: its graphs, the talker's KV capacity and the
/// largest batch. <see cref="Qwen3TTS"/> reads it from the variant's <c>qwen3_tts_config.json</c>,
/// written by python_tools/Qwen3/export_qwen3.py.
/// </summary>
public sealed record Qwen3ExportConfig
{
    /// <summary>File name of the config in an export variant folder.</summary>
    public const string FileName = "qwen3_tts_config.json";

    /// <summary>Value of <see cref="Format"/> in every NeuralCodecs Qwen3-TTS export.</summary>
    public const string FormatName = "neuralcodecs-qwen3-tts-onnx";

    /// <summary>Graph names in <see cref="Graphs"/>.</summary>
    public const string Talker = "talker", CodePredictor = "code_predictor", TextEmbed = "text_embed",
        CodecEmbed = "codec_embed", ResidualEmbed = "residual_embed", SpeakerEncoder = "speaker_encoder";

    private static readonly string[] RequiredGraphs = [Talker, CodePredictor, TextEmbed, CodecEmbed, ResidualEmbed];

    /// <summary>Export format name. Must be <see cref="FormatName"/>.</summary>
    [JsonPropertyName("format")]
    public string? Format { get; init; }

    /// <summary>
    /// Graph layout version. Version 2 graphs have a batch dimension of up to <see cref="MaxBatch"/>.
    /// Version 1 graphs have a batch of 1.
    /// </summary>
    [JsonPropertyName("format_version")]
    public int FormatVersion { get; init; }

    /// <summary>Largest batch of the talker and code predictor. Version 1 exports omit it, which means 1.</summary>
    [JsonPropertyName("max_batch")]
    public int MaxBatch { get; init; } = 1;

    /// <summary>The checkpoint the export was made from.</summary>
    [JsonPropertyName("source")]
    public Qwen3ExportSource? Source { get; init; }

    /// <summary>The graphs of the export by name, such as <see cref="Talker"/>.</summary>
    [JsonPropertyName("graphs")]
    public Dictionary<string, Qwen3ExportGraph> Graphs { get; init; } = [];

    /// <summary>Reads and checks a <c>qwen3_tts_config.json</c>.</summary>
    /// <exception cref="ConfigurationException">The file cannot be read or parsed, or its values are invalid.</exception>
    public static Qwen3ExportConfig FromFile(string path)
    {
        var config = ModelConfigFile.Read<Qwen3ExportConfig>(path);
        config.Validate();
        return config;
    }

    /// <summary>Checks that the config describes a usable export.</summary>
    /// <exception cref="ConfigurationException">A value is missing or out of range.</exception>
    public void Validate()
    {
        if (Format != FormatName)
            throw new ConfigurationException(
                $"The Qwen3 export format is '{Format}', but must be '{FormatName}'.", nameof(Format), Format);
        if (FormatVersion is not (1 or 2))
            throw new ConfigurationException(
                $"Qwen3 export format version {FormatVersion} is not supported. Versions 1 and 2 are.",
                nameof(FormatVersion), FormatVersion.ToString());
        if (MaxBatch < 1 || (FormatVersion == 1 && MaxBatch != 1))
            throw new ConfigurationException(
                $"The Qwen3 export MaxBatch is {MaxBatch}, but must be 1 for format version 1 and positive for version 2.",
                nameof(MaxBatch), MaxBatch.ToString());
        if (Graphs is null)
            throw new ConfigurationException("The Qwen3 export config lists no graphs.", nameof(Graphs));

        foreach (var name in RequiredGraphs)
        {
            if (!Graphs.ContainsKey(name))
                throw new ConfigurationException($"The Qwen3 export config does not list the {name} graph.", nameof(Graphs), name);
        }
        foreach (var (name, graph) in Graphs)
        {
            // Graphs are files of the export folder itself, never paths that leave it.
            if (string.IsNullOrWhiteSpace(graph?.Filename) || Path.GetFileName(graph.Filename) != graph.Filename)
                throw new ConfigurationException(
                    $"The {name} graph of the Qwen3 export must name a file in the export folder, but names '{graph?.Filename}'.",
                    nameof(Qwen3ExportGraph.Filename), graph?.Filename);
        }
        if (Graphs[Talker].MaxPositions is not > 0)
            throw new ConfigurationException(
                "The talker graph of the Qwen3 export must have a positive max_positions.",
                nameof(Qwen3ExportGraph.MaxPositions), Graphs[Talker].MaxPositions?.ToString());
    }
}

/// <summary>The checkpoint a Qwen3-TTS export was made from.</summary>
public sealed record Qwen3ExportSource
{
    /// <summary>Folder name of the PyTorch checkpoint.</summary>
    [JsonPropertyName("checkpoint")]
    public string? Checkpoint { get; init; }

    /// <summary>Model type: base, custom_voice or voice_design.</summary>
    [JsonPropertyName("tts_model_type")]
    public string? TtsModelType { get; init; }

    /// <summary>Model size: 0b6 or 1b7.</summary>
    [JsonPropertyName("tts_model_size")]
    public string? TtsModelSize { get; init; }
}

/// <summary>One graph of a Qwen3-TTS export.</summary>
public sealed record Qwen3ExportGraph
{
    /// <summary>File name of the graph in the export folder.</summary>
    [JsonPropertyName("filename")]
    public string? Filename { get; init; }

    /// <summary>
    /// Largest KV cache capacity the talker's rotary tables cover. Set for the talker graph only.
    /// </summary>
    [JsonPropertyName("max_positions")]
    public int? MaxPositions { get; init; }
}
