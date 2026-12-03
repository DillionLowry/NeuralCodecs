using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Lists the graphs of a NeuralCodecs export, read from the qwen3_tts_onnx.json that
/// python_tools/Qwen3/export_qwen3.py writes.
/// </summary>
internal sealed class Qwen3ExportManifest
{
    /// <summary>File name of the export config.</summary>
    public const string FileName = "qwen3_tts_onnx.json";

    /// <summary>Graph names in the config.</summary>
    public const string Talker = "talker", CodePredictor = "code_predictor", TextEmbed = "text_embed",
        CodecEmbed = "codec_embed", ResidualEmbed = "residual_embed", SpeakerEncoder = "speaker_encoder";

    private readonly Dictionary<string, string> _paths = new(StringComparer.Ordinal);

    private Qwen3ExportManifest(string directory) => Directory = directory;

    /// <summary>Gets the export directory.</summary>
    public string Directory { get; }

    /// <summary>Gets the device the export was built for, cpu or cuda.</summary>
    public string? Device { get; private set; }

    /// <summary>Gets the largest KV capacity the rotary tables of the talker cover.</summary>
    public int MaxPositions { get; private set; }

    /// <summary>
    /// Gets the largest batch of the talker and code predictor. Format version 1 exports have no
    /// batch dimension, which this reports as 1.
    /// </summary>
    public int MaxBatch { get; private set; }

    /// <summary>Returns whether <paramref name="directory"/> contains a NeuralCodecs export.</summary>
    public static bool Exists(string directory) => File.Exists(Path.Combine(directory, FileName));

    /// <summary>Loads the export in <paramref name="directory"/>.</summary>
    /// <exception cref="LoadException">The directory has no export config.</exception>
    public static Qwen3ExportManifest Load(string directory)
    {
        var path = Path.Combine(directory, FileName);
        if (!File.Exists(path))
        {
            throw new LoadException(
                $"{directory} is not a NeuralCodecs Qwen3-TTS export: {FileName} is missing. " +
                "Create one with python_tools/Qwen3/export_qwen3.py.", "Qwen3TTS", directory);
        }

        var manifest = new Qwen3ExportManifest(directory);
        using var config = JsonDocument.Parse(File.ReadAllText(path));
        var root = config.RootElement;
        manifest.Device = root.GetProperty("device").GetString();
        manifest.MaxBatch = root.TryGetProperty("max_batch", out var maxBatch) ? maxBatch.GetInt32() : 1;
        foreach (var entry in root.GetProperty("graphs").EnumerateObject())
        {
            manifest._paths[entry.Name] = Path.Combine(directory, entry.Value.GetProperty("filename").GetString()!);
            if (entry.Name == Talker)
                manifest.MaxPositions = entry.Value.GetProperty("max_positions").GetInt32();
        }
        return manifest;
    }

    /// <summary>Returns whether a graph is listed and its file exists.</summary>
    public bool Has(string name) => _paths.TryGetValue(name, out var path) && File.Exists(path);

    /// <summary>Opens a required graph.</summary>
    /// <exception cref="LoadException">The graph is not listed or its file is missing.</exception>
    public OrtSession Open(string name, OnnxRuntimeOptions runtimeOptions)
    {
        if (!Has(name))
            throw new LoadException($"Graph '{name}' was not found in {Directory}.", "Qwen3TTS", Directory);
        return new OrtSession(_paths[name], runtimeOptions);
    }
}
