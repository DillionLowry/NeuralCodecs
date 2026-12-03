using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A NeuralCodecs Qwen3-TTS export variant folder and its <see cref="Qwen3ExportConfig"/>.
/// </summary>
internal sealed class Qwen3Export
{
    private Qwen3Export(string directory, Qwen3ExportConfig config)
    {
        Directory = directory;
        Config = config;
    }

    /// <summary>Gets the export directory.</summary>
    public string Directory { get; }

    /// <summary>Gets the checked export config.</summary>
    public Qwen3ExportConfig Config { get; }

    /// <summary>Gets the largest KV capacity the rotary tables of the talker cover.</summary>
    public int MaxPositions => Config.Graphs[Qwen3ExportConfig.Talker].MaxPositions!.Value;

    /// <summary>Gets the largest batch of the talker and code predictor.</summary>
    public int MaxBatch => Config.MaxBatch;

    /// <summary>Returns whether <paramref name="directory"/> contains a NeuralCodecs export.</summary>
    public static bool Exists(string directory) => File.Exists(Path.Combine(directory, Qwen3ExportConfig.FileName));

    /// <summary>Loads the export in <paramref name="directory"/>.</summary>
    /// <exception cref="LoadException">The directory has no export config, or the config is invalid.</exception>
    public static Qwen3Export Load(string directory)
    {
        var path = Path.Combine(directory, Qwen3ExportConfig.FileName);
        if (!File.Exists(path))
        {
            throw new LoadException(
                $"{directory} is not a NeuralCodecs Qwen3-TTS export: {Qwen3ExportConfig.FileName} is missing. " +
                "Create one with python_tools/Qwen3/export_qwen3.py, or update an older export with " +
                "python_tools/Qwen3/migrate_config.py.", "Qwen3TTS", directory);
        }

        try
        {
            return new Qwen3Export(directory, Qwen3ExportConfig.FromFile(path));
        }
        catch (ConfigurationException ex)
        {
            throw new LoadException($"Invalid {path}: {ex.Message}", ex, "Qwen3TTS", directory);
        }
    }

    /// <summary>Returns whether a graph is listed and its file exists.</summary>
    public bool Has(string name) =>
        Config.Graphs.TryGetValue(name, out var graph) && File.Exists(Path.Combine(Directory, graph.Filename!));

    /// <summary>Opens a required graph.</summary>
    /// <exception cref="LoadException">The graph is not listed or its file is missing.</exception>
    public OrtSession Open(string name, OnnxRuntimeOptions runtimeOptions)
    {
        if (!Has(name))
            throw new LoadException($"Graph '{name}' was not found in {Directory}.", "Qwen3TTS", Directory);
        return new OrtSession(Path.Combine(Directory, Config.Graphs[name].Filename!), runtimeOptions);
    }
}
