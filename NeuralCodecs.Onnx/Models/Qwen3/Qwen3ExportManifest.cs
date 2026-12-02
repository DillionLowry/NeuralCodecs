using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Lists the sub-models of a NeuralCodecs export (qwen3_tts_onnx.json from export_qwen3.py) or an
/// onnx-community export (manifest.json).
/// </summary>
/// <remarks>
/// Sub-models are named by role. A native export's <c>talker</c> is listed as
/// <see cref="StaticTalker.SubModel"/> and its <c>code_predictor</c>, which predicts a whole frame,
/// as <see cref="CodeFrame.SubModel"/>. The onnx-community <c>code_predictor</c> keeps its name.
/// </remarks>
internal sealed class Qwen3ExportManifest
{
    /// <summary>File name of a NeuralCodecs export's config.</summary>
    public const string NativeFileName = "qwen3_tts_onnx.json";
    private const string CommunityFileName = "manifest.json";
    private readonly Dictionary<string, string> _paths = new(StringComparer.Ordinal);

    private Qwen3ExportManifest(string directory) => Directory = directory;

    /// <summary>
    /// Gets the export directory.
    /// </summary>
    public string Directory { get; }

    /// <summary>
    /// Gets whether this is a NeuralCodecs export rather than an onnx-community export.
    /// </summary>
    public bool IsNative { get; private set; }

    /// <summary>
    /// Gets the device the export was built for, such as cpu or cuda, or null when the manifest
    /// does not say.
    /// </summary>
    public string? Device { get; private set; }

    /// <summary>
    /// Gets the largest KV capacity the rotary tables of the static talker cover, or 0 when the
    /// manifest does not say.
    /// </summary>
    public int StaticTalkerPositions { get; private set; }

    /// <summary>
    /// Returns whether <paramref name="directory"/> contains a NeuralCodecs or onnx-community export.
    /// </summary>
    public static bool Exists(string directory) =>
        File.Exists(Path.Combine(directory, NativeFileName)) || File.Exists(Path.Combine(directory, CommunityFileName));

    /// <summary>
    /// Loads the export in <paramref name="directory"/>. A NeuralCodecs config takes precedence
    /// over an onnx-community manifest.
    /// </summary>
    public static Qwen3ExportManifest Load(string directory)
    {
        var manifest = new Qwen3ExportManifest(directory);
        var native = Path.Combine(directory, NativeFileName);
        if (File.Exists(native))
        {
            using var config = JsonDocument.Parse(File.ReadAllText(native));
            var root = config.RootElement;
            manifest.IsNative = true;
            manifest.Device = root.GetProperty("device").GetString();
            foreach (var entry in root.GetProperty("graphs").EnumerateObject())
            {
                var role = entry.Name switch
                {
                    "talker" => StaticTalker.SubModel,
                    "code_predictor" => CodeFrame.SubModel,
                    _ => entry.Name
                };
                manifest._paths[role] = Path.Combine(directory, entry.Value.GetProperty("filename").GetString()!);
                if (entry.Name == "talker")
                    manifest.StaticTalkerPositions = entry.Value.GetProperty("max_positions").GetInt32();
            }
            return manifest;
        }

        using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, CommunityFileName)));
        if (json.RootElement.TryGetProperty("device", out var device))
            manifest.Device = device.GetString();
        if (json.RootElement.TryGetProperty("mixed_precision", out var mixed)
            && mixed.TryGetProperty("talker_static_positions", out var positions))
            manifest.StaticTalkerPositions = positions.GetInt32();
        foreach (var entry in json.RootElement.GetProperty("sub_models").EnumerateObject())
            manifest._paths[entry.Name] = Path.Combine(directory, entry.Value.GetProperty("filename").GetString()!);
        return manifest;
    }

    /// <summary>
    /// Returns whether a sub-model is listed and its file has been downloaded.
    /// </summary>
    public bool Has(string name) => _paths.TryGetValue(name, out var path) && File.Exists(path);

    /// <summary>
    /// Opens a required sub-model, falling back to CPU if the GPU session cannot be created.
    /// </summary>
    public OrtSession Open(string name, OnnxRuntimeOptions runtimeOptions) => OpenFile(PathOf(name), runtimeOptions);

    /// <summary>
    /// Returns the file of a required sub-model.
    /// </summary>
    /// <exception cref="LoadException">The sub-model is not listed or its file is missing.</exception>
    public string PathOf(string name)
    {
        if (!Has(name))
            throw new LoadException($"Sub-model '{name}' was not found in {Directory}.", "Qwen3TTS", Directory);
        return _paths[name];
    }

    /// <summary>
    /// Opens a model file, falling back to CPU if the GPU session cannot be created.
    /// </summary>
    public static OrtSession OpenFile(string path, OnnxRuntimeOptions runtimeOptions) =>
        new(path, runtimeOptions);
}

/// <summary>
/// Copies between managed floats and float or float16 tensors, so one code path serves every precision.
/// </summary>
internal static class CommunityTensors
{
    /// <summary>
    /// Allocates a tensor with the element type a session input expects.
    /// </summary>
    public static OrtValue AllocFor(OrtSession session, string inputName, long[] shape)
    {
        var type = session.InputMetadata[inputName].ElementDataType;
        return OrtValue.CreateAllocatedTensorValue(OrtTensor.CpuAllocator, type, shape);
    }

    /// <summary>
    /// Writes floats into a float or float16 tensor.
    /// </summary>
    public static void Write(OrtValue destination, ReadOnlySpan<float> source)
    {
        var type = destination.GetTensorTypeAndShape().ElementDataType;
        if (type == TensorElementType.Float)
        {
            source.CopyTo(destination.GetTensorMutableDataAsSpan<float>());
            return;
        }

        RequireHalf(type);
        var target = MemoryMarshal.Cast<byte, Half>(destination.GetTensorMutableRawData());
        for (var i = 0; i < source.Length; i++)
            target[i] = (Half)source[i];
    }

    /// <summary>
    /// Reads <paramref name="destination"/>.Length values starting at <paramref name="offset"/>.
    /// </summary>
    public static void Read(OrtValue source, int offset, Span<float> destination)
    {
        var type = source.GetTensorTypeAndShape().ElementDataType;
        if (type == TensorElementType.Float)
        {
            source.GetTensorDataAsSpan<float>().Slice(offset, destination.Length).CopyTo(destination);
            return;
        }

        RequireHalf(type);
        var values = MemoryMarshal.Cast<byte, Half>(source.GetTensorMutableRawData()).Slice(offset, destination.Length);
        for (var i = 0; i < values.Length; i++)
            destination[i] = (float)values[i];
    }

    /// <summary>
    /// Copies a float or float16 tensor into a new float tensor with the given shape.
    /// </summary>
    public static OrtValue ToFloat(OrtValue source, long[] shape)
    {
        var result = OrtTensor.AllocFloat(shape);
        Read(source, 0, result.GetTensorMutableDataAsSpan<float>());
        return result;
    }

    private static void RequireHalf(TensorElementType type)
    {
        if (type != TensorElementType.Float16)
            throw new NotSupportedException($"Expected a float or float16 tensor, got {type}.");
    }
}