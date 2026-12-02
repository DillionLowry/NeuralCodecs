using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Reads the manifest.json that lists an onnx-community export's sub-models.
/// </summary>
internal sealed class CommunityManifest
{
    private const string FileName = "manifest.json";
    private readonly Dictionary<string, string> _paths = new(StringComparer.Ordinal);

    private CommunityManifest(string directory) => Directory = directory;

    /// <summary>
    /// Gets the export directory.
    /// </summary>
    public string Directory { get; }

    /// <summary>
    /// Gets the device the export was built for, such as cpu or cuda, or null when the manifest
    /// does not say.
    /// </summary>
    public string? Device { get; private set; }

    /// <summary>
    /// Gets the largest KV capacity the rotary tables of <c>talker_static</c> cover, or 0 when the
    /// manifest does not say.
    /// </summary>
    public int StaticTalkerPositions { get; private set; }

    /// <summary>
    /// Returns whether <paramref name="directory"/> contains an onnx-community manifest.
    /// </summary>
    public static bool Exists(string directory) => File.Exists(Path.Combine(directory, FileName));

    /// <summary>
    /// Loads the manifest from <paramref name="directory"/>.
    /// </summary>
    public static CommunityManifest Load(string directory)
    {
        using var json = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, FileName)));
        var manifest = new CommunityManifest(directory);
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