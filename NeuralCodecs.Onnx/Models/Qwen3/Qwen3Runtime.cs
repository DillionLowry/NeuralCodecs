using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Resolves runtime options for the Qwen3 pipeline.
/// </summary>
internal static class Qwen3Runtime
{
    private static readonly OnnxRuntimeOptions Defaults = new()
    {
        OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
        EnableMemoryPattern = true,
        EnableCpuMemArena = true,
        LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR
    };

    /// <summary>
    /// Applies Qwen3 defaults. A CUDA request falls back to CPU when CUDA is unavailable.
    /// </summary>
    public static OnnxRuntimeOptions Resolve(OnnxRuntimeOptions? options)
    {
        var resolved = OnnxRuntimeOptions.Resolve(options, Defaults);
        return resolved.Device?.Type == DeviceType.CUDA && !OnnxSessionFactory.IsCudaAvailable
            ? ForCpu(resolved)
            : resolved;
    }

    public static bool UsesCuda(OnnxRuntimeOptions options) => options.Device?.Type == DeviceType.CUDA;

    public static OnnxRuntimeOptions ForCpu(OnnxRuntimeOptions options) =>
        options with { Device = DeviceConfiguration.CPU };
}