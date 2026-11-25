using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Utils;

namespace NeuralCodecs.Onnx.Models.Qwen3;

/// <summary>Resolves runtime options for the Qwen3 pipeline.</summary>
internal static class Qwen3Runtime
{
    private static readonly OnnxRuntimeOptions Defaults = new()
    {
        Device = DeviceConfiguration.CUDA(),
        OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
        EnableMemoryPattern = true,
        EnableCpuMemArena = true,
        LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING
    };

    /// <summary>Applies Qwen3 defaults and selects CPU when CUDA is unavailable.</summary>
    public static OnnxRuntimeOptions Resolve(OnnxRuntimeOptions? options)
    {
        var resolved = OnnxRuntimeOptions.Resolve(options, Defaults);
        return resolved.Device?.Type == DeviceType.CUDA && !OnnxSessionFactory.IsCudaAvailable
            ? ForCpu(resolved)
            : resolved;
    }

    /// <summary>Applies defaults for onnx-community exports, which log only errors.</summary>
    public static OnnxRuntimeOptions ResolveCommunity(OnnxRuntimeOptions? options) =>
        Resolve((options ?? new OnnxRuntimeOptions()).WithDefaults(new OnnxRuntimeOptions
        {
            LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR
        }));

    public static bool UsesCuda(OnnxRuntimeOptions options) => options.Device?.Type == DeviceType.CUDA;

    /// <summary>
    /// Creates device memory info for the CUDA device the options select. I/O-bound outputs must
    /// live on the session's device, so this must not assume device 0.
    /// </summary>
    public static OrtMemoryInfo CreateCudaMemoryInfo(OnnxRuntimeOptions options) =>
        new("Cuda", OrtAllocatorType.DeviceAllocator, UsesCuda(options) ? options.Device!.Index : 0, OrtMemType.Default);

    public static OnnxRuntimeOptions ForCpu(OnnxRuntimeOptions options) =>
        options with { Device = DeviceConfiguration.CPU };
}
