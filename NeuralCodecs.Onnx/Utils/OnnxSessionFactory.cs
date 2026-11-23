using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Config;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Creates inference sessions from <see cref="OnnxRuntimeOptions"/>, falling back to CPU when CUDA cannot be used.
/// </summary>
public static class OnnxSessionFactory
{
    private const string CudaProvider = "CUDAExecutionProvider";

    /// <summary>Gets whether the loaded ONNX Runtime includes the CUDA provider.</summary>
    public static bool IsCudaAvailable => OrtEnv.Instance().GetAvailableProviders().Contains(CudaProvider);

    /// <summary>Creates a session using fully resolved options.</summary>
    /// <param name="modelPath">Path to the ONNX model.</param>
    /// <param name="options">Resolved runtime options.</param>
    /// <param name="configureProviders">Replaces device-based provider selection when set.</param>
    public static InferenceSession Create(
        string modelPath,
        OnnxRuntimeOptions options,
        Action<SessionOptions>? configureProviders = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        ArgumentNullException.ThrowIfNull(options);

        if (configureProviders is not null)
        {
            using var customOptions = BuildSessionOptions(options, useCuda: false);
            configureProviders(customOptions);
            return new InferenceSession(modelPath, customOptions);
        }

        if (options.Device?.Type == DeviceType.CUDA)
        {
            if (IsCudaAvailable)
            {
                try
                {
                    using var cudaOptions = BuildSessionOptions(options, useCuda: true);
                    return new InferenceSession(modelPath, cudaOptions);
                }
                catch (OnnxRuntimeException ex)
                {
                    Trace.TraceWarning($"CUDA session failed for '{modelPath}', falling back to CPU: {ex.Message}");
                }
            }
            else
            {
                Trace.TraceWarning($"{CudaProvider} is unavailable, running '{modelPath}' on CPU.");
            }
        }

        using var cpuOptions = BuildSessionOptions(options, useCuda: false);
        return new InferenceSession(modelPath, cpuOptions);
    }

    private static SessionOptions BuildSessionOptions(OnnxRuntimeOptions options, bool useCuda)
    {
        var sessionOptions = new SessionOptions();
        try
        {
            if (options.OptimizationLevel is { } optimizationLevel)
                sessionOptions.GraphOptimizationLevel = optimizationLevel;
            if (options.ExecutionMode is { } executionMode)
                sessionOptions.ExecutionMode = executionMode;
            if (options.IntraOpNumThreads is { } intraOpThreads)
                sessionOptions.IntraOpNumThreads = intraOpThreads;
            if (options.InterOpNumThreads is { } interOpThreads)
                sessionOptions.InterOpNumThreads = interOpThreads;
            if (options.EnableMemoryPattern is { } enableMemoryPattern)
                sessionOptions.EnableMemoryPattern = enableMemoryPattern;
            if (options.EnableCpuMemArena is { } enableCpuMemArena)
                sessionOptions.EnableCpuMemArena = enableCpuMemArena;
            if (options.LogSeverityLevel is { } logSeverityLevel)
                sessionOptions.LogSeverityLevel = logSeverityLevel;
            if (!string.IsNullOrEmpty(options.OptimizedModelFilePath))
                sessionOptions.OptimizedModelFilePath = options.OptimizedModelFilePath;

            if (options.SessionConfigEntries is not null)
            {
                foreach (var (key, value) in options.SessionConfigEntries)
                    sessionOptions.AddSessionConfigEntry(key, value);
            }

            if (useCuda)
                AppendCuda(sessionOptions, options);

            return sessionOptions;
        }
        catch
        {
            sessionOptions.Dispose();
            throw;
        }
    }

    private static void AppendCuda(SessionOptions sessionOptions, OnnxRuntimeOptions options)
    {
        var providerOptions = new Dictionary<string, string>
        {
            ["device_id"] = options.Device!.Index.ToString(System.Globalization.CultureInfo.InvariantCulture)
        };

        if (options.ProviderOptions is not null)
        {
            foreach (var (key, value) in options.ProviderOptions)
                providerOptions[key] = value;
        }

        using var cudaOptions = new OrtCUDAProviderOptions();
        cudaOptions.UpdateOptions(providerOptions);
        sessionOptions.AppendExecutionProvider_CUDA(cudaOptions);
    }
}
