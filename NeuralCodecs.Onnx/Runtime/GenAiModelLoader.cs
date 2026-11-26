using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Loads ONNX Runtime GenAI models from <see cref="OnnxRuntimeOptions"/>. Unset options keep the
/// values in genai_config.json, and a failed CUDA load falls back to CPU.
/// </summary>
internal static class GenAiModelLoader
{
    private const string CudaProvider = "cuda";

    // GenAI must be shut down through OgaHandle before process exit, or native teardown can crash.
    private static readonly Lazy<OgaHandle> Handle = new(() =>
    {
        var handle = new OgaHandle();
        AppDomain.CurrentDomain.ProcessExit += (_, _) => handle.Dispose();
        return handle;
    });

    /// <summary>Loads a GenAI model.</summary>
    /// <param name="modelPath">Directory containing genai_config.json.</param>
    /// <param name="options">Caller options. Only values set here override genai_config.json.</param>
    /// <param name="defaultDevice">The model's default device, used when <paramref name="options"/> sets none.</param>
    public static Model Load(string modelPath, OnnxRuntimeOptions? options, DeviceConfiguration defaultDevice)
    {
        ArgumentNullException.ThrowIfNull(defaultDevice);
        _ = Handle.Value;

        if (options?.ExecutionMode is not null)
            throw new ConfigurationException("GenAI models do not support ExecutionMode.");
        if (!string.IsNullOrEmpty(options?.OptimizedModelFilePath))
            throw new ConfigurationException("GenAI models do not support OptimizedModelFilePath.");
        if (!string.IsNullOrEmpty(options?.ExecutionProviderName))
            throw new ConfigurationException("GenAI models do not support ExecutionProviderName.");

        var overlay = BuildOverlay(options);
        var device = options?.Device ?? defaultDevice;

        if (device.Type == DeviceType.CUDA)
        {
            if (options?.Device is not null)
                OnnxSessionFactory.ValidateCudaDeviceId(options.ProviderOptions, device.Index);

            try
            {
                using var cudaConfig = CreateConfig(modelPath, overlay);
                cudaConfig.AppendProvider(CudaProvider);

                // An inherited device keeps any device_id set in genai_config.json.
                if (options?.Device is not null)
                    cudaConfig.SetProviderOption(CudaProvider, "device_id", device.Index.ToString(CultureInfo.InvariantCulture));

                if (options?.ProviderOptions is not null)
                {
                    foreach (var (key, value) in options.ProviderOptions)
                        cudaConfig.SetProviderOption(CudaProvider, key, value);
                }

                return new Model(cudaConfig);
            }
            catch (OnnxRuntimeGenAIException ex)
            {
                Trace.TraceWarning($"CUDA load failed for '{modelPath}', falling back to CPU: {ex.Message}");
            }
        }

        using var cpuConfig = CreateConfig(modelPath, overlay);
        return new Model(cpuConfig);
    }

    private static Microsoft.ML.OnnxRuntimeGenAI.Config CreateConfig(string modelPath, string? overlay)
    {
        var config = new Microsoft.ML.OnnxRuntimeGenAI.Config(modelPath);
        try
        {
            if (overlay is not null)
                config.Overlay(overlay);
            config.ClearProviders();
            return config;
        }
        catch
        {
            config.Dispose();
            throw;
        }
    }

    private static string? BuildOverlay(OnnxRuntimeOptions? options)
    {
        if (options is null)
            return null;

        var sessionOptions = new JsonObject();
        if (options.IntraOpNumThreads is { } intraOpThreads)
            sessionOptions["intra_op_num_threads"] = intraOpThreads;
        if (options.InterOpNumThreads is { } interOpThreads)
            sessionOptions["inter_op_num_threads"] = interOpThreads;
        if (options.EnableMemoryPattern is { } enableMemoryPattern)
            sessionOptions["enable_mem_pattern"] = enableMemoryPattern;
        if (options.EnableCpuMemArena is { } enableCpuMemArena)
            sessionOptions["enable_cpu_mem_arena"] = enableCpuMemArena;
        if (options.LogSeverityLevel is { } logSeverityLevel)
            sessionOptions["log_severity_level"] = (int)logSeverityLevel;
        if (options.OptimizationLevel is { } optimizationLevel)
            sessionOptions["graph_optimization_level"] = ToGenAiName(optimizationLevel);

        // GenAI reads unknown session_options keys as ORT config entries. Raw entries win.
        if (options.AllowSpinning is { } allowSpinning)
        {
            foreach (var key in OnnxSessionFactory.SpinningKeys)
                sessionOptions[key] = allowSpinning ? "1" : "0";
        }

        if (options.SessionConfigEntries is not null)
        {
            foreach (var (key, value) in options.SessionConfigEntries)
                sessionOptions[key] = value;
        }

        if (sessionOptions.Count == 0)
            return null;

        return new JsonObject
        {
            ["model"] = new JsonObject
            {
                ["decoder"] = new JsonObject { ["session_options"] = sessionOptions }
            }
        }.ToJsonString();
    }

    private static string ToGenAiName(GraphOptimizationLevel level) => level switch
    {
        GraphOptimizationLevel.ORT_DISABLE_ALL => "ORT_DISABLE_ALL",
        GraphOptimizationLevel.ORT_ENABLE_BASIC => "ORT_ENABLE_BASIC",
        GraphOptimizationLevel.ORT_ENABLE_EXTENDED => "ORT_ENABLE_EXTENDED",
        GraphOptimizationLevel.ORT_ENABLE_ALL => "ORT_ENABLE_ALL",
        _ => throw new ConfigurationException($"Unsupported graph optimization level: {level}")
    };
}
