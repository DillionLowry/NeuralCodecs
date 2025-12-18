using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Manages ONNX Runtime inference sessions with standardized configuration.
/// Provides utilities for session creation, execution provider setup, and resource management.
/// </summary>
/// <remarks>
/// This manager shares a single SessionOptions instance across all sessions it creates.
/// This is efficient when all sessions use the same configuration. If you need different
/// configurations per session, create separate OnnxSessionManager instances.
/// 
/// All sessions created through this manager are tracked and disposed when the manager is disposed.
/// </remarks>
public sealed class OnnxSessionManager : IDisposable
{
    private readonly List<InferenceSession> _sessions = new();
    private readonly SessionOptions _sessionOptions;
    private bool _disposed = false;

    /// <summary>
    /// Configuration options for ONNX session creation.
    /// </summary>
    public class OnnxSessionOptions
    {
        /// <summary>
        /// Device configuration for execution.
        /// </summary>
        public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

        /// <summary>
        /// Graph optimization level. Default: All.
        /// </summary>
        public GraphOptimizationLevel OptimizationLevel { get; set; } = GraphOptimizationLevel.ORT_ENABLE_ALL;

        /// <summary>
        /// Execution mode: Sequential (default) or Parallel.
        /// Sequential is better for single-threaded scenarios.
        /// Parallel enables parallel execution of operators within a graph.
        /// </summary>
        public ExecutionMode ExecutionMode { get; set; } = ExecutionMode.ORT_SEQUENTIAL;

        /// <summary>
        /// Number of intra-op threads. 0 = auto-detect optimal count.
        /// </summary>
        public int IntraOpNumThreads { get; set; } = 0;

        /// <summary>
        /// Number of inter-op threads.
        /// </summary>
        public int InterOpNumThreads { get; set; } = 1;

        /// <summary>
        /// Enable memory pattern optimization.
        /// </summary>
        public bool EnableMemoryPattern { get; set; } = true;

        /// <summary>
        /// Enable CPU memory arena.
        /// </summary>
        public bool EnableCpuMemArena { get; set; } = true;

        /// <summary>
        /// Custom execution provider options.
        /// </summary>
        public Dictionary<string, string>? ExecutionProviderOptions { get; set; }

        /// <summary>
        /// Default options with balanced performance settings.
        /// </summary>
        public static OnnxSessionOptions Default => new();

        /// <summary>
        /// Options optimized for high-performance CPU execution.
        /// Uses parallel execution mode for multi-threaded operator execution.
        /// </summary>
        public static OnnxSessionOptions HighPerformanceCpu => new()
        {
            IntraOpNumThreads = Environment.ProcessorCount,
            InterOpNumThreads = Math.Max(1, Environment.ProcessorCount / 4),
            ExecutionMode = ExecutionMode.ORT_PARALLEL,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            EnableMemoryPattern = true,
            EnableCpuMemArena = true
        };

        /// <summary>
        /// Options for low-latency single-threaded execution.
        /// </summary>
        public static OnnxSessionOptions LowLatency => new()
        {
            IntraOpNumThreads = 1,
            InterOpNumThreads = 1,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            EnableMemoryPattern = true,
            EnableCpuMemArena = false
        };
    }

    /// <summary>
    /// Initializes a new session manager with specified options.
    /// </summary>
    /// <param name="options">Session configuration options</param>
    public OnnxSessionManager(OnnxSessionOptions? options = null)
    {
        options ??= OnnxSessionOptions.Default;
        _sessionOptions = CreateSessionOptions(options);
    }

    /// <summary>
    /// Creates a SessionOptions object with specified configuration.
    /// </summary>
    private SessionOptions CreateSessionOptions(OnnxSessionOptions options)
    {
        var sessionOptions = new SessionOptions
        {
            GraphOptimizationLevel = options.OptimizationLevel,
            ExecutionMode = options.ExecutionMode,
            IntraOpNumThreads = options.IntraOpNumThreads,
            InterOpNumThreads = options.InterOpNumThreads,
            EnableMemoryPattern = options.EnableMemoryPattern,
            EnableCpuMemArena = options.EnableCpuMemArena
        };

        ConfigureExecutionProvider(sessionOptions, options.Device, options.ExecutionProviderOptions);
        return sessionOptions;
    }

    /// <summary>
    /// Configures the execution provider based on device configuration.
    /// </summary>
    private void ConfigureExecutionProvider(
        SessionOptions sessionOptions,
        DeviceConfiguration device,
        Dictionary<string, string>? customOptions = null)
    {
        if (device.Type == DeviceType.CPU)
        {
            sessionOptions.EnableCpuMemArena = true;
            return;
        }

        var availableProviders = OrtEnv.Instance().GetAvailableProviders();

        if (device.Type == DeviceType.CUDA)
        {
            if (availableProviders.Contains("CUDAExecutionProvider"))
            {
                sessionOptions.AppendExecutionProvider_CUDA(device.Index);
            }
            else if (availableProviders.Contains("DmlExecutionProvider"))
            {
                // Fallback to DirectML if CUDA not available
                ConfigureDirectML(sessionOptions, customOptions);
            }
            else
            {
                throw new ConfigurationException(
                    "GPU acceleration requested but no compatible execution provider available. " +
                    $"Available providers: {string.Join(", ", availableProviders)}");
            }
        }
    }

    /// <summary>
    /// Configures DirectML execution provider with optimizations.
    /// </summary>
    private void ConfigureDirectML(SessionOptions sessionOptions, Dictionary<string, string>? customOptions)
    {
        var dmlOptions = customOptions ?? new Dictionary<string, string>
        {
            { "disable_metacommands", "1" } // Disable for better performance with smaller models
        };

        try
        {
            sessionOptions.AppendExecutionProvider("DML", dmlOptions);
        }
        catch
        {
            // Fallback to default DirectML configuration
            sessionOptions.AppendExecutionProvider_DML();
        }
    }

    /// <summary>
    /// Creates an inference session from the specified model file.
    /// </summary>
    /// <param name="modelPath">Path to the ONNX model file</param>
    /// <returns>Created inference session</returns>
    /// <exception cref="LoadException">Thrown when model loading fails</exception>
    public InferenceSession CreateSession(string modelPath)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!System.IO.File.Exists(modelPath))
            throw new LoadException($"Model file not found: {modelPath}");

        try
        {
            var session = new InferenceSession(modelPath, _sessionOptions);
            _sessions.Add(session);
            return session;
        }
        catch (Exception ex)
        {
            throw new LoadException($"Failed to create ONNX session from {modelPath}: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Creates multiple inference sessions from the specified model files.
    /// </summary>
    /// <param name="modelPaths">Dictionary of name to model path mappings</param>
    /// <returns>Dictionary of name to inference session mappings</returns>
    public Dictionary<string, InferenceSession> CreateSessions(Dictionary<string, string> modelPaths)
    {
        var sessions = new Dictionary<string, InferenceSession>();

        foreach (var kvp in modelPaths)
        {
            try
            {
                sessions[kvp.Key] = CreateSession(kvp.Value);
            }
            catch (Exception ex)
            {
                // Cleanup already created sessions on error
                foreach (var session in sessions.Values)
                {
                    session?.Dispose();
                }
                throw new LoadException($"Failed to create session '{kvp.Key}': {ex.Message}", ex);
            }
        }

        return sessions;
    }

    /// <summary>
    /// Gets information about available execution providers.
    /// </summary>
    public static string[] GetAvailableProviders()
    {
        return OrtEnv.Instance().GetAvailableProviders().ToArray();
    }

    /// <summary>
    /// Checks if a specific execution provider is available.
    /// </summary>
    public static bool IsProviderAvailable(string providerName)
    {
        return OrtEnv.Instance().GetAvailableProviders().Contains(providerName);
    }

    /// <summary>
    /// Gets model metadata from an inference session.
    /// </summary>
    public static ModelMetadataInfo GetModelMetadata(InferenceSession session)
    {
        var metadata = session.ModelMetadata;
        return new ModelMetadataInfo
        {
            ProducerName = metadata.ProducerName ?? "Unknown",
            Version = metadata.Version,
            Description = metadata.Description ?? "No description",
            InputNames = session.InputMetadata.Keys.ToArray(),
            OutputNames = session.OutputMetadata.Keys.ToArray(),
            CustomMetadata = metadata.CustomMetadataMap
        };
    }

    /// <summary>
    /// Model metadata information.
    /// </summary>
    public class ModelMetadataInfo
    {
        public string ProducerName { get; init; } = string.Empty;
        public long Version { get; init; }
        public string Description { get; init; } = string.Empty;
        public string[] InputNames { get; init; } = Array.Empty<string>();
        public string[] OutputNames { get; init; } = Array.Empty<string>();
        public IDictionary<string, string> CustomMetadata { get; init; } = new Dictionary<string, string>();
    }

    /// <summary>
    /// Disposes all managed sessions and resources.
    /// </summary>
    public void Dispose()
    {
        if (!_disposed)
        {
            foreach (var session in _sessions)
            {
                session?.Dispose();
            }
            _sessions.Clear();

            _sessionOptions?.Dispose();
            _disposed = true;
        }
    }
}
