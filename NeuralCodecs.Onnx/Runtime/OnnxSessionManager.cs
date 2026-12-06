using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Manages ONNX Runtime inference sessions with standardized configuration.
/// Provides utilities for session creation, execution provider setup, and resource management.
/// </summary>
/// <remarks>
/// All sessions created by this manager use the same <see cref="OnnxRuntimeOptions"/>. If you need
/// different options per session, create separate OnnxSessionManager instances.
///
/// All sessions created through this manager are tracked and disposed when the manager is disposed.
/// </remarks>
public sealed class OnnxSessionManager : IDisposable
{
    private static readonly OnnxRuntimeOptions BaseDefaults = new()
    {
        Device = DeviceConfiguration.CPU,
        OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
        IntraOpNumThreads = 0,
        InterOpNumThreads = 1,
        EnableMemoryPattern = true,
        EnableCpuMemArena = true
    };

    private readonly List<InferenceSession> _sessions = [];
    private readonly OnnxRuntimeOptions _options;
    private bool _disposed = false;

    /// <summary>
    /// Initializes a new session manager.
    /// </summary>
    /// <param name="options">Caller options. Unset values inherit <paramref name="modelDefaults"/>.</param>
    /// <param name="modelDefaults">The model's tuned defaults.</param>
    public OnnxSessionManager(OnnxRuntimeOptions? options = null, OnnxRuntimeOptions? modelDefaults = null)
    {
        _options = OnnxRuntimeOptions.Resolve(options, (modelDefaults ?? new OnnxRuntimeOptions()).WithDefaults(BaseDefaults));
    }

    /// <summary>Gets the resolved runtime options.</summary>
    public OnnxRuntimeOptions Options => _options;

    /// <summary>
    /// Creates an inference session from the specified model file.
    /// </summary>
    /// <param name="modelPath">Path to the ONNX model file</param>
    /// <returns>Created inference session</returns>
    /// <exception cref="LoadException">Thrown when model loading fails</exception>
    public InferenceSession CreateSession(string modelPath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!System.IO.File.Exists(modelPath))
            throw new LoadException($"Model file not found: {modelPath}");

        if (!string.IsNullOrEmpty(_options.OptimizedModelFilePath) && _sessions.Count > 0)
        {
            throw new ConfigurationException(
                "OptimizedModelFilePath can only be used with a model that creates one session.");
        }

        try
        {
            var session = OnnxSessionFactory.Create(modelPath, _options);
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        var sessions = new Dictionary<string, InferenceSession>();

        foreach (var kvp in modelPaths)
        {
            try
            {
                sessions[kvp.Key] = CreateSession(kvp.Value);
            }
            catch (Exception ex)
            {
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
        return [.. OrtEnv.Instance().GetAvailableProviders()];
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
            InputNames = [.. session.InputMetadata.Keys],
            OutputNames = [.. session.OutputMetadata.Keys],
            CustomMetadata = metadata.CustomMetadataMap
        };
    }

    /// <summary>
    /// Model metadata information.
    /// </summary>
    public class ModelMetadataInfo
    {
        /// <summary>Name of the tool that produced the model.</summary>
        public string ProducerName { get; init; } = string.Empty;
        public long Version { get; init; }
        public string Description { get; init; } = string.Empty;
        public string[] InputNames { get; init; } = [];
        public string[] OutputNames { get; init; } = [];
        /// <summary>Custom metadata entries stored in the model.</summary>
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
            _disposed = true;
        }
    }
}
