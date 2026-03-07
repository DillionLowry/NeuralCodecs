using Microsoft.ML.OnnxRuntime;
using Microsoft.Win32;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Events;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Loading.Cache;
using NeuralCodecs.Core.Loading.Repository;
using NeuralCodecs.Core.Validation;
using System.Text.Json;
using CoreModelMetadata = NeuralCodecs.Core.Loading.ModelMetadata;

namespace NeuralCodecs.Onnx;

/// <summary>
/// Provides functionality to load and manage ONNX-based neural network models.
/// Handles both local and remote model loading, caching, and validation with ONNX Runtime.
/// </summary>
public class OnnxModelLoader : ModelLoader
{
    public OnnxModelLoader(
        IModelCache? cache = null,
        IModelRepository? repository = null,
        IModelValidator<IModelConfig>? validator = null) : base(BackendType.Onnx, cache, repository, validator) { }

    /// <summary>
    /// Creates ONNX Runtime session options configured for the specified device.
    /// </summary>
    /// <param name="device">The device configuration (CPU, CUDA, etc.).</param>
    /// <returns>Configured session options.</returns>
    private SessionOptions CreateSessionOptions(DeviceConfiguration? device)
    {
        var sessionOptions = new SessionOptions
        {
            LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING,
            EnableMemoryPattern = true,
            EnableCpuMemArena = true
        };

        // Configure execution provider based on device type
        if (device?.Type == DeviceType.CUDA)
        {
            try
            {
                // Try to use CUDA execution provider
                sessionOptions.AppendExecutionProvider_CUDA(device.Index);
                OnProgress?.Invoke(this, new LoadProgressEventArgs(
                    $"Using CUDA device {device.Index}", 0.0));
            }
            catch (Exception ex)
            {
                RaiseOnError(new LoadErrorEventArgs(
                    "CUDA Initialization",
                    new LoadException("Failed to initialize CUDA execution provider, falling back to CPU", ex)));
                // Will fall back to CPU
            }       
        }
        else
        {
            // CPU is the default execution provider
            OnProgress?.Invoke(this, new LoadProgressEventArgs(
                "Using CPU execution provider", 0.0));
        }

        return sessionOptions;
    }

}
