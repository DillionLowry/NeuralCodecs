using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using System.Text.Json;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Represents metadata information about an ONNX model node.
    /// </summary>
    public record NodeMetadata
    {
        /// <summary>
        /// Gets the name of the node.
        /// </summary>
        public string Name { get; init; } = string.Empty;

        /// <summary>
        /// Gets the data type of the node.
        /// </summary>
        public string DataType { get; init; } = string.Empty;

        /// <summary>
        /// Gets the shape of the node tensor.
        /// </summary>
        public int[] Shape { get; init; } = Array.Empty<int>();

        /// <summary>
        /// Gets whether any dimension in the shape is dynamic (variable).
        /// </summary>
        public bool HasDynamicShape => Shape.Any(dim => dim == -1);
    }

    /// <summary>
    /// Provides utilities for extracting and working with ONNX model metadata.
    /// </summary>
    public class OnnxModelMetadata : IDisposable
    {
        private readonly InferenceSession? _session;
        private bool _disposed;

        /// <summary>
        /// Initializes a new instance of the <see cref="OnnxModelMetadata"/> class.
        /// </summary>
        /// <param name="session">The inference session to extract metadata from.</param>
        private OnnxModelMetadata(InferenceSession session)
        {
            _session = session;
            ExtractMetadata();
        }

        /// <summary>
        /// Gets metadata for all input nodes in the model.
        /// </summary>
        public Dictionary<string, NodeMetadata> InputNodes { get; private set; } = new();

        /// <summary>
        /// Gets metadata for all output nodes in the model.
        /// </summary>
        public Dictionary<string, NodeMetadata> OutputNodes { get; private set; } = new();

        /// <summary>
        /// Gets custom metadata stored in the ONNX model.
        /// </summary>
        public Dictionary<string, string> CustomMetadata { get; private set; } = new();

        /// <summary>
        /// Gets the model version if available in metadata.
        /// </summary>
        public string? ModelVersion { get; private set; }

        /// <summary>
        /// Gets the producer name if available in metadata.
        /// </summary>
        public string? ProducerName { get; private set; }

        /// <summary>
        /// Gets the graph description if available in metadata.
        /// </summary>
        public string? Description { get; private set; }

        /// <summary>
        /// Extracts metadata from an ONNX model file.
        /// </summary>
        /// <param name="modelPath">The path to the ONNX model file.</param>
        /// <param name="sessionOptions">Optional session options for loading the model.</param>
        /// <returns>A new OnnxModelMetadata instance containing the extracted metadata.</returns>
        public static OnnxModelMetadata Extract(string modelPath, SessionOptions? sessionOptions = null)
        {
            if (!File.Exists(modelPath))
            {
                throw new FileNotFoundException($"ONNX model file not found: {modelPath}");
            }

            var session = new InferenceSession(modelPath, sessionOptions ?? new SessionOptions());
            return new OnnxModelMetadata(session);
        }

        /// <summary>
        /// Extracts metadata from an existing inference session.
        /// </summary>
        /// <param name="session">The inference session to extract metadata from.</param>
        /// <returns>A new OnnxModelMetadata instance containing the extracted metadata.</returns>
        public static OnnxModelMetadata FromSession(InferenceSession session)
        {
            return new OnnxModelMetadata(session);
        }

        /// <summary>
        /// Gets a custom metadata value with the specified key.
        /// </summary>
        /// <typeparam name="T">The type to deserialize the metadata value to.</typeparam>
        /// <param name="key">The metadata key.</param>
        /// <returns>The deserialized metadata value, or default(T) if not found.</returns>
        public T? GetCustomMetadata<T>(string key)
        {
            if (!CustomMetadata.TryGetValue(key, out var value))
                return default;

            try
            {
                if (typeof(T) == typeof(string))
                    return (T)(object)value;

                return JsonSerializer.Deserialize<T>(value);
            }
            catch (JsonException)
            {
                return default;
            }
        }

        /// <summary>
        /// Attempts to infer a model configuration from the metadata.
        /// </summary>
        /// <param name="config">The inferred model configuration if successful.</param>
        /// <returns>True if a configuration could be inferred, false otherwise.</returns>
        public bool TryInferModelConfig(out IModelConfig? config)
        {
            config = null;

            try
            {
                var modelConfig = new ModelConfig();

                // Try to extract sample rate from metadata
                if (GetCustomMetadata<int>("sample_rate") is int sampleRate && sampleRate > 0)
                {
                    modelConfig.SampleRate = sampleRate;
                }
                else if (GetCustomMetadata<string>("sample_rate") is string sampleRateStr && 
                         int.TryParse(sampleRateStr, out var parsedSampleRate))
                {
                    modelConfig.SampleRate = parsedSampleRate;
                }

                // Try to extract architecture from metadata
                if (GetCustomMetadata<string>("architecture") is string architecture)
                {
                    modelConfig.Architecture = architecture;
                }
                else if (ProducerName != null)
                {
                    modelConfig.Architecture = ProducerName;
                }

                // Try to extract version
                if (ModelVersion != null)
                {
                    modelConfig.Version = ModelVersion;
                }
                else if (GetCustomMetadata<string>("version") is string version)
                {
                    modelConfig.Version = version;
                }

                // Add all custom metadata
                foreach (var kvp in CustomMetadata)
                {
                    modelConfig.Metadata[kvp.Key] = kvp.Value;
                }

                config = modelConfig;
                return true;
            }
            catch
            {
                return false;
            }
        }

        /// <summary>
        /// Gets the primary input node metadata (first input node).
        /// </summary>
        /// <returns>The primary input node metadata, or null if no inputs exist.</returns>
        public NodeMetadata? GetPrimaryInput()
        {
            return InputNodes.Values.FirstOrDefault();
        }

        /// <summary>
        /// Gets the primary output node metadata (first output node).
        /// </summary>
        /// <returns>The primary output node metadata, or null if no outputs exist.</returns>
        public NodeMetadata? GetPrimaryOutput()
        {
            return OutputNodes.Values.FirstOrDefault();
        }

        /// <summary>
        /// Checks if the model has the expected input/output structure for an audio codec.
        /// </summary>
        /// <returns>True if the model appears to be an audio codec, false otherwise.</returns>
        public bool IsAudioCodec()
        {
            // Check for typical audio codec patterns
            var hasAudioInput = InputNodes.Values.Any(node => 
                node.Name.Contains("audio", StringComparison.OrdinalIgnoreCase) ||
                node.Shape.Length >= 2); // Typical audio tensor has at least 2 dimensions

            var hasLatentOutput = OutputNodes.Values.Any(node =>
                node.Name.Contains("latent", StringComparison.OrdinalIgnoreCase) ||
                node.Name.Contains("code", StringComparison.OrdinalIgnoreCase) ||
                node.Name.Contains("embed", StringComparison.OrdinalIgnoreCase));

            return hasAudioInput || hasLatentOutput;
        }

        /// <summary>
        /// Checks if the model has the expected structure for a TTS model.
        /// </summary>
        /// <returns>True if the model appears to be a TTS model, false otherwise.</returns>
        public bool IsTTSModel()
        {
            var hasTextInput = InputNodes.Values.Any(node =>
                node.Name.Contains("text", StringComparison.OrdinalIgnoreCase) ||
                node.Name.Contains("token", StringComparison.OrdinalIgnoreCase) ||
                node.DataType.Contains("int", StringComparison.OrdinalIgnoreCase));

            var hasAudioOutput = OutputNodes.Values.Any(node =>
                node.Name.Contains("audio", StringComparison.OrdinalIgnoreCase) ||
                node.Name.Contains("mel", StringComparison.OrdinalIgnoreCase) ||
                node.Name.Contains("spectrogram", StringComparison.OrdinalIgnoreCase));

            return hasTextInput && hasAudioOutput;
        }

        /// <summary>
        /// Extracts metadata from the inference session.
        /// </summary>
        private void ExtractMetadata()
        {
            if (_session == null) return;

            try
            {
                // Extract input metadata
                foreach (var inputMeta in _session.InputMetadata)
                {
                    var shape = inputMeta.Value.Dimensions.Select(d => (int)d).ToArray();
                    InputNodes[inputMeta.Key] = new NodeMetadata
                    {
                        Name = inputMeta.Key,
                        DataType = inputMeta.Value.ElementType.ToString(),
                        Shape = shape
                    };
                }

                // Extract output metadata
                foreach (var outputMeta in _session.OutputMetadata)
                {
                    var shape = outputMeta.Value.Dimensions.Select(d => (int)d).ToArray();
                    OutputNodes[outputMeta.Key] = new NodeMetadata
                    {
                        Name = outputMeta.Key,
                        DataType = outputMeta.Value.ElementType.ToString(),
                        Shape = shape
                    };
                }

                // Extract custom metadata
                var modelMetadata = _session.ModelMetadata;
                CustomMetadata = modelMetadata.CustomMetadataMap.ToDictionary(kvp => kvp.Key, kvp => kvp.Value);
                ProducerName = modelMetadata.ProducerName;
                ModelVersion = modelMetadata.Version.ToString();
                Description = modelMetadata.Description;
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException($"Failed to extract model metadata: {ex.Message}", ex);
            }
        }

        /// <summary>
        /// Disposes the resources used by this metadata instance.
        /// </summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                _session?.Dispose();
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }
    }

    /// <summary>
    /// A basic implementation of IModelConfig for use with inferred configurations.
    /// </summary>
    internal class ModelConfig : IModelConfig
    {
        public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;
        public int SampleRate { get; set; } = 16000;
        public string Architecture { get; set; } = "Unknown";
        public string Version { get; set; } = "1.0.0";
        public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>();
    }
}
