using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Utils;
using System.Collections.Concurrent;
using System.Numerics.Tensors;

namespace SnacAudioProcessor
{
    /// <summary>
    /// NeuCodec ONNX decoder for converting FSQ codes to audio.
    /// Provides high-performance neural audio decoding using ONNX Runtime.
    /// </summary>
    public class NeuCodecDecoder : IDisposable
    {
        private readonly InferenceSession _session;
        private readonly OnnxSessionManager _sessionManager;
        private readonly string _modelPath;
        private bool _disposed = false;

        // Model constants
        public const int SampleRate = 24000;
        public const int HopLength = 480;

        /// <summary>
        /// Configuration options for NeuCodec decoding.
        /// </summary>
        public class DecodingOptions
        {
            /// <summary>
            /// Number of parallel threads for ONNX inference. Default: Environment.ProcessorCount.
            /// </summary>
            public int IntraOpNumThreads { get; init; } = Environment.ProcessorCount;

            /// <summary>
            /// Number of threads for parallel execution. Default: 1.
            /// </summary>
            public int InterOpNumThreads { get; init; } = 1;

            /// <summary>
            /// Graph optimization level. Default: All.
            /// </summary>
            public GraphOptimizationLevel OptimizationLevel { get; init; } = GraphOptimizationLevel.ORT_ENABLE_ALL;

            /// <summary>
            /// Execution provider preference. Default: CPU.
            /// </summary>
            public ExecutionProvider Provider { get; init; } = ExecutionProvider.CUDA;

            /// <summary>
            /// Default options optimized for balanced performance.
            /// </summary>
            public static DecodingOptions Default => new();

            /// <summary>
            /// Options optimized for maximum performance (uses all CPU cores).
            /// </summary>
            public static DecodingOptions HighPerformance => new()
            {
                IntraOpNumThreads = Environment.ProcessorCount,
                InterOpNumThreads = Math.Max(1, Environment.ProcessorCount / 4),
                OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
            };

            /// <summary>
            /// Options for low-latency processing (single-threaded).
            /// </summary>
            public static DecodingOptions LowLatency => new()
            {
                IntraOpNumThreads = 1,
                InterOpNumThreads = 1,
                OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            };
        }

        public enum ExecutionProvider
        {
            CPU,
            CUDA,
            DirectML,
            CoreML
        }

        /// <summary>
        /// Initializes the NeuCodec ONNX decoder.
        /// </summary>
        /// <param name="modelPath">Path to the NeuCodec ONNX model file</param>
        /// <param name="options">Decoding options (null for defaults)</param>
        public NeuCodecDecoder(string modelPath, DecodingOptions? options = null)
        {
            if (string.IsNullOrEmpty(modelPath))
                throw new ArgumentNullException(nameof(modelPath));

            if (!File.Exists(modelPath))
                throw new FileNotFoundException($"Model file not found: {modelPath}");

            _modelPath = modelPath;
            options ??= DecodingOptions.Default;

            if (!File.Exists(modelPath))
                throw new LoadException($"Decoder model not found at: {modelPath}", "NeuCodec-Decoder", modelPath);

            try
            {
                // Determine device configuration from provider
                var deviceConfig = options.Provider == ExecutionProvider.CUDA 
                    ? DeviceConfiguration.CUDA(0) 
                    : DeviceConfiguration.CPU;

                _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
                {
                    Device = deviceConfig,
                    OptimizationLevel = options.OptimizationLevel,
                    EnableMemoryPattern = true,
                    IntraOpNumThreads = options.IntraOpNumThreads,
                    InterOpNumThreads = options.InterOpNumThreads
                });

                _session = _sessionManager.CreateSession(modelPath);
            }
            catch (Exception ex) when (ex is not LoadException)
            {
                throw new LoadException($"Failed to load NeuCodec decoder: {ex.Message}", ex, "NeuCodec-Decoder", modelPath);
            }
        }

        /// <summary>
        /// Encodes audio to FSQ codes (placeholder - encoder not yet implemented).
        /// </summary>
        /// <param name="audio">Audio waveform</param>
        /// <returns>FSQ codes</returns>
        /// <exception cref="NotImplementedException">Encoder not yet implemented</exception>
        public int[] EncodeAudio(float[] audio)
        {
            throw new NotImplementedException("NeuCodec encoder is not yet implemented. Only decoding is currently supported.");
        }

        /// <summary>
        /// Decodes FSQ codes to audio waveform.
        /// </summary>
        /// <param name="codes">FSQ codes array with shape [batch_size, 1, sequence_length]</param>
        /// <returns>Decoded audio waveform with shape [batch_size, 1, audio_length]</returns>
        public float[,,] DecodeToAudio(int[,,] codes)
        {
            if (codes == null)
                throw new ArgumentNullException(nameof(codes));

            if (codes.GetLength(1) != 1)
                throw new ArgumentException("Codes must have shape [batch_size, 1, sequence_length]", nameof(codes));

            try
            {
                // Get dimensions
                int batchSize = codes.GetLength(0);
                int channels = codes.GetLength(1);  // Should always be 1
                int seqLength = codes.GetLength(2);

                // Flatten the 3D array to 1D array for DenseTensor
                // DenseTensor constructor requires a 1D array + dimensions
                int totalElements = batchSize * channels * seqLength;
                int[] flatCodes = new int[totalElements];

                int idx = 0;
                for (int b = 0; b < batchSize; b++)
                {
                    for (int c = 0; c < channels; c++)
                    {
                        for (int s = 0; s < seqLength; s++)
                        {
                            flatCodes[idx++] = codes[b, c, s];
                        }
                    }
                }

                // Create ONNX tensor from flattened codes
                var inputTensor = new DenseTensor<int>(flatCodes, new[] { batchSize, channels, seqLength });
                var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("codes", inputTensor) };

                // Run inference
                using var results = _session.Run(inputs);

                // Get the output tensor
                var outputTensor = results.First().AsTensor<float>();

                // Convert to 3D array [batch_size, 1, audio_length]
                int outputBatch = outputTensor.Dimensions[0];
                int outputChannels = outputTensor.Dimensions[1];
                int audioLength = outputTensor.Dimensions[2];

                var outputArray = new float[outputBatch, outputChannels, audioLength];

                for (int b = 0; b < outputBatch; b++)
                {
                    for (int c = 0; c < outputChannels; c++)
                    {
                        for (int a = 0; a < audioLength; a++)
                        {
                            outputArray[b, c, a] = outputTensor[b, c, a];
                        }
                    }
                }

                return outputArray;
            }
            catch (Exception ex) when (ex is not CodecException)
            {
                throw new CodecException($"Failed to decode audio: {ex.Message}", "NeuCodec", CodecOperation.Decoding, innerException: ex);
            }
        }

        /// <summary>
        /// Decodes FSQ codes to mono audio waveform (convenience method for single batch).
        /// </summary>
        /// <param name="codes">FSQ codes array with shape [sequence_length]</param>
        /// <returns>Decoded mono audio waveform</returns>
        public float[] DecodeToMonoAudio(int[] codes)
        {
            return DecodeToMonoAudio(codes.AsSpan());
        }

        /// <summary>
        /// Decodes FSQ codes to mono audio waveform using span (zero-copy).
        /// </summary>
        /// <param name="codes">FSQ codes span with shape [sequence_length]</param>
        /// <returns>Decoded mono audio waveform</returns>
        public float[] DecodeToMonoAudio(ReadOnlySpan<int> codes)
        {
            // Reshape to [1, 1, sequence_length]
            var reshapedCodes = new int[1, 1, codes.Length];
            for (int i = 0; i < codes.Length; i++)
            {
                reshapedCodes[0, 0, i] = codes[i];
            }

            // Decode
            var audioArray = DecodeToAudio(reshapedCodes);

            // Extract mono channel from [1, 1, audio_length] to [audio_length]
            var monoAudio = new float[audioArray.GetLength(2)];
            for (int i = 0; i < audioArray.GetLength(2); i++)
            {
                monoAudio[i] = audioArray[0, 0, i];
            }

            return monoAudio;
        }

        /// <summary>
        /// Decodes FSQ codes from long array (for compatibility with NeuTTS output).
        /// </summary>
        /// <param name="codes">FSQ codes as long array</param>
        /// <returns>Decoded mono audio waveform</returns>
        public float[] DecodeToMonoAudio(long[] codes)
        {
            return DecodeToMonoAudio(codes.AsSpan());
        }

        /// <summary>
        /// Decodes FSQ codes from long span (zero-copy, for compatibility with NeuTTS output).
        /// </summary>
        /// <param name="codes">FSQ codes as long span</param>
        /// <returns>Decoded mono audio waveform</returns>
        public float[] DecodeToMonoAudio(ReadOnlySpan<long> codes)
        {
            // Use ArrayPool for conversion to avoid allocations
            var intCodes = System.Buffers.ArrayPool<int>.Shared.Rent(codes.Length);
            try
            {
                for (int i = 0; i < codes.Length; i++)
                {
                    intCodes[i] = (int)codes[i];
                }
                return DecodeToMonoAudio(intCodes.AsSpan(0, codes.Length));
            }
            finally
            {
                System.Buffers.ArrayPool<int>.Shared.Return(intCodes);
            }
        }

        /// <summary>
        /// Batch decodes multiple sequences of FSQ codes.
        /// </summary>
        /// <param name="batchCodes">List of FSQ code sequences</param>
        /// <returns>List of decoded audio waveforms</returns>
        public List<float[]> DecodeBatch(List<int[]> batchCodes)
        {
            if (batchCodes == null || !batchCodes.Any())
                throw new ArgumentException("Batch codes cannot be null or empty", nameof(batchCodes));

            var results = new List<float[]>();

            // Find maximum sequence length for padding
            int maxLength = batchCodes.Max(codes => codes.Length);
            int batchSize = batchCodes.Count;

            // Create padded batch tensor
            var paddedCodes = new int[batchSize, 1, maxLength];

            for (int b = 0; b < batchSize; b++)
            {
                var codes = batchCodes[b];
                for (int i = 0; i < codes.Length; i++)
                {
                    paddedCodes[b, 0, i] = codes[i];
                }
                // Remaining elements are already 0 (padding)
            }

            // Decode batch
            var decodedBatch = DecodeToAudio(paddedCodes);

            // Extract individual sequences
            for (int b = 0; b < batchSize; b++)
            {
                // Calculate actual length (remove padding artifacts)
                int actualLength = CalculateActualAudioLength(batchCodes[b].Length);
                var audioSeq = new float[actualLength];

                for (int i = 0; i < actualLength && i < decodedBatch.GetLength(2); i++)
                {
                    audioSeq[i] = decodedBatch[b, 0, i];
                }

                results.Add(audioSeq);
            }

            return results;
        }

        /// <summary>
        /// Calculates the expected audio length from the number of FSQ codes.
        /// </summary>
        /// <param name="codeLength">Number of FSQ codes</param>
        /// <returns>Expected audio sample length</returns>
        public static int CalculateActualAudioLength(int codeLength)
        {
            // FSQ codes are at 50Hz, audio is at 24kHz
            // Each code represents hop_length (480) samples
            return codeLength * HopLength;
        }

        /// <summary>
        /// Asynchronously decodes FSQ codes to audio (useful for large sequences).
        /// </summary>
        /// <param name="codes">FSQ codes array</param>
        /// <param name="cancellationToken">Cancellation token</param>
        /// <returns>Task containing decoded mono audio waveform</returns>
        public async Task<float[]> DecodeToMonoAudioAsync(int[] codes, CancellationToken cancellationToken = default)
        {
            return await Task.Run(() =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                return DecodeToMonoAudio(codes);
            }, cancellationToken);
        }

        /// <summary>
        /// Validates that the input codes are within expected range for FSQ.
        /// </summary>
        /// <param name="codes">Codes to validate</param>
        /// <returns>True if valid, false otherwise</returns>
        public static bool ValidateFSQCodes(int[] codes)
        {
            if (codes == null || codes.Length == 0)
                return false;

            // FSQ codes range: [0, 65535] for 16-bit codes
            // NeuCodec uses levels=[4,4,4,4,4,4,4,4] => 4^8 = 65536 possible values
            // See neutts-source/neucodec/onnx/export_onnx.py:42
            const int MinCode = 0;
            const int MaxCode = 65535;

            return codes.All(code => code >= MinCode && code <= MaxCode);
        }

        /// <summary>
        /// Gets information about the loaded model.
        /// </summary>
        /// <returns>Model information including input/output shapes</returns>
        public ModelInfo GetModelInfo()
        {
            var inputMeta = _session.InputMetadata.First();
            var outputMeta = _session.OutputMetadata.First();

            return new ModelInfo
            {
                ModelPath = _modelPath,
                InputName = inputMeta.Key,
                InputShape = inputMeta.Value.Dimensions.ToArray(),
                InputType = inputMeta.Value.ElementType.ToString(),
                OutputName = outputMeta.Key,
                OutputShape = outputMeta.Value.Dimensions.ToArray(),
                OutputType = outputMeta.Value.ElementType.ToString(),
                SampleRate = SampleRate,
                HopLength = HopLength
            };
        }

        /// <summary>
        /// Model information structure.
        /// </summary>
        public struct ModelInfo
        {
            public string ModelPath { get; init; }
            public string InputName { get; init; }
            public int[] InputShape { get; init; }
            public string InputType { get; init; }
            public string OutputName { get; init; }
            public int[] OutputShape { get; init; }
            public string OutputType { get; init; }
            public int SampleRate { get; init; }
            public int HopLength { get; init; }
        }

        public void Dispose()
        {
            Dispose(true);
            GC.SuppressFinalize(this);
        }

        protected virtual void Dispose(bool disposing)
        {
            if (!_disposed && disposing)
            {
                _session?.Dispose();
                _sessionManager?.Dispose();
                _disposed = true;
            }
        }
    }
}