using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Utils;
using System.Buffers;
using System.Collections.Concurrent;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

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
        private const int MaxStackAllocSize = 256;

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
            /// Execution provider preference. Default: CUDA.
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
            ArgumentNullException.ThrowIfNull(codes);

            if (codes.GetLength(1) != 1)
                throw new ArgumentException("Codes must have shape [batch_size, 1, sequence_length]", nameof(codes));

            try
            {
                // Get dimensions
                int batchSize = codes.GetLength(0);
                int channels = codes.GetLength(1);  // Should always be 1
                int seqLength = codes.GetLength(2);
                int totalElements = batchSize * channels * seqLength;

                // Rent buffer from pool
                var flatCodes = ArrayPool<int>.Shared.Rent(totalElements);
                
                try
                {
                    // Use optimized flattening
                    FlattenCodesOptimized(codes, flatCodes.AsSpan(0, totalElements));

                    // Create ONNX tensor from flattened codes
                    var inputTensor = new DenseTensor<int>(flatCodes.AsMemory(0, totalElements), 
                        new[] { batchSize, channels, seqLength });
                    var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("codes", inputTensor) };

                    // Run inference
                    using var results = _session.Run(inputs);

                    // Get the output tensor
                    var outputTensor = results.First().AsTensor<float>();

                    // Convert to 3D array using optimized approach
                    int outputBatch = outputTensor.Dimensions[0];
                    int outputChannels = outputTensor.Dimensions[1];
                    int audioLength = outputTensor.Dimensions[2];

                    var outputArray = new float[outputBatch, outputChannels, audioLength];
                    
                    // Use optimized tensor to array conversion
                    CopyTensorToArrayOptimized(outputTensor, outputArray);

                    return outputArray;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(flatCodes);
                }
            }
            catch (Exception ex) when (ex is not CodecException)
            {
                throw new CodecException($"Failed to decode audio: {ex.Message}", "NeuCodec", CodecOperation.Decoding, innerException: ex);
            }
        }

        /// <summary>
        /// Optimized method to flatten 3D codes array using unsafe operations for maximum performance.
        /// Uses direct memory access which is significantly faster than nested loops.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void FlattenCodesOptimized(int[,,] codes, Span<int> destination)
        {
            int batchSize = codes.GetLength(0);
            int channels = codes.GetLength(1);
            int seqLength = codes.GetLength(2);
            int totalElements = batchSize * channels * seqLength;
            
            // For multidimensional arrays, we need to use unsafe pointer arithmetic
            // This is the fastest way to copy contiguous 3D array data
            unsafe
            {
                fixed (int* pSource = codes)
                fixed (int* pDest = destination)
                {
                    Buffer.MemoryCopy(pSource, pDest, 
                        totalElements * sizeof(int), 
                        totalElements * sizeof(int));
                }
            }
        }

        /// <summary>
        /// Optimized method to copy tensor to 3D array using direct memory operations.
        /// This eliminates nested loops for massive performance improvement.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void CopyTensorToArrayOptimized(Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> tensor, float[,,] destination)
        {
            int outputBatch = tensor.Dimensions[0];
            int outputChannels = tensor.Dimensions[1];
            int audioLength = tensor.Dimensions[2];
            int totalElements = outputBatch * outputChannels * audioLength;

            // Get tensor data as array for fastest access
            var tensorBuffer = tensor.ToArray();
            
            // Use unsafe memory copy for optimal performance
            unsafe
            {
                fixed (float* pSource = tensorBuffer)
                fixed (float* pDest = destination)
                {
                    Buffer.MemoryCopy(pSource, pDest, 
                        totalElements * sizeof(float), 
                        totalElements * sizeof(float));
                }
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
            int seqLength = codes.Length;
            var reshapedCodes = new int[1, 1, seqLength];
            
            // Use optimized copy for reshaping
            var destSpan = MemoryMarshal.CreateSpan(
                ref reshapedCodes[0, 0, 0], 
                seqLength);
            codes.CopyTo(destSpan);

            // Decode
            var audioArray = DecodeToAudio(reshapedCodes);

            // Extract mono channel - use optimized array copy
            int audioLength = audioArray.GetLength(2);
            var monoAudio = new float[audioLength];
            
            // Use Buffer.BlockCopy for faster copying
            Buffer.BlockCopy(audioArray, 0, monoAudio, 0, audioLength * sizeof(float));

            return monoAudio;
        }

        /// <summary>
        /// Decodes FSQ codes to mono audio waveform and writes to provided destination span.
        /// </summary>
        /// <param name="codes">FSQ codes span</param>
        /// <param name="destination">Destination span for audio output</param>
        /// <returns>Number of samples written</returns>
        public int DecodeToMonoAudio(ReadOnlySpan<int> codes, Span<float> destination)
        {
            var audio = DecodeToMonoAudio(codes);
            var sourceSpan = audio.AsSpan();
            int copyLength = Math.Min(sourceSpan.Length, destination.Length);
            sourceSpan.Slice(0, copyLength).CopyTo(destination);
            return copyLength;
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
            int length = codes.Length;
            var intCodes = ArrayPool<int>.Shared.Rent(length);
            
            try
            {
                var intCodesSpan = intCodes.AsSpan(0, length);
                
                // Use vectorized conversion if available
                if (System.Numerics.Vector.IsHardwareAccelerated && length >= System.Numerics.Vector<long>.Count)
                {
                    // Process in chunks using SIMD
                    int vectorSize = System.Numerics.Vector<long>.Count;
                    int i = 0;
                    
                    for (; i <= length - vectorSize; i += vectorSize)
                    {
                        var longVector = new System.Numerics.Vector<long>(codes.Slice(i, vectorSize));
                        // Manual conversion since there's no direct long->int vector conversion
                        for (int j = 0; j < vectorSize; j++)
                        {
                            intCodesSpan[i + j] = (int)longVector[j];
                        }
                    }
                    
                    // Handle remaining elements
                    for (; i < length; i++)
                    {
                        intCodesSpan[i] = (int)codes[i];
                    }
                }
                else
                {
                    // Fallback to regular loop
                    for (int i = 0; i < length; i++)
                    {
                        intCodesSpan[i] = (int)codes[i];
                    }
                }
                
                return DecodeToMonoAudio(intCodesSpan);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(intCodes);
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

            var results = new List<float[]>(batchCodes.Count);

            // Find maximum sequence length for padding
            int maxLength = batchCodes.Max(codes => codes.Length);
            int batchSize = batchCodes.Count;

            // Create padded batch tensor
            var paddedCodes = new int[batchSize, 1, maxLength];

            for (int b = 0; b < batchSize; b++)
            {
                var codes = batchCodes[b];
                int codeLength = codes.Length;
                
                // Use optimized copy instead of element-by-element
                var sourceSpan = codes.AsSpan();
                var destSpan = MemoryMarshal.CreateSpan(ref paddedCodes[b, 0, 0], codeLength);
                sourceSpan.CopyTo(destSpan);
            }

            // Decode batch
            var decodedBatch = DecodeToAudio(paddedCodes);

            // Extract individual sequences
            for (int b = 0; b < batchSize; b++)
            {
                int actualLength = CalculateActualAudioLength(batchCodes[b].Length);
                var audioSeq = new float[actualLength];

                int outputLength = decodedBatch.GetLength(2);
                int copyLength = Math.Min(actualLength, outputLength);
                
                // Use Buffer.BlockCopy for faster extraction
                Buffer.BlockCopy(decodedBatch, 
                    b * outputLength * sizeof(float), 
                    audioSeq, 
                    0, 
                    copyLength * sizeof(float));

                results.Add(audioSeq);
            }

            return results;
        }

        /// <summary>
        /// Batch decodes multiple sequences using ReadOnlySpan for better performance.
        /// </summary>
        /// <param name="batchCodes">Read-only span of FSQ code sequences</param>
        /// <returns>List of decoded audio waveforms</returns>
        public List<float[]> DecodeBatch(ReadOnlySpan<int[]> batchCodes)
        {
            if (batchCodes.IsEmpty)
                throw new ArgumentException("Batch codes cannot be empty", nameof(batchCodes));

            var results = new List<float[]>(batchCodes.Length);

            // Find maximum sequence length for padding
            int maxLength = 0;
            foreach (var codes in batchCodes)
            {
                if (codes.Length > maxLength)
                    maxLength = codes.Length;
            }

            int batchSize = batchCodes.Length;
            var paddedCodes = new int[batchSize, 1, maxLength];

            for (int b = 0; b < batchSize; b++)
            {
                var codes = batchCodes[b].AsSpan();
                int codeLength = codes.Length;
                
                // Use optimized copy
                var destSpan = MemoryMarshal.CreateSpan(ref paddedCodes[b, 0, 0], codeLength);
                codes.CopyTo(destSpan);
            }

            var decodedBatch = DecodeToAudio(paddedCodes);

            for (int b = 0; b < batchSize; b++)
            {
                int actualLength = CalculateActualAudioLength(batchCodes[b].Length);
                var audioSeq = new float[actualLength];

                int outputLength = decodedBatch.GetLength(2);
                int copyLength = Math.Min(actualLength, outputLength);
                
                // Use Buffer.BlockCopy for faster extraction
                Buffer.BlockCopy(decodedBatch, 
                    b * outputLength * sizeof(float), 
                    audioSeq, 
                    0, 
                    copyLength * sizeof(float));

                results.Add(audioSeq);
            }

            return results;
        }

        /// <summary>
        /// Calculates the expected audio length from the number of FSQ codes.
        /// </summary>
        /// <param name="codeLength">Number of FSQ codes</param>
        /// <returns>Expected audio sample length</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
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
        /// Asynchronously decodes FSQ codes to audio using ReadOnlyMemory.
        /// </summary>
        /// <param name="codes">FSQ codes as ReadOnlyMemory</param>
        /// <param name="cancellationToken">Cancellation token</param>
        /// <returns>Task containing decoded mono audio waveform</returns>
        public async Task<float[]> DecodeToMonoAudioAsync(ReadOnlyMemory<int> codes, CancellationToken cancellationToken = default)
        {
            return await Task.Run(() =>
            {
                cancellationToken.ThrowIfCancellationRequested();
                return DecodeToMonoAudio(codes.Span);
            }, cancellationToken);
        }

        /// <summary>
        /// Validates that the input codes are within expected range for FSQ.
        /// </summary>
        /// <param name="codes">Codes to validate</param>
        /// <returns>True if valid, false otherwise</returns>
        public static bool ValidateFSQCodes(ReadOnlySpan<int> codes)
        {
            if (codes.IsEmpty)
                return false;

            // FSQ codes range: [0, 65535] for 16-bit codes
            const int MinCode = 0;
            const int MaxCode = 65535;

            foreach (var code in codes)
            {
                if (code < MinCode || code > MaxCode)
                    return false;
            }

            return true;
        }

        /// <summary>
        /// Validates that the input codes are within expected range for FSQ.
        /// </summary>
        /// <param name="codes">Codes to validate</param>
        /// <returns>True if valid, false otherwise</returns>
        public static bool ValidateFSQCodes(int[] codes)
        {
            return ValidateFSQCodes(codes.AsSpan());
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
        public readonly struct ModelInfo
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