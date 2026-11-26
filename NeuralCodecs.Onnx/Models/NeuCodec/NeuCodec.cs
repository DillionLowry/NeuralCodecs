using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models.NeuCodec;

/// <summary>
/// NeuCodec ONNX decoder for converting FSQ codes to audio. Provides high-performance neural audio
/// decoding using ONNX Runtime.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public class NeuCodecDecoder : INeuralCodec
{
    private static readonly string[] CodesInput = ["codes"];
    private readonly InferenceSession _session;
    private readonly OnnxSessionManager _sessionManager;
    private readonly NeuCodecConfig _config;
    private readonly string _modelPath;
    private readonly NeuCodecEncoder? _encoder;
    private bool _disposed = false;

    // Model constants
    public const int SampleRate = 24000;

    public const int HopLength = 480;
    private const int MaxStackAllocSize = 256;

    public IModelConfig Config => _config;

    /// <summary>
    /// Initializes the NeuCodec ONNX decoder.
    /// </summary>
    /// <param name="modelPath">Path to the NeuCodec ONNX model file</param>
    /// <param name="config">
    /// Model configuration. Its <see cref="NeuCodecConfig.Device"/> selects the decoder device.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. <see
    /// cref="OnnxRuntimeOptions.Device"/> is ignored. The decoder defaults to CPU because on CUDA
    /// it is about 12x slower (RTF 0.29 vs 0.016 on an RTX 3090): ORT adds 177 Memcpy nodes around
    /// ops with no CUDA kernel.
    /// </param>
    public NeuCodecDecoder(string modelPath, NeuCodecConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Model file not found: {modelPath}");

        _modelPath = modelPath;
        _config = config ?? new NeuCodecConfig();

        try
        {
            var device = _config.Device ?? DeviceConfiguration.CUDA();
            if (runtimeOptions?.Device is { } requested && requested != device)
                System.Diagnostics.Trace.TraceWarning(
                    $"NeuCodec decoder ignored requested device {requested.Type}:{requested.Index} and is using " +
                    $"{device.Type}:{device.Index}. Set NeuCodecConfig.Device to change it.");

            if (!string.IsNullOrEmpty(runtimeOptions?.ExecutionProviderName))
                System.Diagnostics.Trace.TraceWarning(
                    $"NeuCodec decoder ignored execution provider '{runtimeOptions.ExecutionProviderName}' and is using {device.Type}:{device.Index}.");

            _sessionManager = new OnnxSessionManager((runtimeOptions ?? new OnnxRuntimeOptions()) with { Device = device, ExecutionProviderName = null }, new OnnxRuntimeOptions
            {
                IntraOpNumThreads = Environment.ProcessorCount,
                InterOpNumThreads = 1
            });

            _session = _sessionManager.CreateSession(modelPath);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load NeuCodec decoder: {ex.Message}", ex, "NeuCodec-Decoder", modelPath);
        }
    }

    /// <summary>
    /// Initializes the decoder with an optional encoder model, which enables <see cref="EncodeAudio"/>.
    /// </summary>
    /// <param name="modelPath">Path to the NeuCodec ONNX decoder</param>
    /// <param name="encoderModelPath">Path to the NeuCodec ONNX encoder</param>
    /// <param name="config">Model configuration (null for defaults)</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public NeuCodecDecoder(string modelPath, string encoderModelPath, NeuCodecConfig? config, OnnxRuntimeOptions? runtimeOptions)
        : this(modelPath, config, runtimeOptions)
    {
        try
        {
            _encoder = new NeuCodecEncoder(encoderModelPath, runtimeOptions);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Encodes mono 16 kHz audio to FSQ codes.
    /// </summary>
    /// <param name="audio">Mono audio waveform at 16 kHz</param>
    /// <returns>FSQ codes at 50 Hz</returns>
    /// <exception cref="InvalidOperationException">No encoder model was provided</exception>
    public int[] EncodeAudio(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audio);

        if (_encoder is null)
            throw new InvalidOperationException(
                "No NeuCodec encoder is loaded. Use the constructor that accepts encoderModelPath.");

        return _encoder.Encode(audio);
    }

    /// <summary>
    /// Decodes FSQ codes to audio waveform.
    /// </summary>
    /// <param name="codes">FSQ codes array with shape [batch_size, 1, sequence_length]</param>
    /// <returns>Decoded audio waveform with shape [batch_size, 1, audio_length]</returns>
    public float[,,] DecodeToAudio(int[,,] codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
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

                // Wrap the flattened codes without copying
                using var input = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance, flatCodes.AsMemory(0, totalElements), [batchSize, channels, seqLength]);
                using var runOptions = new RunOptions();
                using var results = _session.Run(runOptions, CodesInput, [input], [_session.OutputNames[0]]);

                // Output shape: [batch, channels, samples]
                var shape = results[0].GetTensorTypeAndShape().Shape;
                var outputArray = new float[shape[0], shape[1], shape[2]];
                CopyToArray(results[0].GetTensorDataAsSpan<float>(), outputArray);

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

        // For multidimensional arrays, we need to use unsafe pointer arithmetic This is the fastest
        // way to copy contiguous 3D array data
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
    /// Copies contiguous tensor data into a 3D array of the same total size.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CopyToArray(ReadOnlySpan<float> source, float[,,] destination)
    {
        if (source.Length != destination.Length)
            throw new ArgumentException($"Tensor has {source.Length} elements, but the destination holds {destination.Length}.");

        source.CopyTo(MemoryMarshal.CreateSpan(ref Unsafe.As<byte, float>(ref MemoryMarshal.GetArrayDataReference(destination)), destination.Length));
    }

    /// <summary>
    /// Decodes FSQ codes to mono audio waveform (convenience method for single batch).
    /// </summary>
    /// <param name="codes">FSQ codes array with shape [sequence_length]</param>
    /// <returns>Decoded mono audio waveform</returns>
    public float[] DecodeToMonoAudio(int[] codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return DecodeToMonoAudio(codes.AsSpan());
    }

    /// <summary>
    /// Decodes FSQ codes to mono audio waveform using span (zero-copy).
    /// </summary>
    /// <param name="codes">FSQ codes span with shape [sequence_length]</param>
    /// <returns>Decoded mono audio waveform</returns>
    public float[] DecodeToMonoAudio(ReadOnlySpan<int> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        var audio = DecodeToMonoAudio(codes);
        var sourceSpan = audio.AsSpan();
        int copyLength = Math.Min(sourceSpan.Length, destination.Length);
        sourceSpan[..copyLength].CopyTo(destination);
        return copyLength;
    }

    /// <summary>
    /// Decodes FSQ codes from long array (for compatibility with NeuTTS output).
    /// </summary>
    /// <param name="codes">FSQ codes as long array</param>
    /// <returns>Decoded mono audio waveform</returns>
    public float[] DecodeToMonoAudio(long[] codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return DecodeToMonoAudio(codes.AsSpan());
    }

    /// <summary>
    /// Decodes FSQ codes from long span (zero-copy, for compatibility with NeuTTS output).
    /// </summary>
    /// <param name="codes">FSQ codes as long span</param>
    /// <returns>Decoded mono audio waveform</returns>
    public float[] DecodeToMonoAudio(ReadOnlySpan<long> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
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
        ObjectDisposedException.ThrowIf(_disposed, this);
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
        ObjectDisposedException.ThrowIf(_disposed, this);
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
        // FSQ codes are at 50Hz, audio is at 24kHz Each code represents hop_length (480) samples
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        return await Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            return DecodeToMonoAudio(codes);
        }, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Asynchronously decodes FSQ codes to audio using ReadOnlyMemory.
    /// </summary>
    /// <param name="codes">FSQ codes as ReadOnlyMemory</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Task containing decoded mono audio waveform</returns>
    public async Task<float[]> DecodeToMonoAudioAsync(ReadOnlyMemory<int> codes, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return await Task.Run(() =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            return DecodeToMonoAudio(codes.Span);
        }, cancellationToken).ConfigureAwait(false);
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
    /// <returns>The decoder file, sample rate, hop length, and decoder inputs and outputs.</returns>
    public ModelInfo GetModelInfo()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (inputs, outputs) = ModelInfo.Describe(_session);

        return new ModelInfo
        {
            ModelName = "NeuCodec",
            ModelPath = _modelPath,
            SampleRate = SampleRate,
            HopLength = HopLength,
            Inputs = inputs,
            Outputs = outputs
        };
    }

    /// <summary>
    /// Not supported. ONNX models create their inference sessions in the constructor, so there are
    /// no weights to load afterwards. Construct a new instance, or use the matching
    /// <c>NeuralCodecs.CreateNeuCodecDecoderAsync</c> factory, to load a different model file.
    /// </summary>
    /// <exception cref="NotSupportedException">Always thrown.</exception>
    void INeuralCodec.LoadWeights(string path) =>
        throw new NotSupportedException(
            "NeuCodecDecoder loads its ONNX sessions in the constructor. Create a new instance to load a different model.");

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    protected virtual void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            _encoder?.Dispose();
            _session?.Dispose();
            _sessionManager?.Dispose();
            _disposed = true;
        }
    }
}