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

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The NeuCodec FSQ codec on ONNX Runtime. It decodes one codebook of 50 Hz codes to 24 kHz audio,
/// and with an encoder model it also encodes 16 kHz audio to codes.
/// </summary>
/// <remarks>
/// <para>
/// The encoder takes <see cref="NeuCodecEncoder.SampleRate"/> (16 kHz) audio and the decoder produces
/// <see cref="SampleRate"/> (24 kHz) audio, so <see cref="Run"/> returns audio at a different rate than
/// its input.
/// </para>
/// <para>
/// Unlike the other codecs there is no <c>EncodeOrt</c> or <c>DecodeOrt</c>. The encoder computes
/// its input features on the host, the codes are one small int32 sequence, and the default int8
/// decoder runs on CPU, so device-resident values would save no copies worth having.
/// </para>
/// <para>
/// Thread safety: an instance is safe for concurrent use. Calls share the inference sessions and
/// keep their inputs and outputs per call. <see cref="Dispose()"/> waits for running calls, and calls
/// that start afterwards throw <see cref="ObjectDisposedException"/>.
/// </para>
/// </remarks>
public class NeuCodec : INeuralCodec<AudioCodes>
{
    private static readonly string[] CodesInput = ["codes"];

    // ORT runs 1-D convs on CUDA as [N,C,L,1] unless this is set, which can
    // take seconds per run on the decoder's ISTFT ConvTranspose
    private static readonly Dictionary<string, string> DecoderCudaOptions = new() { ["cudnn_conv1d_pad_to_nc1d"] = "1" };
    private readonly InferenceSession _session;
    private readonly OnnxSessionManager _sessionManager;
    private readonly NeuCodecConfig _config;
    private readonly string _modelPath;
    private readonly NeuCodecEncoder? _encoder;
    private readonly LifetimeGuard _lifetime = new(typeof(NeuCodec));

    /// <summary>
    /// Sample rate of the decoded audio, in Hz.
    /// </summary>
    public const int SampleRate = 24000;

    /// <summary>
    /// Audio samples per speech code (20 ms at 24 kHz).
    /// </summary>
    public const int HopLength = 480;

    /// <summary>
    /// Gets the configuration the codec was created with.
    /// </summary>
    public NeuCodecConfig Config => _config;

    /// <inheritdoc/>
    public int InputSampleRate => NeuCodecEncoder.SampleRate;

    /// <inheritdoc/>
    public int OutputSampleRate => SampleRate;

    /// <inheritdoc/>
    public bool CanEncode => _encoder is not null;

    /// <summary>
    /// Initializes the NeuCodec ONNX decoder.
    /// </summary>
    /// <param name="modelPath">Path to the NeuCodec ONNX model file</param>
    /// <param name="config">
    /// Model configuration (null for defaults). Decoding rejects codes outside <see
    /// cref="NeuCodecConfig.MinCode"/>..<see cref="NeuCodecConfig.MaxCode"/>.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The decoder defaults to CPU, where the int8 export
    /// is fastest (RTF 0.016, against 0.024 on an RTX 3090, because ORT has no CUDA kernels for its
    /// quantized ops). The fp32 export is faster on CUDA (RTF 0.005, against 0.024 on CPU). On CUDA
    /// the provider option <c>cudnn_conv1d_pad_to_nc1d</c> defaults to 1.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="modelPath"/> is null or empty.</exception>
    /// <exception cref="LoadException">
    /// The model cannot be loaded, or <paramref name="config"/> does not match the decoder (see <see
    /// cref="NeuCodecConfig.Validate"/>).
    /// </exception>
    public NeuCodec(string modelPath, NeuCodecConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!File.Exists(modelPath))
            throw new LoadException($"Model file not found: {modelPath}", "NeuCodec-Decoder", modelPath);

        _modelPath = modelPath;
        _config = config ?? new NeuCodecConfig();
        try
        {
            _config.Validate();
        }
        catch (ConfigurationException ex)
        {
            throw new LoadException(ex.Message, ex, "NeuCodec-Decoder", modelPath);
        }

        try
        {
            _sessionManager = new OnnxSessionManager(runtimeOptions, new OnnxRuntimeOptions
            {
                IntraOpNumThreads = Environment.ProcessorCount,
                InterOpNumThreads = 1,
                // A named execution provider receives ProviderOptions too and would not know the CUDA key.
                ProviderOptions = string.IsNullOrEmpty(runtimeOptions?.ExecutionProviderName) ? DecoderCudaOptions : null
            });

            _session = _sessionManager.CreateSession(modelPath);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load NeuCodec decoder: {ex.Message}", ex, "NeuCodec-Decoder", modelPath);
        }
    }

    /// <summary>
    /// Initializes the encoder and decoder models, which enables <see cref="Encode"/>.
    /// </summary>
    /// <param name="encoderPath">Path to the NeuCodec ONNX encoder</param>
    /// <param name="decoderPath">Path to the NeuCodec ONNX decoder</param>
    /// <param name="config">Model configuration (null for defaults).</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings for the encoder, and for the decoder when <paramref
    /// name="decoderRuntimeOptions"/> is null. Unset values use each model's defaults. Both default to CPU.
    /// </param>
    /// <param name="decoderRuntimeOptions">
    /// ONNX Runtime settings for the decoder only, such as CPU for the int8 decoder while the encoder
    /// runs on CUDA. Null uses <paramref name="runtimeOptions"/>.
    /// </param>
    public NeuCodec(
        string encoderPath, string decoderPath, NeuCodecConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null,
        OnnxRuntimeOptions? decoderRuntimeOptions = null)
        : this(decoderPath, config, decoderRuntimeOptions ?? runtimeOptions)
    {
        try
        {
            _encoder = new NeuCodecEncoder(encoderPath, runtimeOptions);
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
    /// <exception cref="CodecException">No encoder model was provided</exception>
    internal int[] EncodeAudio(float[] audio)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(audio);
        return RequireEncoder().Encode(audio);
    }

    private NeuCodecEncoder RequireEncoder() => _encoder ?? throw new CodecException(
        "No NeuCodec encoder is loaded. Use the constructor that accepts encoderPath.",
        "NeuCodec", CodecOperation.Encoding);

    /// <summary>
    /// Encodes mono 16 kHz audio to one codebook of 50 Hz FSQ codes.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="InputSampleRate"/>.</param>
    /// <returns>Codes shaped [1, frames].</returns>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is shorter than <see cref="NeuCodecEncoder.MinSamples"/>.</exception>
    /// <exception cref="CodecException">No encoder model was provided, or the encoder failed.</exception>
    public AudioCodes Encode(ReadOnlyMemory<float> audio)
    {
        using var lifetime = _lifetime.Enter();
        var codes = RequireEncoder().Encode(audio.Span);
        var data = new long[codes.Length];
        for (var i = 0; i < codes.Length; i++)
            data[i] = codes[i];
        return new AudioCodes(data, 1, codes.Length);
    }

    /// <summary>
    /// Decodes one codebook of FSQ codes to 24 kHz audio.
    /// </summary>
    /// <param name="codes">Codes shaped [1, frames].</param>
    /// <returns>
    /// Audio at <see cref="OutputSampleRate"/>, <see cref="CalculateActualAudioLength"/> samples long.
    /// </returns>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="codes"/> has more than one codebook or no frames.</exception>
    /// <exception cref="ArgumentOutOfRangeException">
    /// A code is outside <see cref="NeuCodecConfig.MinCode"/>..<see cref="NeuCodecConfig.MaxCode"/>.
    /// </exception>
    public AudioResult Decode(AudioCodes codes)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Codebooks != 1)
            throw new ArgumentException($"NeuCodec decodes one codebook, got {codes.Codebooks}.", nameof(codes));
        if (codes.Frames == 0)
            throw new ArgumentException("Codes must hold at least one frame.", nameof(codes));

        return new AudioResult(DecodeToMonoAudio(codes.GetCodebook(0)), SampleRate);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The input is at 16 kHz and the result at 24 kHz. The decoder returns one hop fewer than the
    /// code count (see <see cref="CalculateActualAudioLength"/>), so the result is up to 20 ms shorter
    /// than the input.
    /// </remarks>
    public AudioResult Run(ReadOnlyMemory<float> audio) => Decode(Encode(audio));

    /// <summary>
    /// Decodes FSQ codes to audio waveform in one decoder run.
    /// </summary>
    /// <remarks>
    /// Rows of one run are not independent on every export. The decoder attends over its whole
    /// input with no padding mask, so padded rows decode differently, and the int8 export quantizes
    /// activations with one scale for the whole batch, so each row depends on the others (up to
    /// 0.08 per sample). <see cref="DecodeBatch(List{int[]})"/> decodes each sequence on its own.
    /// </remarks>
    /// <param name="codes">FSQ codes array with shape [batch_size, 1, sequence_length]</param>
    /// <param name="cancellationToken">Stops the decoder run when canceled.</param>
    /// <returns>Decoded audio waveform with shape [batch_size, 1, audio_length]</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// A code is outside <see cref="NeuCodecConfig.MinCode"/>..<see cref="NeuCodecConfig.MaxCode"/>.
    /// </exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was canceled.</exception>
    internal float[,,] DecodeToAudio(int[,,] codes, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(codes);

        if (codes.GetLength(1) != 1)
            throw new ArgumentException("Codes must have shape [batch_size, 1, sequence_length]", nameof(codes));

        var allCodes = MemoryMarshal.CreateReadOnlySpan(
            ref Unsafe.As<byte, int>(ref MemoryMarshal.GetArrayDataReference(codes)), codes.Length);
        var invalid = _config.IndexOfInvalidCode(allCodes);
        if (invalid >= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(codes), allCodes[invalid],
                $"Code at flat index {invalid} is outside the FSQ range {_config.MinCode} to {_config.MaxCode}.");
        }

        try
        {
            int batchSize = codes.GetLength(0);
            int channels = codes.GetLength(1);
            int seqLength = codes.GetLength(2);
            int totalElements = batchSize * channels * seqLength;

            var flatCodes = ArrayPool<int>.Shared.Rent(totalElements);

            try
            {
                FlattenCodesOptimized(codes, flatCodes.AsSpan(0, totalElements));

                using var input = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance, flatCodes.AsMemory(0, totalElements), [batchSize, channels, seqLength]);
                using var runOptions = new RunOptions();
                using var registration = cancellationToken.CanBeCanceled
                    ? cancellationToken.Register(static state => ((RunOptions)state!).Terminate = true, runOptions)
                    : default;
                cancellationToken.ThrowIfCancellationRequested();
                using var results = _session.Run(runOptions, CodesInput, [input], [_session.OutputNames[0]]);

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
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex) when (cancellationToken.IsCancellationRequested)
        {
            // RunOptions.Terminate makes ORT throw an OrtException.
            throw new OperationCanceledException("Decoding was canceled.", ex, cancellationToken);
        }
        catch (Exception ex) when (ex is not CodecException and not ObjectDisposedException)
        {
            throw new CodecException($"Failed to decode audio: {ex.Message}", "NeuCodec", CodecOperation.Decoding, innerException: ex);
        }
    }

    /// <summary>
    /// Flattens 3D codes array using unsafe operations and direct memory access
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FlattenCodesOptimized(int[,,] codes, Span<int> destination)
    {
        int batchSize = codes.GetLength(0);
        int channels = codes.GetLength(1);
        int seqLength = codes.GetLength(2);
        int totalElements = batchSize * channels * seqLength;

        unsafe
        {
            fixed (int* pSource = codes)
            {
                fixed (int* pDest = destination)
                {
                    Buffer.MemoryCopy(pSource, pDest,
                        totalElements * sizeof(int),
                        totalElements * sizeof(int));
                }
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
    internal float[] DecodeToMonoAudio(int[] codes)
    {
        using var lifetime = _lifetime.Enter();
        return DecodeToMonoAudio(codes.AsSpan());
    }

    /// <summary>
    /// Decodes FSQ codes to mono audio waveform using a span.
    /// </summary>
    /// <param name="codes">FSQ codes span with shape [sequence_length]</param>
    /// <returns>Decoded mono audio waveform</returns>
    /// <exception cref="ArgumentException"><paramref name="codes"/> is empty.</exception>
    internal float[] DecodeToMonoAudio(ReadOnlySpan<int> codes)
    {
        using var lifetime = _lifetime.Enter();
        return DecodeMonoCore(codes, CancellationToken.None);
    }

    private float[] DecodeMonoCore(ReadOnlySpan<int> codes, CancellationToken cancellationToken)
    {
        if (codes.IsEmpty)
            throw new ArgumentException("Codes must hold at least one code.", nameof(codes));

        int seqLength = codes.Length;
        var reshapedCodes = new int[1, 1, seqLength];

        var destSpan = MemoryMarshal.CreateSpan(
            ref reshapedCodes[0, 0, 0],
            seqLength);
        codes.CopyTo(destSpan);

        var audioArray = DecodeToAudio(reshapedCodes, cancellationToken);

        int audioLength = audioArray.GetLength(2);
        var monoAudio = new float[audioLength];

        Buffer.BlockCopy(audioArray, 0, monoAudio, 0, audioLength * sizeof(float));

        return monoAudio;
    }

    /// <summary>
    /// Decodes FSQ codes to mono audio waveform and writes to provided destination span.
    /// </summary>
    /// <param name="codes">FSQ codes span</param>
    /// <param name="destination">Destination span for audio output</param>
    /// <returns>Number of samples written</returns>
    internal int DecodeToMonoAudio(ReadOnlySpan<int> codes, Span<float> destination)
    {
        using var lifetime = _lifetime.Enter();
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
    internal float[] DecodeToMonoAudio(long[] codes)
    {
        using var lifetime = _lifetime.Enter();
        return DecodeToMonoAudio(codes.AsSpan());
    }

    /// <summary>
    /// Decodes FSQ codes from a long span for compatibility with NeuTTS output.
    /// </summary>
    /// <param name="codes">FSQ codes as long span</param>
    /// <returns>Decoded mono audio waveform</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// A code is outside <see cref="NeuCodecConfig.MinCode"/>..<see cref="NeuCodecConfig.MaxCode"/>.
    /// </exception>
    internal float[] DecodeToMonoAudio(ReadOnlySpan<long> codes)
    {
        using var lifetime = _lifetime.Enter();

        // Check the range before narrowing, so a value such as 2^32 + 5 cannot wrap into range.
        var invalid = _config.IndexOfInvalidCode(codes);
        if (invalid >= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(codes), codes[invalid],
                $"Code at index {invalid} is outside the FSQ range {_config.MinCode} to {_config.MaxCode}.");
        }

        int length = codes.Length;
        var intCodes = ArrayPool<int>.Shared.Rent(length);

        try
        {
            var intCodesSpan = intCodes.AsSpan(0, length);
            for (int i = 0; i < length; i++)
                intCodesSpan[i] = (int)codes[i];

            return DecodeToMonoAudio(intCodesSpan);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(intCodes);
        }
    }

    /// <summary>
    /// Decodes several sequences of FSQ codes. Each result equals <see cref="DecodeToMonoAudio(int[])"/>
    /// of the same sequence.
    /// </summary>
    /// <remarks>
    /// Each sequence is decoded in its own run, because sharing a run changes the audio: the
    /// decoder attends over its whole input with no padding mask (padding 60 codes to 120 changes
    /// them by about 60% RMS), and the int8 export quantizes activations with one scale for the
    /// whole batch (rows of equal length still differ by up to 0.08 per sample). The decoder runs on
    /// CPU by default, where one batched run is not much faster than separate runs.
    /// </remarks>
    /// <param name="batchCodes">FSQ code sequences</param>
    /// <returns>Decoded audio waveforms, in input order</returns>
    internal List<float[]> DecodeBatch(List<int[]> batchCodes)
    {
        using var lifetime = _lifetime.Enter();
        if (batchCodes == null || batchCodes.Count == 0)
            throw new ArgumentException("Batch codes cannot be null or empty", nameof(batchCodes));

        return DecodeBatchCore(batchCodes.ToArray(), nameof(batchCodes));
    }

    /// <summary>
    /// Decodes several sequences of FSQ codes. Each result equals <see cref="DecodeToMonoAudio(int[])"/>
    /// of the same sequence, see <see cref="DecodeBatch(List{int[]})"/>.
    /// </summary>
    /// <param name="batchCodes">FSQ code sequences</param>
    /// <returns>Decoded audio waveforms, in input order</returns>
    internal List<float[]> DecodeBatch(ReadOnlySpan<int[]> batchCodes)
    {
        using var lifetime = _lifetime.Enter();
        if (batchCodes.IsEmpty)
            throw new ArgumentException("Batch codes cannot be empty", nameof(batchCodes));

        return DecodeBatchCore(batchCodes.ToArray(), nameof(batchCodes));
    }

    private List<float[]> DecodeBatchCore(int[][] batchCodes, string paramName)
    {
        for (var b = 0; b < batchCodes.Length; b++)
        {
            if (batchCodes[b] is null)
                throw new ArgumentException($"Sequence {b} is null.", paramName);
        }

        var results = new List<float[]>(batchCodes.Length);
        foreach (var codes in batchCodes)
            results.Add(DecodeToMonoAudio(codes.AsSpan()));
        return results;
    }

    /// <summary>
    /// Returns the number of samples the published NeuCodec ONNX decoders (fp32 and int8) produce
    /// for <paramref name="codeLength"/> codes: (codes - 1) * <see cref="HopLength"/>, and none
    /// for a single code.
    /// </summary>
    /// <param name="codeLength">Number of FSQ codes</param>
    /// <returns>Audio length in samples</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int CalculateActualAudioLength(int codeLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(codeLength);
        // Codes are 50 Hz and audio is 24 kHz, so each code spans HopLength (480) samples, but the
        // exported decoders return one hop fewer than the code count (checked with ORT for 1 to 50 codes).
        return Math.Max(codeLength - 1, 0) * HopLength;
    }

    /// <summary>
    /// Decodes FSQ codes to audio on a thread pool thread.
    /// </summary>
    /// <param name="codes">FSQ codes array</param>
    /// <param name="cancellationToken">Cancels the wait for a thread and stops a running decoder run.</param>
    /// <returns>Task containing decoded mono audio waveform</returns>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was canceled.</exception>
    internal Task<float[]> DecodeToMonoAudioAsync(int[] codes, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codes);
        return DecodeToMonoAudioAsync(codes.AsMemory(), cancellationToken);
    }

    /// <summary>
    /// Decodes FSQ codes to audio on a thread pool thread.
    /// </summary>
    /// <param name="codes">FSQ codes as ReadOnlyMemory</param>
    /// <param name="cancellationToken">Cancels the wait for a thread and stops a running decoder run.</param>
    /// <returns>Task containing decoded mono audio waveform</returns>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was canceled.</exception>
    internal async Task<float[]> DecodeToMonoAudioAsync(ReadOnlyMemory<int> codes, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        return await Task.Run(() => DecodeMonoCore(codes.Span, cancellationToken), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Returns whether <paramref name="codes"/> is non-empty and every code is in the full FSQ
    /// range, 0 to 65535. An instance checks its own <see cref="NeuCodecConfig.MinCode"/> and
    /// <see cref="NeuCodecConfig.MaxCode"/> when decoding. See <see cref="NeuCodecConfig.ValidateCodes(ReadOnlySpan{int})"/>.
    /// </summary>
    /// <param name="codes">Codes to validate</param>
    /// <returns>True if valid, false otherwise</returns>
    internal static bool ValidateFSQCodes(ReadOnlySpan<int> codes) => FullRange.ValidateCodes(codes);

    /// <inheritdoc cref="ValidateFSQCodes(ReadOnlySpan{int})"/>
    internal static bool ValidateFSQCodes(int[] codes) => codes is not null && FullRange.ValidateCodes(codes.AsSpan());

    private static readonly NeuCodecConfig FullRange = new();

    /// <summary>
    /// Gets information about the loaded model.
    /// </summary>
    /// <returns>The decoder file, sample rate, hop length, and decoder inputs and outputs.</returns>
    public ModelInfo GetModelInfo()
    {
        using var lifetime = _lifetime.Enter();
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
    /// Releases the decoder session and the encoder, if one was loaded.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Releases the managed resources when <paramref name="disposing"/> is true.
    /// </summary>
    /// <param name="disposing">True when called from <see cref="Dispose()"/>.</param>
    protected virtual void Dispose(bool disposing)
    {
        if (disposing && _lifetime.TryDispose())
        {
            _encoder?.Dispose();
            _session?.Dispose();
            _sessionManager?.Dispose();
        }
    }
}