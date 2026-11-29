using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Implements the NeMo Nano neural audio codec with external padding support. This codec uses
/// bypassed internal padding to enable dynamic input/output shapes.
///
/// Supported Variants:
/// - 0.6kbps @ 12.5fps: 4 codebooks, 1764 samples/frame (4032 tokens, for fine-tuning)
/// - 1.78kbps @ 12.5fps: 13 codebooks, 1764 samples/frame (2016 tokens, recommended)
/// - 1.89kbps @ 21.5fps: 8 codebooks, 1024 samples/frame (2016 tokens, best with Magpie TTS)
///
/// Common Features:
/// - Sample Rate: 22,050 Hz (all variants)
/// - Dynamic input/output shapes
/// - Finite Scalar Quantization (FSQ)
///
/// Pad audio to a multiple of samplesPerFrame before encoding.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public class NeMoNano : INeuralCodec<AudioCodes>
{
    private readonly NeMoNanoConfig _config;
    /// <summary>
    /// Gets the configuration the codec was created with.
    /// </summary>
    public NeMoNanoConfig Config => _config;

    /// <summary>
    /// Gets the sample rate in Hz of the audio the codec takes and returns.
    /// </summary>
    public int SampleRate => _config.SampleRate;

    /// <inheritdoc/>
    public int InputSampleRate => _config.SampleRate;

    /// <inheritdoc/>
    public int OutputSampleRate => _config.SampleRate;

    /// <inheritdoc/>
    public bool CanEncode => _sessions.Encoder is not null;

    private readonly int _samplesPerFrame;

    private readonly int _numCodebooks;

    private const string ENCODER_INPUT_AUDIO = "audio";

    private const string ENCODER_INPUT_AUDIO_LEN = "audio_len";
    private const string ENCODER_OUTPUT_TOKENS = "tokens";
    private const string ENCODER_OUTPUT_LEN = "tokens_len";

    private const string DECODER_INPUT_TOKENS = "tokens";
    private const string DECODER_INPUT_TOKENS_LEN = "tokens_len";
    private const string DECODER_OUTPUT_AUDIO = "audio";
    private const string DECODER_OUTPUT_AUDIO_LEN = "audio_len";

    private readonly CodecSessions _sessions;
    private readonly string? _encoderPath;
    private readonly string _decoderPath;
    private bool _disposed = false;

    /// <summary>
    /// Initializes a new instance of the NeMoNano codec with both encoder and decoder.
    /// </summary>
    /// <param name="encoderPath">Path to the NeMo Nano encoder ONNX model</param>
    /// <param name="decoderPath">Path to the NeMo Nano decoder ONNX model</param>
    /// <param name="config">
    /// Configuration for the specific variant. Null selects the variant that matches the model's
    /// codebook count.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to the
    /// config's <see cref="NeMoNanoConfig.Device"/>, which is CPU. Pass <see cref="OnnxRuntimeOptions.Cuda"/>
    /// to run on a GPU.
    /// </param>
    /// <exception cref="ArgumentNullException">A path is null.</exception>
    /// <exception cref="LoadException">
    /// A model file is missing, or <paramref name="config"/> has a different codebook count than the model.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="config"/> fails <see cref="NeMoNanoConfig.Validate"/>.</exception>
    public NeMoNano(string encoderPath, string decoderPath, NeMoNanoConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("NeMoNano", encoderPath ?? throw new ArgumentNullException(nameof(encoderPath)), decoderPath, runtimeOptions, config?.Device),
            encoderPath, decoderPath, config)
    {
    }

    /// <summary>
    /// Initializes a new instance of the NeMoNano codec with decoder only (for playback/decoding scenarios).
    /// </summary>
    /// <remarks>
    /// Pass a null config by name (<c>config: null</c>): a bare null second argument also matches
    /// the encoder and decoder constructor, and C# reports the call as ambiguous.
    /// </remarks>
    /// <param name="decoderPath">Path to the NeMo Nano decoder ONNX model</param>
    /// <param name="config">
    /// Configuration for the specific variant. Null selects the variant that matches the model's
    /// codebook count.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to the
    /// config's <see cref="NeMoNanoConfig.Device"/>, which is CPU. Pass <see cref="OnnxRuntimeOptions.Cuda"/>
    /// to run on a GPU.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="decoderPath"/> is null.</exception>
    /// <exception cref="LoadException">
    /// The decoder file is missing, or <paramref name="config"/> has a different codebook count than the model.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="config"/> fails <see cref="NeMoNanoConfig.Validate"/>.</exception>
    public NeMoNano(string decoderPath, NeMoNanoConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("NeMoNano", null, decoderPath, runtimeOptions, config?.Device), null, decoderPath, config)
    {
    }

    private NeMoNano(CodecSessions sessions, string? encoderPath, string decoderPath, NeMoNanoConfig? config)
    {
        _sessions = sessions;
        _encoderPath = encoderPath;
        _decoderPath = decoderPath;
        try
        {
            _config = ResolveConfig(config);
        }
        catch
        {
            sessions.Dispose();
            throw;
        }
        _samplesPerFrame = _config.SamplesPerFrame;
        _numCodebooks = _config.NumCodebooks;
    }

    /// <summary>
    /// Returns the configuration to use for the loaded sessions. Each variant has a different
    /// codebook count (4, 13 or 8), which the exports declare as a fixed dimension of the token
    /// tensor. A null <paramref name="config"/> selects the matching variant. An explicit config
    /// must agree with the model, because a mismatch also means the wrong frame size for padding.
    /// </summary>
    private NeMoNanoConfig ResolveConfig(NeMoNanoConfig? config)
    {
        int? decoderCodebooks = ReadCodebookCount(_sessions.Decoder.InputMetadata, DECODER_INPUT_TOKENS);
        int? encoderCodebooks = ReadCodebookCount(_sessions.Encoder?.OutputMetadata, ENCODER_OUTPUT_TOKENS);

        if (decoderCodebooks is int d && encoderCodebooks is int e && d != e)
            throw new LoadException(
                $"The encoder produces {e} codebooks but the decoder expects {d}. Use an encoder and decoder from the same variant.",
                "NeMoNano", _encoderPath ?? _decoderPath);

        int? modelCodebooks = decoderCodebooks ?? encoderCodebooks;

        if (config is null)
        {
            return modelCodebooks switch
            {
                null => NeMoNanoConfig.NeMoNano0_6Kbps,
                4 => NeMoNanoConfig.NeMoNano0_6Kbps,
                13 => NeMoNanoConfig.NeMoNano1_78Kbps,
                8 => NeMoNanoConfig.NeMoNano1_89Kbps,
                int n => throw new LoadException(
                    $"The model uses {n} codebooks, which matches no known NeMo Nano variant (4, 13 or 8). Pass a NeMoNanoConfig for it.",
                    "NeMoNano", _decoderPath)
            };
        }

        config.Validate();
        if (modelCodebooks is int m && m != config.NumCodebooks)
            throw new LoadException(
                $"The config has {config.NumCodebooks} codebooks but the model uses {m}. " +
                "Pass the config for this variant, or pass null to select it from the model.",
                "NeMoNano", _decoderPath);

        return config;
    }

    // Codebook count is dimension 1 of [batch, codebooks, frames]. Returns null when the tensor is
    // absent or that dimension is dynamic.
    private static int? ReadCodebookCount(IReadOnlyDictionary<string, NodeMetadata>? metadata, string name)
    {
        if (metadata is null || !metadata.TryGetValue(name, out var node))
            return null;
        var dims = node.Dimensions;
        return dims.Length == 3 && dims[1] > 0 ? dims[1] : null;
    }

    /// <summary>
    /// Creates a NeMo Nano codec instance for a specific variant.
    /// </summary>
    /// <param name="encoderPath">Path to encoder ONNX model</param>
    /// <param name="decoderPath">Path to decoder ONNX model</param>
    /// <param name="variant">Variant identifier (e.g., "0.6kbps", "1.78kbps", "1.89kbps")</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to the
    /// config's <see cref="NeMoNanoConfig.Device"/>, which is CPU. Pass <see cref="OnnxRuntimeOptions.Cuda"/>
    /// to run on a GPU.
    /// </param>
    /// <returns>Configured NeMo Nano codec instance</returns>
    internal static NeMoNano FromVariant(string encoderPath, string decoderPath, string variant, OnnxRuntimeOptions? runtimeOptions = null)
    {
        var config = NeMoNanoConfig.FromVariant(variant);
        return new NeMoNano(encoderPath, decoderPath, config, runtimeOptions);
    }

    /// <summary>
    /// Pads audio to complete frames, using multiples of <c>_samplesPerFrame</c>.
    /// The encoder requires external padding because its internal padding is bypassed.
    /// </summary>
    /// <param name="audio">Input audio samples</param>
    /// <returns>Tuple of (padded audio, original length, number of frames)</returns>
    /// <exception cref="ArgumentNullException"><paramref name="audio"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal (float[] paddedAudio, int originalLength, int numFrames) PadAudioToFrames(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Length == 0)
            throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        int originalLength = audio.Length;
        int numFrames = (originalLength + _samplesPerFrame - 1) / _samplesPerFrame;
        int paddedLength = numFrames * _samplesPerFrame;

        if (paddedLength == originalLength)
        {
            return (audio, originalLength, numFrames);
        }

        var paddedAudio = new float[paddedLength];
        Array.Copy(audio, paddedAudio, originalLength);

        return (paddedAudio, originalLength, numFrames);
    }

    private static readonly string[] EncoderOutputs = [ENCODER_OUTPUT_TOKENS, ENCODER_OUTPUT_LEN];
    private static readonly string[] DecoderOutputs = [DECODER_OUTPUT_AUDIO, DECODER_OUTPUT_AUDIO_LEN];

    #region OrtValue-based inference

    /// <summary>
    /// Encodes audio, padded to whole frames, to host codes shaped [codebooks, frames].
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <returns>The codes, owned by the caller, cut to the frame count the encoder reports.</returns>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    public AudioCodes Encode(ReadOnlyMemory<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var outputs = EncodeCore(audio, OrtMemoryInfo.DefaultInstance);
        var frames = (int)outputs[1].GetTensorDataAsSpan<long>()[0];
        return _sessions.ReadCodes(outputs[0], frames);
    }

    /// <summary>
    /// Decodes codes from <see cref="Encode(ReadOnlyMemory{float})"/>.
    /// </summary>
    /// <remarks>
    /// The result covers whole frames, so it includes the reconstruction of the padding that
    /// <see cref="Encode(ReadOnlyMemory{float})"/> added. Trim it to the original sample count, or use <see cref="Run"/>.
    /// </remarks>
    /// <param name="codes">Codes shaped [codebooks, frames].</param>
    /// <returns>The decoded audio at <see cref="SampleRate"/>.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="codes"/> has no frames or the wrong number of codebooks.</exception>
    public AudioResult Decode(AudioCodes codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _sessions.CheckCodes(codes, _numCodebooks, nameof(codes));

        // The decoder takes int32 tokens.
        var tokens = new int[codes.Data.Length];
        for (var i = 0; i < tokens.Length; i++)
            tokens[i] = checked((int)codes.Data[i]);

        using var tokensValue = OrtValue.CreateTensorValueFromMemory(tokens, [1, codes.Codebooks, codes.Frames]);
        using var tokensLenValue = OrtValue.CreateTensorValueFromMemory(new long[] { codes.Frames }, [1]);
        return new AudioResult(DecodeCore(tokensValue, tokensLenValue), SampleRate);
    }

    /// <summary>
    /// Encodes audio, padded to whole frames. On CUDA the tokens stay in device memory and can be
    /// passed straight to <see cref="DecodeOrt"/>.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <returns>
    /// Two values: tokens [batch, codebooks, frames] (int32) and token lengths [batch] (int64).
    /// The caller disposes them.
    /// </returns>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    public IDisposableReadOnlyCollection<OrtValue> EncodeOrt(ReadOnlyMemory<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return EncodeCore(audio, outputMemory: null);
    }

    /// <summary>
    /// Decodes the tokens and token lengths produced by <see cref="EncodeOrt"/>, in host or device memory.
    /// </summary>
    /// <remarks>
    /// The result covers whole frames, so it includes the reconstruction of the padding that
    /// <see cref="EncodeOrt"/> added. Trim it to the original sample count, or use <see cref="Run"/>.
    /// </remarks>
    /// <param name="codes">The two values <see cref="EncodeOrt"/> returned: tokens, then token lengths. They are not disposed.</param>
    /// <returns>Reconstructed audio waveform</returns>
    /// <exception cref="ArgumentException">
    /// <paramref name="codes"/> is null, does not hold two values, or the tokens are not shaped [batch, codebooks, frames].
    /// </exception>
    public float[] DecodeOrt(IReadOnlyCollection<OrtValue> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (codes == null || codes.Count != 2)
            throw new ArgumentException(
                $"NeMoNano decodes the tokens and token lengths that EncodeOrt returns, got {codes?.Count ?? 0} values.", nameof(codes));

        var values = codes as IReadOnlyList<OrtValue> ?? [.. codes];
        ValidateTokenShape(values[0].GetTensorTypeAndShape().Shape, nameof(codes));
        return DecodeCore(values[0], values[1]);
    }

    /// <inheritdoc/>
    /// <remarks>The result is trimmed to the length of the input.</remarks>
    public AudioResult Run(ReadOnlyMemory<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var codes = EncodeCore(audio, outputMemory: null);
        var decoded = DecodeCore(codes[0], codes[1]);

        // The encoder input was padded to whole frames, drop the reconstruction of that padding.
        return new AudioResult(decoded.Length > audio.Length ? decoded[..audio.Length] : decoded, SampleRate);
    }

    /// <summary>
    /// Pads and encodes audio, allocating outputs in <paramref name="outputMemory"/> or on the session's device.
    /// </summary>
    private IDisposableReadOnlyCollection<OrtValue> EncodeCore(ReadOnlyMemory<float> audio, OrtMemoryInfo? outputMemory)
    {
        if (audio.IsEmpty)
            throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        var encoder = _sessions.RequireEncoder();

        var paddedAudio = PadToFrames(audio);

        // audio: [batch=1, samples], audio_len: [batch=1]
        using var audioValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, paddedAudio, [1, paddedAudio.Length]);
        using var audioLenValue = OrtValue.CreateTensorValueFromMemory(new long[] { paddedAudio.Length }, [1]);

        // tokens: [batch, codebooks, frames] int32, tokens_len: [batch] int64
        return IoBindingUtils.Run(
            encoder,
            [new(ENCODER_INPUT_AUDIO, audioValue), new(ENCODER_INPUT_AUDIO_LEN, audioLenValue)],
            EncoderOutputs,
            outputMemory);
    }

    private Memory<float> PadToFrames(ReadOnlyMemory<float> audio)
    {
        int numFrames = (audio.Length + _samplesPerFrame - 1) / _samplesPerFrame;
        int paddedLength = numFrames * _samplesPerFrame;
        if (paddedLength == audio.Length)
            return CodecSessions.AsInput(audio);

        var padded = new float[paddedLength];
        audio.Span.CopyTo(padded);
        return padded;
    }

    /// <summary>
    /// Runs the decoder and returns the first batch row, cut to its reported length.
    /// </summary>
    private float[] DecodeCore(OrtValue tokens, OrtValue tokensLength)
    {
        // audio: [batch, samples] float32, audio_len: [batch] int64
        using var outputs = IoBindingUtils.Run(
            _sessions.Decoder,
            [new(DECODER_INPUT_TOKENS, tokens), new(DECODER_INPUT_TOKENS_LEN, tokensLength)],
            DecoderOutputs,
            OrtMemoryInfo.DefaultInstance);

        var samples = outputs[0].GetTensorDataAsSpan<float>();
        int audioLength = (int)outputs[1].GetTensorDataAsSpan<long>()[0];

        // Batch 0 occupies the first row of [batch, samples].
        return samples[..Math.Min(audioLength, samples.Length)].ToArray();
    }

    private void ValidateTokenShape(ReadOnlySpan<long> dimensions, string paramName)
    {
        if (dimensions.Length != 3 || dimensions[1] != _numCodebooks)
            throw new ArgumentException(
                $"Expected tokens shaped [batch, {_numCodebooks}, frames] but got [{string.Join(", ", dimensions.ToArray())}].",
                paramName);
    }

    #endregion OrtValue-based inference

    #region Tensor-based inference

    /// <summary>
    /// Encodes audio to discrete tokens using the NeMo Nano encoder. Audio will be automatically
    /// padded to complete frames. Use <see cref="EncodeOrt"/> to keep the tokens in device memory.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>
    /// Tuple containing tokens tensor [batch, codebooks, frames] and frame count. The tensor owns
    /// its data.
    /// </returns>
    /// <exception cref="ArgumentNullException"><paramref name="audio"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal (Tensor<int> tokens, int frameCount) EncodeAudio(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audio);
        using var outputs = EncodeCore(audio, OrtMemoryInfo.DefaultInstance);

        var tokensTensor = outputs[0].ToDenseTensor<int>();
        int frameCount = (int)outputs[1].GetTensorDataAsSpan<long>()[0];

        return (tokensTensor, frameCount);
    }

    /// <summary>
    /// Decodes discrete tokens back to audio using the NeMo Nano decoder.
    /// </summary>
    /// <remarks>
    /// The result covers whole frames. Audio encoded with <see cref="EncodeAudio"/> was padded to a
    /// frame multiple, so trim the result to the original sample count, or use <see cref="Run"/>.
    /// </remarks>
    /// <param name="tokens">Discrete tokens tensor [1, codebooks, frames]</param>
    /// <param name="frameCount">Number of frames to decode, from 1 to the tensor's frame count.</param>
    /// <returns>Reconstructed audio waveform</returns>
    /// <exception cref="ArgumentNullException"><paramref name="tokens"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="tokens"/> is not shaped [1, codebooks, frames].</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="frameCount"/> is outside 1 to the tensor's frame count.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal float[] DecodeAudio(Tensor<int> tokens, int frameCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(tokens);
        ValidateTokenShape([.. tokens.Dimensions.ToArray().Select(d => (long)d)], nameof(tokens));

        // tokens_len has one entry, so it describes a single sequence.
        if (tokens.Dimensions[0] != 1)
            throw new ArgumentException($"DecodeAudio takes one sequence, got a batch of {tokens.Dimensions[0]}.", nameof(tokens));
        var frames = tokens.Dimensions[2];
        if (frameCount < 1 || frameCount > frames)
            throw new ArgumentOutOfRangeException(nameof(frameCount), frameCount, $"frameCount must be between 1 and the token frame count ({frames}).");

        // tokens: [batch, codebooks, frames], tokens_len: [batch=1]
        using var tokensValue = OrtValueUtils.CreateFromTensor(tokens);
        using var tokensLenValue = OrtValue.CreateTensorValueFromMemory(new long[] { frameCount }, [1]);
        return DecodeCore(tokensValue, tokensLenValue);
    }

    #endregion Tensor-based inference

    /// <summary>
    /// Gets the ONNX metadata of the loaded models, keyed "encoder" (when loaded) and "decoder".
    /// </summary>
    public IReadOnlyDictionary<string, OnnxSessionManager.ModelMetadataInfo> GetModelMetadata()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _sessions.GetMetadata();
    }

    /// <summary>
    /// Disposes of the ONNX Runtime sessions and resources.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Disposes of the ONNX Runtime sessions and resources.
    /// </summary>
    protected virtual void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            _sessions.Dispose();
            _disposed = true;
        }
    }
}
