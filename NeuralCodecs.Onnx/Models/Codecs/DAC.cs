using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Implements the Descript Audio Codec (DAC) neural audio codec.
/// </summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use. Calls share the inference sessions and
/// create their own I/O bindings. <see cref="Dispose()"/> waits for running calls, and calls
/// that start afterwards throw <see cref="ObjectDisposedException"/>.
/// </remarks>
public partial class DAC : INeuralCodec<AudioCodes>
{
    private readonly DACConfig _config;
    /// <summary>
    /// Gets the configuration the codec was created with.
    /// </summary>
    public DACConfig Config => _config;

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

    private const string ENCODER_INPUT_NAME = "input_values";

    private const string ENCODER_OUTPUT_NAME = "audio_codes";
    private const string DECODER_INPUT_NAME = "audio_codes";
    private const string DECODER_OUTPUT_NAME = "audio_values";

    private readonly CodecSessions _sessions;
    private readonly LifetimeGuard _lifetime = new(typeof(DAC));

    /// <summary>
    /// Initializes a new instance of the DAC codec with both encoder and decoder.
    /// </summary>
    /// <param name="encoderPath">Path to the DAC encoder ONNX model</param>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="config">
    /// The export's settings. Null reads the config.json next to the decoder or in its parent
    /// folder, and without one picks the preset for the decoder's codebook count.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to CPU.
    /// Pass <see cref="OnnxRuntimeOptions.Cuda"/> to run on a GPU.
    /// </param>
    /// <exception cref="ArgumentNullException">A path is null.</exception>
    /// <exception cref="LoadException">
    /// A model file is missing or cannot be loaded, or the config does not match the model.
    /// </exception>
    public DAC(string encoderPath, string decoderPath, DACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("DAC", encoderPath ?? throw new ArgumentNullException(nameof(encoderPath)), decoderPath, runtimeOptions), decoderPath, config)
    {
    }

    /// <summary>
    /// Initializes a decoder-only DAC instance for inference.
    /// </summary>
    /// <remarks>
    /// Pass a null config by name (<c>config: null</c>): a bare null second argument also matches
    /// the encoder and decoder constructor, and C# reports the call as ambiguous.
    /// </remarks>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="config">
    /// The export's settings. Null reads the config.json next to the decoder or in its parent
    /// folder, and without one picks the preset for the decoder's codebook count.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to CPU.
    /// Pass <see cref="OnnxRuntimeOptions.Cuda"/> to run on a GPU.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="decoderPath"/> is null.</exception>
    /// <exception cref="LoadException">
    /// The model file is missing or cannot be loaded, or the config does not match the model.
    /// </exception>
    public DAC(string decoderPath, DACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("DAC", null, decoderPath, runtimeOptions), decoderPath, config)
    {
    }

    private DAC(CodecSessions sessions, string decoderPath, DACConfig? config)
    {
        _sessions = sessions;
        try
        {
            _config = DACConfig.Resolve(
                config, decoderPath, sessions.ReadCodebookCount(DECODER_INPUT_NAME, ENCODER_OUTPUT_NAME, decoderPath));
        }
        catch
        {
            sessions.Dispose();
            throw;
        }
    }

    #region OrtValue-based inference

    private static readonly string[] EncoderOutputs = [ENCODER_OUTPUT_NAME];
    private static readonly string[] DecoderOutputs = [DECODER_OUTPUT_NAME];

    /// <summary>
    /// Encodes audio to host codes shaped [codebooks, frames].
    /// </summary>
    /// <remarks>
    /// The audio is zero-padded to a whole number of <see cref="DACConfig.HopLength"/> frames, as
    /// upstream DAC does, so a partial last frame is encoded instead of dropped.
    /// </remarks>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <returns>The codes, owned by the caller.</returns>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    public AudioCodes Encode(ReadOnlyMemory<float> audio)
    {
        using var lifetime = _lifetime.Enter();
        using var codes = EncodeCore(audio, _sessions.CpuMemory);
        return _sessions.ReadCodes(codes[0]);
    }

    /// <summary>
    /// Decodes codes from <see cref="Encode(ReadOnlyMemory{float})"/>.
    /// </summary>
    /// <param name="codes">Codes shaped [codebooks, frames].</param>
    /// <returns>
    /// The decoded audio at <see cref="SampleRate"/>, <see cref="DACConfig.DecodedLength"/> samples
    /// long. That is 8 samples fewer than frames * <see cref="DACConfig.HopLength"/> for the 16 and
    /// 24 kHz exports.
    /// </returns>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="codes"/> has no frames.</exception>
    public AudioResult Decode(AudioCodes codes)
    {
        using var lifetime = _lifetime.Enter();
        _sessions.CheckCodes(codes, null, nameof(codes));
        using var input = CodecSessions.CreateCodesValue(codes);
        return new AudioResult(DecodeOrt([input]), SampleRate);
    }

    /// <summary>
    /// Encodes audio and keeps the codes in the session's output memory: on CUDA they stay in
    /// device memory and can be passed directly to <see cref="DecodeOrt"/>.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <returns>
    /// One OrtValue with codes of shape [batch, codebooks, frames]. The caller disposes it.
    /// </returns>
    /// <exception cref="CodecException">Thrown when the encoder is not initialized</exception>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IDisposableReadOnlyCollection<OrtValue> EncodeOrt(ReadOnlyMemory<float> audio)
    {
        using var lifetime = _lifetime.Enter();
        return EncodeCore(audio, outputMemory: null);
    }

    /// <summary>
    /// Decodes codes produced by <see cref="EncodeOrt"/>, in host or device memory.
    /// </summary>
    /// <param name="codes">One OrtValue with codes of shape [batch, codebooks, frames]. It is not disposed.</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="ArgumentException"><paramref name="codes"/> is null or does not hold exactly one value.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeOrt(IReadOnlyCollection<OrtValue> codes)
    {
        using var lifetime = _lifetime.Enter();
        if (codes == null || codes.Count != 1)
            throw new ArgumentException($"DAC decodes exactly one code tensor, got {codes?.Count ?? 0}.", nameof(codes));

        using var outputs = IoBindingUtils.Run(
            _sessions.Decoder, [new(DECODER_INPUT_NAME, codes.First())], DecoderOutputs, _sessions.CpuMemory);
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The result has the length of the input. It is trimmed as upstream does, and when the decoder
    /// output is shorter (up to 8 samples for input within 8 samples of a whole frame, see
    /// <see cref="DACConfig.DecodedLength"/>) the missing tail is zero.
    /// </remarks>
    public AudioResult Run(ReadOnlyMemory<float> audio)
    {
        using var lifetime = _lifetime.Enter();
        using var codes = EncodeCore(audio, outputMemory: null);
        var decoded = DecodeOrt(codes);
        if (decoded.Length != audio.Length)
            Array.Resize(ref decoded, audio.Length);
        return new AudioResult(decoded, SampleRate);
    }

    /// <summary>
    /// Runs the encoder, allocating outputs in <paramref name="outputMemory"/> or on the session's device.
    /// </summary>
    private IDisposableReadOnlyCollection<OrtValue> EncodeCore(ReadOnlyMemory<float> audio, OrtMemoryInfo? outputMemory)
    {
        if (audio.IsEmpty)
            throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        var encoder = _sessions.RequireEncoder();

        var padded = PadToFrames(audio);
        using var input = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, padded, [1, 1, padded.Length]);
        return IoBindingUtils.Run(encoder, [new(ENCODER_INPUT_NAME, input)], EncoderOutputs, outputMemory);
    }

    /// <summary>
    /// Zero-pads audio to a whole number of frames, as upstream DAC's preprocess does. The exports
    /// do not pad: they drop a partial last frame and fail in a convolution for inputs shorter
    /// than a few hundred samples.
    /// </summary>
    private Memory<float> PadToFrames(ReadOnlyMemory<float> audio)
    {
        var hop = _config.HopLength;
        var remainder = audio.Length % hop;
        if (remainder == 0)
            return CodecSessions.AsInput(audio);

        var padded = new float[audio.Length + hop - remainder];
        audio.Span.CopyTo(padded);
        return padded;
    }

    #endregion OrtValue-based inference

    #region Tensor-based inference

    /// <summary>
    /// Encodes audio into a managed tensor. The tensor owns its data, so it stays valid
    /// independently of the model. Use <see cref="EncodeOrt"/> to avoid the copy.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>Encoded audio codes tensor with codes of shape [batch, codebooks, frames]</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal Tensor<long> EncodeAudio(float[] audio)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(audio);
        try
        {
            using var codes = EncodeCore(audio, _sessions.CpuMemory);
            return codes[0].ToDenseTensor<long>();
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not ObjectDisposedException)
        {
            throw new CodecException($"Error encoding audio: {ex.Message}", "DAC", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Decodes audio from codes in a tensor. Use <see cref="DecodeOrt"/> with the output of
    /// <see cref="EncodeOrt"/> to avoid copies.
    /// </summary>
    /// <param name="codes">Encoded audio codes from the encoder</param>
    /// <returns>Reconstructed audio waveform</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal IEnumerable<float> DecodeAudio(Tensor<long> codes)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(codes);

        try
        {
            using var input = OrtValueUtils.CreateFromTensor(codes);
            return DecodeOrt([input]);
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not ObjectDisposedException)
        {
            throw new CodecException($"Error decoding audio: {ex.Message}", "DAC", CodecOperation.Decoding, innerException: ex);
        }
    }

    /// <summary>
    /// Decodes audio from the values returned by <see cref="EncodeAudioOnnx"/>.
    /// </summary>
    /// <param name="codes">Encoder outputs. The collection is not disposed.</param>
    /// <returns>Reconstructed audio waveform</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal IEnumerable<float> DecodeAudio(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> codes)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Count == 0)
            throw new ArgumentException("Codes cannot be empty", nameof(codes));

        var value = codes.FirstOrDefault(c => c.Name == ENCODER_OUTPUT_NAME) ?? codes[0];
        return DecodeAudio(value.AsTensor<long>());
    }

    /// <summary>
    /// Encodes audio and returns the encoder outputs as named values for code that uses the <see
    /// cref="NamedOnnxValue"/> API. The caller disposes them.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="audio"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal IDisposableReadOnlyCollection<DisposableNamedOnnxValue> EncodeAudioOnnx(float[] audio)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Length == 0)
            throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        var encoder = _sessions.RequireEncoder();

        var padded = PadToFrames(audio);
        var audioTensor = new DenseTensor<float>(padded, [1, 1, padded.Length]);

        return encoder.Run([NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)]);
    }

    #endregion Tensor-based inference

    /// <summary>
    /// Gets the ONNX metadata of the loaded models, keyed "encoder" (when loaded) and "decoder".
    /// </summary>
    public IReadOnlyDictionary<string, OnnxSessionManager.ModelMetadataInfo> GetModelMetadata()
    {
        using var lifetime = _lifetime.Enter();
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
        if (disposing && _lifetime.TryDispose())
            _sessions.Dispose();
    }
}
