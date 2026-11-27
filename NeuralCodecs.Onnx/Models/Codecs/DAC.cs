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
/// Implements the Descript Audio Codec (DAC) neural audio codec.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public partial class DAC : IOnnxCodec
{
    private readonly DACConfig _config;
    /// <inheritdoc/>
    public IModelConfig Config => _config;

    /// <inheritdoc/>
    public int SampleRate => _config.SampleRate;

    /// <inheritdoc/>
    public bool CanEncode => _sessions.Encoder is not null;

    private const string ENCODER_INPUT_NAME = "input_values";

    private const string ENCODER_OUTPUT_NAME = "audio_codes";
    private const string DECODER_INPUT_NAME = "audio_codes";
    private const string DECODER_OUTPUT_NAME = "audio_values";

    private readonly CodecSessions _sessions;
    private bool _disposed = false;

    /// <summary>
    /// Initializes a new instance of the DAC codec with both encoder and decoder.
    /// </summary>
    /// <param name="encoderPath">Path to the DAC encoder ONNX model</param>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="config">Optional DAC configuration. If null, uses default 16kHz config</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <exception cref="ArgumentNullException">A path is null.</exception>
    /// <exception cref="LoadException">A model file is missing or cannot be loaded.</exception>
    public DAC(string encoderPath, string decoderPath, DACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("DAC", encoderPath ?? throw new ArgumentNullException(nameof(encoderPath)), decoderPath, runtimeOptions), config)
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
    /// <param name="config">Optional DAC configuration. If null, uses default 16kHz config</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <exception cref="ArgumentNullException"><paramref name="decoderPath"/> is null.</exception>
    /// <exception cref="LoadException">The model file is missing or cannot be loaded.</exception>
    public DAC(string decoderPath, DACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("DAC", null, decoderPath, runtimeOptions), config)
    {
    }

    private DAC(CodecSessions sessions, DACConfig? config)
    {
        _sessions = sessions;
        _config = config ?? DACConfig.DAC16kHz;
    }

    #region OrtValue-based inference

    private static readonly string[] EncoderOutputs = [ENCODER_OUTPUT_NAME];
    private static readonly string[] DecoderOutputs = [DECODER_OUTPUT_NAME];

    /// <summary>
    /// Encodes audio. This is the recommended encoding method: on CUDA the codes stay in device
    /// memory and can be passed directly to <see cref="Decode"/>.
    /// </summary>
    /// <remarks>
    /// The audio is zero-padded to a whole number of <see cref="DACConfig.HopLength"/> frames, as
    /// upstream DAC does, so a partial last frame is encoded instead of dropped.
    /// </remarks>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>
    /// OrtValue collection containing codes of shape [batch, codebooks, frames]. The caller
    /// disposes it.
    /// </returns>
    /// <exception cref="CodecException">Thrown when the encoder is not initialized</exception>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IDisposableReadOnlyCollection<OrtValue> Encode(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return EncodeCore(audio, outputMemory: null);
    }

    /// <summary>
    /// Decodes audio from codes produced by <see cref="Encode"/>, in host or device memory. This is
    /// the recommended decoding method.
    /// </summary>
    /// <param name="codes">One OrtValue with codes of shape [batch, codebooks, frames]</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="ArgumentException"><paramref name="codes"/> is null or does not hold exactly one value.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] Decode(IReadOnlyCollection<OrtValue> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (codes == null || codes.Count != 1)
            throw new ArgumentException($"DAC decodes exactly one code tensor, got {codes?.Count ?? 0}.", nameof(codes));

        using var outputs = IoBindingUtils.Run(
            _sessions.Decoder, [new(DECODER_INPUT_NAME, codes.First())], DecoderOutputs, _sessions.CpuMemory);
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }

    /// <summary>
    /// Processes audio through the complete encode-decode pipeline.
    /// </summary>
    /// <param name="audio">Input audio waveform</param>
    /// <returns>Reconstructed audio waveform, trimmed to the length of <paramref name="audio"/> as upstream does.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] Run(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var codes = Encode(audio);
        try
        {
            var decoded = Decode(codes);
            return decoded.Length > audio.Length ? decoded[..audio.Length] : decoded;
        }
        finally
        {
            foreach (var value in codes)
                value.Dispose();
        }
    }

    /// <summary>
    /// Runs the encoder, allocating outputs in <paramref name="outputMemory"/> or on the session's device.
    /// </summary>
    private IDisposableReadOnlyCollection<OrtValue> EncodeCore(float[] audio, OrtMemoryInfo? outputMemory)
    {
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Length == 0)
            throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        var encoder = _sessions.RequireEncoder();

        var padded = PadToFrames(audio);
        using var input = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, padded.AsMemory(), [1, 1, padded.Length]);
        return IoBindingUtils.Run(encoder, [new(ENCODER_INPUT_NAME, input)], EncoderOutputs, outputMemory);
    }

    /// <summary>
    /// Zero-pads audio to a whole number of frames, as upstream DAC's preprocess does. The exports
    /// do not pad: they drop a partial last frame and fail in a convolution for inputs shorter
    /// than a few hundred samples.
    /// </summary>
    private float[] PadToFrames(float[] audio)
    {
        var hop = _config.HopLength;
        var remainder = audio.Length % hop;
        if (remainder == 0)
            return audio;

        var padded = new float[audio.Length + hop - remainder];
        audio.CopyTo(padded, 0);
        return padded;
    }

    #endregion OrtValue-based inference

    #region Tensor-based inference

    /// <summary>
    /// Encodes audio into a managed tensor. The tensor owns its data, so it stays valid
    /// independently of the model. Use <see cref="Encode"/> to avoid the copy.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>Encoded audio codes tensor with codes of shape [batch, codebooks, frames]</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Tensor<long> EncodeAudio(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        try
        {
            using var codes = EncodeCore(audio, _sessions.CpuMemory);
            return codes[0].ToDenseTensor<long>();
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
        {
            throw new CodecException($"Error encoding audio: {ex.Message}", "DAC", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Decodes audio from codes in a tensor. Use <see cref="Decode"/> with the output of
    /// <see cref="Encode"/> to avoid copies.
    /// </summary>
    /// <param name="codes">Encoded audio codes from the encoder</param>
    /// <returns>Reconstructed audio waveform</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(Tensor<long> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(codes);

        try
        {
            using var input = OrtValueUtils.CreateFromTensor(codes);
            return Decode([input]);
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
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
    public IEnumerable<float> DecodeAudio(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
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
    public IDisposableReadOnlyCollection<DisposableNamedOnnxValue> EncodeAudioOnnx(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Length == 0)
            throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        var encoder = _sessions.RequireEncoder();

        var padded = PadToFrames(audio);
        var audioTensor = new DenseTensor<float>(padded.AsMemory<float>(), [1, 1, padded.Length]);

        return encoder.Run([NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)]);
    }

    #endregion Tensor-based inference

    /// <inheritdoc/>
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
