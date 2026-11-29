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
/// Implements the Mimi neural audio codec developed by Kyutai. Mimi encodes semantic and acoustic
/// information as audio tokens running at 12.5 Hz with a bitrate of 1.1 kbps.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public partial class Mimi : INeuralCodec<AudioCodes>
{
    private readonly MimiConfig _config;
    /// <summary>
    /// Gets the configuration the codec was created with.
    /// </summary>
    public MimiConfig Config => _config;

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
    private bool _disposed = false;

    /// <summary>
    /// Initializes a new instance of the Mimi codec with both encoder and decoder.
    /// </summary>
    /// <param name="encoderPath">Path to the Mimi encoder ONNX model</param>
    /// <param name="decoderPath">Path to the Mimi decoder ONNX model</param>
    /// <param name="config">Optional configuration for the Mimi model</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to the
    /// config's <see cref="MimiConfig.Device"/>, which is CPU. Pass <see cref="OnnxRuntimeOptions.Cuda"/>
    /// to run on a GPU.
    /// </param>
    /// <exception cref="ArgumentNullException">A path is null.</exception>
    /// <exception cref="LoadException">
    /// A model file is missing or cannot be loaded, or <paramref name="config"/> does not match the export.
    /// </exception>
    public Mimi(string encoderPath, string decoderPath, MimiConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("Mimi", encoderPath ?? throw new ArgumentNullException(nameof(encoderPath)), decoderPath, runtimeOptions, config?.Device), config)
    {
    }

    /// <summary>
    /// Initializes a new instance of the Mimi codec with decoder only.
    /// </summary>
    /// <remarks>
    /// Pass a null config by name (<c>config: null</c>): a bare null second argument also matches
    /// the encoder and decoder constructor, and C# reports the call as ambiguous.
    /// </remarks>
    /// <param name="decoderPath">Path to the Mimi decoder ONNX model</param>
    /// <param name="config">Optional configuration for the Mimi model</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to the
    /// config's <see cref="MimiConfig.Device"/>, which is CPU. Pass <see cref="OnnxRuntimeOptions.Cuda"/>
    /// to run on a GPU.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="decoderPath"/> is null.</exception>
    /// <exception cref="LoadException">
    /// The model file is missing or cannot be loaded, or <paramref name="config"/> does not match the export.
    /// </exception>
    public Mimi(string decoderPath, MimiConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("Mimi", null, decoderPath, runtimeOptions, config?.Device), config)
    {
    }

    private Mimi(CodecSessions sessions, MimiConfig? config)
    {
        _sessions = sessions;
        _config = config ?? MimiConfig.Default;
        try
        {
            CheckConfig();
        }
        catch
        {
            sessions.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Checks the config against the export: the codec takes mono audio, and the code tensors are
    /// [batch, quantizers, frames] with a fixed quantizer count.
    /// </summary>
    private void CheckConfig()
    {
        if (_config.AudioChannels != 1)
            throw new LoadException(
                $"Mimi encodes mono audio, but the config has AudioChannels = {_config.AudioChannels}.", "Mimi");

        foreach (var (role, metadata) in new[]
        {
            ("decoder", _sessions.Decoder.InputMetadata.GetValueOrDefault(DECODER_INPUT_NAME)),
            ("encoder", _sessions.Encoder?.OutputMetadata.GetValueOrDefault(ENCODER_OUTPUT_NAME))
        })
        {
            if (metadata is { Dimensions: { Length: 3 } dims } && dims[1] > 0 && dims[1] != _config.NumQuantizers)
                throw new LoadException(
                    $"The Mimi {role} uses {dims[1]} quantizers, but the config has NumQuantizers = {_config.NumQuantizers}.",
                    "Mimi");
        }
    }

    #region OrtValue-based inference

    private static readonly string[] EncoderOutputs = [ENCODER_OUTPUT_NAME];
    private static readonly string[] DecoderOutputs = [DECODER_OUTPUT_NAME];

    /// <summary>
    /// Encodes audio to host codes shaped [codebooks, frames].
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <returns>The codes, owned by the caller.</returns>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    public AudioCodes Encode(ReadOnlyMemory<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var codes = EncodeCore(audio, _sessions.CpuMemory);
        return _sessions.ReadCodes(codes[0]);
    }

    /// <summary>
    /// Decodes codes from <see cref="Encode(ReadOnlyMemory{float})"/>.
    /// </summary>
    /// <param name="codes">Codes shaped [32, frames].</param>
    /// <returns>The decoded audio at <see cref="SampleRate"/>, covering whole frames.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="codes"/> has no frames or the wrong number of codebooks.</exception>
    public AudioResult Decode(AudioCodes codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _sessions.CheckCodes(codes, _config.NumQuantizers, nameof(codes));
        using var input = CodecSessions.CreateCodesValue(codes);
        return new AudioResult(DecodeOrt([input]), SampleRate);
    }

    /// <summary>
    /// Encodes audio and keeps the codes in the session's output memory: on CUDA they stay in
    /// device memory and can be passed directly to <see cref="DecodeOrt"/>.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <returns>
    /// One OrtValue with codes of shape [batch, 32, frames]. The caller disposes it.
    /// </returns>
    /// <exception cref="CodecException">Thrown when the encoder is not initialized</exception>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IDisposableReadOnlyCollection<OrtValue> EncodeOrt(ReadOnlyMemory<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return EncodeCore(audio, outputMemory: null);
    }

    /// <summary>
    /// Decodes codes produced by <see cref="EncodeOrt"/>, in host or device memory.
    /// </summary>
    /// <param name="codes">One OrtValue with codes of shape [batch, 32, frames]. It is not disposed.</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="ArgumentException"><paramref name="codes"/> is null or does not hold exactly one value.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeOrt(IReadOnlyCollection<OrtValue> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (codes == null || codes.Count != 1)
            throw new ArgumentException($"Mimi decodes exactly one code tensor, got {codes?.Count ?? 0}.", nameof(codes));

        using var outputs = IoBindingUtils.Run(
            _sessions.Decoder, [new(DECODER_INPUT_NAME, codes.First())], DecoderOutputs, _sessions.CpuMemory);
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }

    /// <inheritdoc/>
    /// <remarks>The result is trimmed to the length of the input, as Hugging Face does when it has the padding mask.</remarks>
    public AudioResult Run(ReadOnlyMemory<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var codes = EncodeCore(audio, outputMemory: null);
        var decoded = DecodeOrt(codes);
        return new AudioResult(decoded.Length > audio.Length ? decoded[..audio.Length] : decoded, SampleRate);
    }

    /// <summary>
    /// Runs the encoder, allocating outputs in <paramref name="outputMemory"/> or on the session's device.
    /// </summary>
    private IDisposableReadOnlyCollection<OrtValue> EncodeCore(ReadOnlyMemory<float> audio, OrtMemoryInfo? outputMemory)
    {
        if (audio.IsEmpty)
            throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        var encoder = _sessions.RequireEncoder();

        // Mono: [batch, channels, samples]. The export pads to whole frames itself.
        using var input = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, CodecSessions.AsInput(audio), [1, 1, audio.Length]);
        return IoBindingUtils.Run(encoder, [new(ENCODER_INPUT_NAME, input)], EncoderOutputs, outputMemory);
    }

    #endregion OrtValue-based inference

    #region Tensor-based inference

    /// <summary>
    /// Encodes audio into a managed tensor. The tensor owns its data, so it stays valid
    /// independently of the model. Use <see cref="EncodeOrt"/> to avoid the copy.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>Encoded audio codes tensor with codes of shape [batch, 32, frames]</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal Tensor<long> EncodeAudio(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audio);
        try
        {
            using var codes = EncodeCore(audio, _sessions.CpuMemory);
            return codes[0].ToDenseTensor<long>();
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
        {
            throw new CodecException($"Error encoding audio: {ex.Message}", "Mimi", CodecOperation.Encoding, innerException: ex);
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(codes);

        try
        {
            using var input = OrtValueUtils.CreateFromTensor(codes);
            return DecodeOrt([input]);
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
        {
            throw new CodecException($"Error decoding audio: {ex.Message}", "Mimi", CodecOperation.Decoding, innerException: ex);
        }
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
