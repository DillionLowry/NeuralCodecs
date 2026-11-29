using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Collections.ObjectModel;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Implements the SNAC (Specialized Neural Audio Codec) model for audio compression and reconstruction.
/// SNAC uses hierarchical vector quantization: three code levels for the 24 kHz model and four for
/// the 32 and 44 kHz models. The level count is read from the loaded decoder.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public partial class SNAC : INeuralCodec<long[][]>
{
    private readonly SNACConfig _config;
    /// <summary>
    /// Gets the configuration the codec was created with.
    /// </summary>
    public SNACConfig Config => _config;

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

    private const string CodeNamePrefix = "audio_codes.";
    private const string DECODER_OUTPUT_NAME = "audio_values";

    // Code level names in level order, read from the decoder inputs ("audio_codes.0", ...).
    private readonly ReadOnlyCollection<string> _codeNames;

    private readonly CodecSessions _sessions;
    private readonly string? _encoderPath;
    private readonly string _decoderPath;
    private bool _disposed = false;

    /// <summary>
    /// Initializes a new instance of the SNAC codec with both encoder and decoder.
    /// </summary>
    /// <param name="encoderPath">Path to the SNAC encoder ONNX model</param>
    /// <param name="decoderPath">Path to the SNAC decoder ONNX model</param>
    /// <param name="config">
    /// Optional SNAC configuration. If null, <see cref="SNACConfig.SNAC24kHz"/> is used for a
    /// three-level model and <see cref="SNACConfig.SNAC44kHz"/> for a four-level model; pass
    /// <see cref="SNACConfig.SNAC32kHz"/> explicitly for the 32 kHz model.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to the
    /// config's <see cref="SNACConfig.Device"/>, which is CPU. Pass <see cref="OnnxRuntimeOptions.Cuda"/>
    /// to run on a GPU.
    /// </param>
    /// <exception cref="ArgumentNullException">A path is null.</exception>
    /// <exception cref="LoadException">
    /// A model file is missing, or <paramref name="config"/> has a different number of levels than the model.
    /// </exception>
    public SNAC(string encoderPath, string decoderPath, SNACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("SNAC", encoderPath ?? throw new ArgumentNullException(nameof(encoderPath)), decoderPath, runtimeOptions, config?.Device),
            encoderPath, decoderPath, config)
    {
    }

    /// <summary>
    /// Initializes a new instance of the SNAC codec with decoder only.
    /// </summary>
    /// <remarks>
    /// Pass a null config by name (<c>config: null</c>): a bare null second argument also matches
    /// the encoder and decoder constructor, and C# reports the call as ambiguous.
    /// </remarks>
    /// <param name="decoderPath">Path to the SNAC decoder ONNX model</param>
    /// <param name="config">
    /// Optional SNAC configuration. If null, <see cref="SNACConfig.SNAC24kHz"/> is used for a
    /// three-level model and <see cref="SNACConfig.SNAC44kHz"/> for a four-level model; pass
    /// <see cref="SNACConfig.SNAC32kHz"/> explicitly for the 32 kHz model.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to the
    /// config's <see cref="SNACConfig.Device"/>, which is CPU. Pass <see cref="OnnxRuntimeOptions.Cuda"/>
    /// to run on a GPU.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="decoderPath"/> is null.</exception>
    /// <exception cref="LoadException">
    /// The model file is missing, or <paramref name="config"/> has a different number of levels than the model.
    /// </exception>
    public SNAC(string decoderPath, SNACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("SNAC", null, decoderPath, runtimeOptions, config?.Device), null, decoderPath, config)
    {
    }

    private SNAC(CodecSessions sessions, string? encoderPath, string decoderPath, SNACConfig? config)
    {
        _sessions = sessions;
        _encoderPath = encoderPath;
        _decoderPath = decoderPath;
        try
        {
            _codeNames = ReadCodeNames();
            _config = ResolveConfig(config, _codeNames.Count);
        }
        catch
        {
            sessions.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Reads the code level names from the decoder inputs and checks that the encoder, if loaded,
    /// produces the same levels.
    /// </summary>
    private ReadOnlyCollection<string> ReadCodeNames()
    {
        static string[] CodeNames(IEnumerable<string> names) =>
            [.. names
                .Select(name => (name, ok: name.StartsWith(CodeNamePrefix, StringComparison.Ordinal) &&
                    int.TryParse(name.AsSpan(CodeNamePrefix.Length), System.Globalization.NumberStyles.None,
                        System.Globalization.CultureInfo.InvariantCulture, out _)))
                .Where(entry => entry.ok)
                .Select(entry => entry.name)
                .OrderBy(name => int.Parse(name.AsSpan(CodeNamePrefix.Length), System.Globalization.CultureInfo.InvariantCulture))];

        var decoderNames = CodeNames(_sessions.Decoder.InputNames);
        if (decoderNames.Length == 0)
            throw new LoadException(
                $"The SNAC decoder has no '{CodeNamePrefix}N' inputs.", "SNAC-Decoder", _decoderPath);

        if (_sessions.Encoder is not null)
        {
            var encoderNames = CodeNames(_sessions.Encoder.OutputNames);
            if (!encoderNames.SequenceEqual(decoderNames))
                throw new LoadException(
                    $"The SNAC encoder produces {encoderNames.Length} code levels, but the decoder takes {decoderNames.Length}.",
                    "SNAC", _encoderPath!);
        }

        return new(decoderNames);
    }

    /// <summary>
    /// Picks the preset that matches the model's level count, or checks an explicit config against it.
    /// </summary>
    private SNACConfig ResolveConfig(SNACConfig? config, int levels)
    {
        if (config is null)
        {
            var preset = levels == SNACConfig.SNAC24kHz.VQStrides.Length ? SNACConfig.SNAC24kHz : SNACConfig.SNAC44kHz;
            if (preset.VQStrides.Length != levels)
                throw new LoadException(
                    $"The SNAC model has {levels} code levels, which matches no preset. Pass a config.", "SNAC", _decoderPath);
            return preset;
        }

        if (config.VQStrides.Length != levels)
            throw new LoadException(
                $"The SNAC config has {config.VQStrides.Length} VQ levels, but the model uses {levels}. " +
                "Use SNACConfig.SNAC24kHz for the 24 kHz model.",
                "SNAC", _decoderPath);
        return config;
    }

    #region OrtValue-based inference

    private static readonly string[] DecoderOutputs = [DECODER_OUTPUT_NAME];

    /// <summary>
    /// Encodes audio to host codes, one array per level, coarsest level first.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <returns>Codes per level, owned by the caller. Each level holds twice as many codes as the one before it.</returns>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    public long[][] Encode(ReadOnlyMemory<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var codes = EncodeCore(audio, _sessions.CpuMemory);
        var levels = new long[codes.Count][];
        for (var i = 0; i < codes.Count; i++)
            levels[i] = codes[i].GetTensorDataAsSpan<long>().ToArray();
        return levels;
    }

    /// <summary>
    /// Decodes codes from <see cref="Encode(ReadOnlyMemory{float})"/>.
    /// </summary>
    /// <param name="codes">One array per level, coarsest level first.</param>
    /// <returns>The decoded audio at <see cref="SampleRate"/>, covering whole frames.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="codes"/> does not hold one non-empty array per level.</exception>
    public AudioResult Decode(long[][] codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Length != _codeNames.Count)
            throw new ArgumentException($"SNAC requires exactly {_codeNames.Count} code levels, got {codes.Length}", nameof(codes));
        for (var i = 0; i < codes.Length; i++)
        {
            if (codes[i] is null || codes[i].Length == 0)
                throw new ArgumentException($"Code level {i} is null or empty.", nameof(codes));
        }

        var inputs = new OrtValue[codes.Length];
        try
        {
            for (var i = 0; i < codes.Length; i++)
                inputs[i] = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, codes[i].AsMemory(), [1, codes[i].Length]);
            return new AudioResult(DecodeOrt(inputs), SampleRate);
        }
        finally
        {
            foreach (var input in inputs)
                input?.Dispose();
        }
    }

    /// <summary>
    /// Encodes audio and keeps the codes in the session's output memory: on CUDA they stay in
    /// device memory and can be passed straight to <see cref="DecodeOrt"/>.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <returns>
    /// OrtValue collection containing one entry per SNAC code level. The caller disposes it.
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
    /// Decodes the code levels produced by <see cref="EncodeOrt"/>, in host or device memory.
    /// </summary>
    /// <param name="codes">OrtValue collection containing one entry per SNAC code level. They are not disposed.</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="ArgumentException"><paramref name="codes"/> is null or does not hold one value per code level.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeOrt(IReadOnlyCollection<OrtValue> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));
        if (codes.Count != _codeNames.Count)
            throw new ArgumentException($"SNAC requires exactly {_codeNames.Count} code levels, got {codes.Count}", nameof(codes));

        var inputs = new KeyValuePair<string, OrtValue>[codes.Count];
        var i = 0;
        foreach (var code in codes)
        {
            inputs[i] = new(_codeNames[i], code);
            i++;
        }

        using var outputs = IoBindingUtils.Run(_sessions.Decoder, inputs, DecoderOutputs, _sessions.CpuMemory);
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }

    /// <inheritdoc/>
    /// <remarks>The result is trimmed to the length of the input, as upstream does.</remarks>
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

        // SNAC expects [batch, channels, samples]. The exports pad to whole frames themselves
        // (upstream preprocess), so any length of one sample or more encodes.
        using var input = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, CodecSessions.AsInput(audio), [1, 1, audio.Length]);
        return IoBindingUtils.Run(encoder, [new(ENCODER_INPUT_NAME, input)], _codeNames, outputMemory);
    }

    #endregion OrtValue-based inference

    #region Tensor-based inference

    /// <summary>
    /// Encodes audio into managed tensors, one per hierarchical level. The tensors own their data,
    /// so they stay valid independently of the model. Consider using <see cref="EncodeOrt"/> to avoid
    /// the copies.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>List of encoded representations at different hierarchical levels</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal List<Tensor<long>> EncodeAudio(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audio);
        try
        {
            using var codes = EncodeCore(audio, _sessions.CpuMemory);
            if (codes.Count != _codeNames.Count)
                throw new CodecException(
                    $"Encoder returned {codes.Count} code levels, expected {_codeNames.Count}", "SNAC", CodecOperation.Encoding);

            var levels = new List<Tensor<long>>(codes.Count);
            foreach (var code in codes)
                levels.Add(code.ToDenseTensor<long>());
            return levels;
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
        {
            throw new CodecException(
                $"Failed to encode audio: {ex.Message}",
                "SNAC",
                CodecOperation.Encoding,
                null,
                ex);
        }
    }

    /// <summary>
    /// Decodes audio from the code levels in tensors. Consider using <see cref="DecodeOrt"/>
    /// with the output of <see cref="EncodeOrt"/> to avoid copies.
    /// </summary>
    /// <param name="codes">List of encoded representations from the encoder</param>
    /// <returns>Reconstructed audio waveform</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal IEnumerable<float> DecodeAudio(List<Tensor<long>> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));
        if (codes.Count != _codeNames.Count)
            throw new ArgumentException($"SNAC requires exactly {_codeNames.Count} code levels, got {codes.Count}", nameof(codes));

        var inputs = new List<OrtValue>(codes.Count);
        try
        {
            foreach (var code in codes)
                inputs.Add(OrtValueUtils.CreateFromTensor(code));
            return DecodeOrt(inputs);
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
        {
            throw new CodecException(
                $"Failed to decode audio: {ex.Message}",
                "SNAC",
                CodecOperation.Decoding,
                null,
                ex);
        }
        finally
        {
            foreach (var input in inputs)
                input.Dispose();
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(codes);

        var levels = new List<Tensor<long>>(_codeNames.Count);
        foreach (var name in _codeNames)
        {
            var value = codes.FirstOrDefault(c => c.Name == name)
                ?? throw new ArgumentException($"Codes are missing level '{name}'.", nameof(codes));
            levels.Add(value.AsTensor<long>());
        }
        return DecodeAudio(levels);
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Length == 0)
            throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        var encoder = _sessions.RequireEncoder();

        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, 1, audio.Length]);

        return encoder.Run([NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)]);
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
