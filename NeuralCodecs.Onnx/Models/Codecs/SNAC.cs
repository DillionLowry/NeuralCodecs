using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core;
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
/// <para>
/// The decoder adds random noise, as upstream SNAC does (the 24 kHz export has four
/// RandomNormalLike nodes). The noise has no seed, so two decodes of the same codes give
/// slightly different samples.
/// </para>
/// Thread safety: an instance is safe for concurrent use. Calls share the inference sessions and
/// create their own I/O bindings. <see cref="Dispose()"/> waits for running calls, and calls
/// that start afterwards throw <see cref="ObjectDisposedException"/>.
/// </remarks>
public class SNAC : INeuralCodec<long[][]>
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
    private readonly LifetimeGuard _lifetime = new(typeof(SNAC));

    /// <summary>
    /// Initializes a new instance of the SNAC codec with both encoder and decoder.
    /// </summary>
    /// <param name="encoderPath">Path to the SNAC encoder ONNX model</param>
    /// <param name="decoderPath">Path to the SNAC decoder ONNX model</param>
    /// <param name="config">
    /// The export's settings. Null reads the config.json next to the decoder or in its parent
    /// folder, and without one picks <see cref="SNACConfig.SNAC24kHz"/> for a three-level model and
    /// <see cref="SNACConfig.SNAC44kHz"/> for a four-level model.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to CPU.
    /// </param>
    /// <exception cref="ArgumentNullException">A path is null.</exception>
    /// <exception cref="LoadException">
    /// A model file is missing, or <paramref name="config"/> has a different number of levels than the model.
    /// </exception>
    public SNAC(string encoderPath, string decoderPath, SNACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("SNAC", encoderPath ?? throw new ArgumentNullException(nameof(encoderPath)), decoderPath, runtimeOptions),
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
    /// The export's settings. Null reads the config.json next to the decoder or in its parent
    /// folder, and without one picks <see cref="SNACConfig.SNAC24kHz"/> for a three-level model and
    /// <see cref="SNACConfig.SNAC44kHz"/> for a four-level model.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The device defaults to CPU.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="decoderPath"/> is null.</exception>
    /// <exception cref="LoadException">
    /// The model file is missing, or <paramref name="config"/> has a different number of levels than the model.
    /// </exception>
    public SNAC(string decoderPath, SNACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(CodecSessions.Create("SNAC", null, decoderPath, runtimeOptions), null, decoderPath, config)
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
            _config = SNACConfig.Resolve(config, decoderPath, _codeNames.Count);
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
        {
            throw new LoadException(
                $"The SNAC decoder has no '{CodeNamePrefix}N' inputs.", "SNAC-Decoder", _decoderPath);
        }

        if (_sessions.Encoder is not null)
        {
            var encoderNames = CodeNames(_sessions.Encoder.OutputNames);
            if (!encoderNames.SequenceEqual(decoderNames))
            {
                throw new LoadException(
                    $"The SNAC encoder produces {encoderNames.Length} code levels, but the decoder takes {decoderNames.Length}.",
                    "SNAC", _encoderPath!);
            }
        }

        return new(decoderNames);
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
        using var lifetime = _lifetime.Enter();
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
    /// <remarks>The decoder adds unseeded random noise, so repeated decodes of the same codes differ slightly.</remarks>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="ArgumentException">
    /// <paramref name="codes"/> does not hold one non-empty array per level, or a code is outside
    /// 0 to <see cref="SNACConfig.CodebookSize"/> minus 1.
    /// </exception>
    public AudioResult Decode(long[][] codes)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Length != _codeNames.Count)
            throw new ArgumentException($"SNAC requires exactly {_codeNames.Count} code levels, got {codes.Length}", nameof(codes));
        for (var i = 0; i < codes.Length; i++)
        {
            if (codes[i] is null || codes[i].Length == 0)
                throw new ArgumentException($"Code level {i} is null or empty.", nameof(codes));
            CheckCodeRange(codes[i], i, nameof(codes));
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
        using var lifetime = _lifetime.Enter();
        return EncodeCore(audio, outputMemory: null);
    }

    /// <summary>
    /// Decodes the code levels produced by <see cref="EncodeOrt"/>, in host or device memory.
    /// </summary>
    /// <param name="codes">OrtValue collection containing one entry per SNAC code level. They are not disposed.</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <remarks>
    /// The decoder adds unseeded random noise, so repeated decodes of the same codes differ slightly.
    /// Code values are not checked here because they can be in device memory.
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="codes"/> is null or does not hold one value per code level.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeOrt(IReadOnlyCollection<OrtValue> codes)
    {
        using var lifetime = _lifetime.Enter();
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
        using var lifetime = _lifetime.Enter();
        using var codes = EncodeCore(audio, outputMemory: null);
        var decoded = DecodeOrt(codes);
        return new AudioResult(decoded.Length > audio.Length ? decoded[..audio.Length] : decoded, SampleRate);
    }

    /// <summary>
    /// Throws when a code in <paramref name="level"/> is outside the codebook.
    /// </summary>
    private void CheckCodeRange(ReadOnlySpan<long> level, int index, string paramName)
    {
        var size = _config.CodebookSize;
        for (var j = 0; j < level.Length; j++)
        {
            if ((ulong)level[j] >= (ulong)size)
                throw new ArgumentException(
                    $"Code level {index} has code {level[j]} at position {j}. SNAC codes must be between 0 and {size - 1}.", paramName);
        }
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
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(audio);
        try
        {
            using var codes = EncodeCore(audio, _sessions.CpuMemory);
            if (codes.Count != _codeNames.Count)
            {
                throw new CodecException(
                    $"Encoder returned {codes.Count} code levels, expected {_codeNames.Count}", "SNAC", CodecOperation.Encoding);
            }

            var levels = new List<Tensor<long>>(codes.Count);
            foreach (var code in codes)
                levels.Add(code.ToDenseTensor<long>());
            return levels;
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not ObjectDisposedException)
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
        using var lifetime = _lifetime.Enter();
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));
        if (codes.Count != _codeNames.Count)
            throw new ArgumentException($"SNAC requires exactly {_codeNames.Count} code levels, got {codes.Count}", nameof(codes));

        for (var i = 0; i < codes.Count; i++)
        {
            if (codes[i] is null)
                throw new ArgumentException($"Code level {i} is null.", nameof(codes));
            CheckCodeRange(codes[i] is DenseTensor<long> dense ? dense.Buffer.Span : codes[i].ToArray(), i, nameof(codes));
        }

        var inputs = new List<OrtValue>(codes.Count);
        try
        {
            foreach (var code in codes)
                inputs.Add(OrtValueUtils.CreateFromTensor(code));
            return DecodeOrt(inputs);
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not ObjectDisposedException)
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
        using var lifetime = _lifetime.Enter();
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
        using var lifetime = _lifetime.Enter();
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
