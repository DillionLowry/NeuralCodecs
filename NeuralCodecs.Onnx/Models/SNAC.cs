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
public partial class SNAC : INeuralCodec
{
    private readonly SNACConfig _config;
    public IModelConfig Config => _config;

    private const string ENCODER_INPUT_NAME = "input_values";

    private const string CodeNamePrefix = "audio_codes.";
    private const string DECODER_OUTPUT_NAME = "audio_values";

    // Code level names in level order, read from the decoder inputs ("audio_codes.0", ...).
    private readonly ReadOnlyCollection<string> _codeNames = new([]);

    private readonly string? _encoderPath;
    private readonly string _decoderPath;
    private readonly OnnxSessionManager _sessionManager;
    private InferenceSession? _encoderSession;
    private InferenceSession? _decoderSession;
    private OrtMemoryInfo _cpuMemoryInfo;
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
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <exception cref="LoadException">
    /// A model file is missing, or <paramref name="config"/> has a different number of levels than the model.
    /// </exception>
    public SNAC(string encoderPath, string decoderPath, SNACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
    {
        _encoderPath = encoderPath ?? throw new ArgumentNullException(nameof(encoderPath));
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = null!; // Set from the loaded model below.

        if (!File.Exists(_encoderPath))
            throw new LoadException($"Encoder model not found at: {_encoderPath}", "SNAC-Encoder", _encoderPath);

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "SNAC-Decoder", _decoderPath);

        _sessionManager = new OnnxSessionManager(runtimeOptions);
        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            _sessionManager.Options.EnableCpuMemArena == true ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
            0,
            OrtMemType.Default);

        try
        {
            InitializeSessions();
            _codeNames = ReadCodeNames();
            _config = ResolveConfig(config, _codeNames.Count);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Initializes a new instance of the SNAC codec with decoder only.
    /// </summary>
    /// <param name="decoderPath">Path to the SNAC decoder ONNX model</param>
    /// <param name="config">
    /// Optional SNAC configuration. If null, <see cref="SNACConfig.SNAC24kHz"/> is used for a
    /// three-level model and <see cref="SNACConfig.SNAC44kHz"/> for a four-level model; pass
    /// <see cref="SNACConfig.SNAC32kHz"/> explicitly for the 32 kHz model.
    /// </param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <exception cref="LoadException">
    /// The model file is missing, or <paramref name="config"/> has a different number of levels than the model.
    /// </exception>
    public SNAC(string decoderPath, SNACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
    {
        _encoderPath = null;
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = null!; // Set from the loaded model below.

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "SNAC-Decoder", _decoderPath);

        _sessionManager = new OnnxSessionManager(runtimeOptions);
        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            _sessionManager.Options.EnableCpuMemArena == true ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
            0,
            OrtMemType.Default);

        try
        {
            InitializeSessions();
            _codeNames = ReadCodeNames();
            _config = ResolveConfig(config, _codeNames.Count);
        }
        catch
        {
            Dispose();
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

        var decoderNames = CodeNames(_decoderSession!.InputNames);
        if (decoderNames.Length == 0)
            throw new LoadException(
                $"The SNAC decoder has no '{CodeNamePrefix}N' inputs.", "SNAC-Decoder", _decoderPath);

        if (_encoderSession is not null)
        {
            var encoderNames = CodeNames(_encoderSession.OutputNames);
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

    /// <summary>
    /// Initializes the ONNX Runtime inference sessions for encoder and decoder.
    /// </summary>
    private void InitializeSessions()
    {
        try
        {
            if (!string.IsNullOrEmpty(_encoderPath))
            {
                _encoderSession = _sessionManager.CreateSession(_encoderPath);
            }

            _decoderSession = _sessionManager.CreateSession(_decoderPath);
        }
        catch (Exception ex)
        {
            throw new LoadException($"Error loading SNAC models: {ex.Message}", ex, "SNAC",
                _encoderPath ?? _decoderPath);
        }
    }

    /// <summary>
    /// Not supported. ONNX models create their inference sessions in the constructor, so there are
    /// no weights to load afterwards. Construct a new instance, or use the matching
    /// <c>NeuralCodecs.CreateSNACAsync</c> factory, to load a different model file.
    /// </summary>
    /// <exception cref="NotSupportedException">Always thrown.</exception>
    void INeuralCodec.LoadWeights(string path) =>
        throw new NotSupportedException(
            "SNAC loads its ONNX sessions in the constructor. Create a new instance to load a different model.");

    #region OrtValue-based inference

    private static readonly string[] DecoderOutputs = [DECODER_OUTPUT_NAME];

    /// <summary>
    /// Encodes audio. This is the recommended encoding method: on CUDA the codes stay in device
    /// memory and can be passed straight to <see cref="Decode"/>.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>
    /// OrtValue collection containing one entry per SNAC code level. The caller disposes it.
    /// </returns>
    /// <exception cref="CodecException">Thrown when the encoder is not initialized</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IReadOnlyCollection<OrtValue> Encode(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return EncodeCore(audio, outputMemory: null);
    }

    /// <summary>
    /// Decodes audio from the code levels produced by <see cref="Encode"/>, in host or device
    /// memory. This is the recommended decoding method.
    /// </summary>
    /// <param name="codes">OrtValue collection containing one entry per SNAC code level</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="CodecException">Thrown when the decoder is not initialized</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] Decode(IReadOnlyCollection<OrtValue> codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));
        if (codes.Count != _codeNames.Count)
            throw new ArgumentException($"SNAC requires exactly {_codeNames.Count} code levels, got {codes.Count}", nameof(codes));

        var decoder = _decoderSession ?? throw new CodecException(
            "Decoder session not initialized",
            "SNAC",
            CodecOperation.Decoding);

        var inputs = new KeyValuePair<string, OrtValue>[codes.Count];
        var i = 0;
        foreach (var code in codes)
        {
            inputs[i] = new(_codeNames[i], code);
            i++;
        }

        using var outputs = IoBindingUtils.Run(decoder, inputs, DecoderOutputs, _cpuMemoryInfo);
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }

    /// <summary>
    /// Processes audio through the complete encode-decode pipeline.
    /// </summary>
    /// <param name="audio">Input audio waveform</param>
    /// <returns>Reconstructed audio waveform</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] Run(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var codes = Encode(audio);
        try
        {
            return Decode(codes);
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

        var encoder = _encoderSession ?? throw new CodecException(
            "Encoder session not initialized. Use constructor with encoder path.",
            "SNAC",
            CodecOperation.Encoding);

        // SNAC expects [batch, channels, samples]
        using var input = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, audio.AsMemory(), [1, 1, audio.Length]);
        return IoBindingUtils.Run(encoder, [new(ENCODER_INPUT_NAME, input)], _codeNames, outputMemory);
    }

    #endregion OrtValue-based inference

    #region Tensor-based inference

    /// <summary>
    /// Encodes audio into managed tensors, one per hierarchical level. The tensors own their data,
    /// so they stay valid independently of the model. Consider using <see cref="Encode"/> to avoid
    /// the copies.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>List of encoded representations at different hierarchical levels</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public List<Tensor<long>> EncodeAudio(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        try
        {
            using var codes = EncodeCore(audio, _cpuMemoryInfo);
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
    /// Decodes audio from the code levels in tensors. Consider using <see cref="Decode"/>
    /// with the output of <see cref="Encode"/> to avoid copies.
    /// </summary>
    /// <param name="codes">List of encoded representations from the encoder</param>
    /// <returns>Reconstructed audio waveform</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(List<Tensor<long>> codes)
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
            return Decode(inputs);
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
    public IEnumerable<float> DecodeAudio(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> codes)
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
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IDisposableReadOnlyCollection<DisposableNamedOnnxValue> EncodeAudioOnnx(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_encoderSession == null)
            throw new CodecException(
                "Encoder session not initialized. Use constructor with encoder path.",
                "SNAC",
                CodecOperation.Encoding);

        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, 1, audio.Length]);

        return _encoderSession.Run([NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)]);
    }

    #endregion Tensor-based inference

    #region Audio File Processing

    /// <summary>
    /// Processes an audio file through the complete encode-decode pipeline.
    /// </summary>
    /// <param name="inputPath">Path to input audio file</param>
    /// <param name="outputPath">Path to save reconstructed audio</param>
    /// <param name="targetSampleRate">Target sample rate for processing. Null uses the config's rate.</param>
    /// <returns>Reconstructed audio as float array</returns>
    public async Task<float[]> ProcessAudioFileAsync(
        string inputPath, string outputPath, int? targetSampleRate = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var sampleRate = targetSampleRate ?? _config.SampleRate;
        if (!File.Exists(inputPath))
            throw new LoadException($"Input audio file not found: {inputPath}", "SNAC-Input", inputPath);

        try
        {
            var audio = await LoadAudioAsync(inputPath, sampleRate).ConfigureAwait(false);

            var codes = Encode(audio);
            try
            {
                var reconstructedAudio = Decode(codes);
                await SaveAudioAsync(outputPath, reconstructedAudio, sampleRate).ConfigureAwait(false);
                return reconstructedAudio;
            }
            finally
            {
                foreach (var ortValue in codes)
                {
                    ortValue?.Dispose();
                }
            }
        }
        catch (Exception ex) when (ex is not LoadException and not CodecException)
        {
            throw new CodecException(
                $"Error processing audio file: {ex.Message}",
                "SNAC",
                CodecOperation.Encoding,
                $"Input: {inputPath}, Output: {outputPath}",
                ex);
        }
    }

    /// <summary>
    /// Loads audio from a file and converts it to the target format.
    /// </summary>
    /// <param name="filePath">Path to the audio file</param>
    /// <param name="targetSampleRate">Target sample rate</param>
    /// <returns>Audio data as float array</returns>
    public Task<float[]> LoadAudioAsync(string filePath, int targetSampleRate)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return AudioFile.LoadAsync(filePath, targetSampleRate);
    }

    /// <summary>
    /// Saves audio data to a WAV file.
    /// </summary>
    /// <param name="filePath">Output file path</param>
    /// <param name="audio">Audio data</param>
    /// <param name="sampleRate">Sample rate</param>
    public Task SaveAudioAsync(string filePath, float[] audio, int sampleRate)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return AudioFile.WriteWavAsync(filePath, audio, sampleRate, WavSampleFormat.Float32);
    }

    #endregion Audio File Processing

    /// <summary>
    /// Gets metadata information about the loaded models.
    /// </summary>
    /// <returns>Dictionary containing encoder and decoder metadata</returns>
    public Dictionary<string, OnnxSessionManager.ModelMetadataInfo> GetModelMetadata()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var metadata = new Dictionary<string, OnnxSessionManager.ModelMetadataInfo>();

        if (_encoderSession != null)
        {
            metadata["encoder"] = OnnxSessionManager.GetModelMetadata(_encoderSession);
        }

        if (_decoderSession != null)
        {
            metadata["decoder"] = OnnxSessionManager.GetModelMetadata(_decoderSession);
        }

        return metadata;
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
            _encoderSession?.Dispose();
            _decoderSession?.Dispose();
            _sessionManager?.Dispose();
            _cpuMemoryInfo?.Dispose();

            _disposed = true;
        }
    }
}