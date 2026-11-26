using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NAudio.Wave;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Onnx;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Runtime;
using System.Collections.ObjectModel;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Implements the DAC (Descript Audio Codec) neural audio codec that combines encoding, quantization, and decoding
/// for efficient audio compression and reconstruction.
/// Based on the Descript DAC model architecture.
/// </summary>
public partial class DAC : INeuralCodec
{
    private readonly DACConfig _config;
    public IModelConfig Config => _config;

    // Input/Output tensor names based on DAC ONNX model structure
    private const string ENCODER_INPUT_NAME = "input_values";
    private const string ENCODER_OUTPUT_NAME = "audio_codes";
    private const string DECODER_INPUT_NAME = "audio_codes";
    private const string DECODER_OUTPUT_NAME = "audio_values";

    private readonly string? _encoderPath;
    private readonly string _decoderPath;
    private readonly OnnxSessionManager _sessionManager;
    private InferenceSession? _encoderSession;
    private InferenceSession? _decoderSession;
    private OrtMemoryInfo _cpuMemoryInfo;
    private bool _disposed = false;

    /// <summary>
    /// Initializes a new instance of the DAC codec with both encoder and decoder.
    /// </summary>
    /// <param name="encoderPath">Path to the DAC encoder ONNX model</param>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="config">Optional DAC configuration. If null, uses default 16kHz config</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public DAC(string encoderPath, string decoderPath, DACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
    {
        _encoderPath = encoderPath ?? throw new ArgumentNullException(nameof(encoderPath));
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? DACConfig.DAC16kHz;

        if (!File.Exists(_encoderPath))
            throw new LoadException($"Encoder model not found at: {_encoderPath}", "DAC-Encoder", _encoderPath);

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "DAC-Decoder", _decoderPath);

        _sessionManager = new OnnxSessionManager(runtimeOptions);

        _cpuMemoryInfo = new OrtMemoryInfo(OrtMemoryInfo.allocatorCPU,
            OrtAllocatorType.ArenaAllocator,
            0, OrtMemType.Default);

        InitializeSessions();
    }

    /// <summary>
    /// Initializes a decoder-only DAC instance for inference.
    /// </summary>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="config">Optional DAC configuration. If null, uses default 16kHz config</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public DAC(string decoderPath, DACConfig? config = null, OnnxRuntimeOptions? runtimeOptions = null)
    {
        _encoderPath = null;
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? DACConfig.DAC16kHz;

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "DAC-Decoder", _decoderPath);

        _sessionManager = new OnnxSessionManager(runtimeOptions);

        _cpuMemoryInfo = new OrtMemoryInfo(OrtMemoryInfo.allocatorCPU,
            OrtAllocatorType.ArenaAllocator,
            0, OrtMemType.Default);

        _decoderSession = _sessionManager.CreateSession(_decoderPath);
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
            throw new LoadException($"Error loading DAC models: {ex.Message}", ex, "DAC",
                !string.IsNullOrEmpty(_encoderPath) ? _encoderPath : _decoderPath);
        }
    }

    /// <summary>
    /// Loads the model weights from the specified file path
    /// </summary>
    /// <param name="path">Path to the ONNX model file</param>
    /// <exception cref="LoadException">Thrown when the model file is not found or loading fails</exception>
    public virtual void LoadWeights(string path)
    {
        if (!File.Exists(path))
            throw new LoadException($"ONNX model not found at {path}", "DAC", path);

        try
        {
            var fileType = FileUtils.DetectFileType(path);

            if (fileType != ModelFileType.ONNX)
            {
                throw new LoadException(
                    $"File at {path} is not a valid ONNX model. Detected type: {fileType}", "DAC", path);
            }

            InitializeSessions();
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load ONNX model from {path}: {ex.Message}", ex, "DAC", path);
        }
    }

    #region Primary API - OrtValue-based (Recommended)

    private static readonly string[] EncoderOutputs = [ENCODER_OUTPUT_NAME];
    private static readonly string[] DecoderOutputs = [DECODER_OUTPUT_NAME];

    /// <summary>
    /// Encodes audio. This is the recommended encoding method: on CUDA the codes stay in device
    /// memory and can be passed straight to <see cref="Decode"/>.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>OrtValue collection containing codes of shape [batch, codebooks, frames]. The caller disposes it.</returns>
    /// <exception cref="CodecException">Thrown when the encoder is not initialized</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IReadOnlyCollection<OrtValue> Encode(float[] audio) => EncodeCore(audio, outputMemory: null);

    /// <summary>
    /// Decodes audio from codes produced by <see cref="Encode"/>, in host or device memory.
    /// This is the recommended decoding method.
    /// </summary>
    /// <param name="codes">OrtValue collection containing codes of shape [batch, codebooks, frames]</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="CodecException">Thrown when the decoder is not initialized</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] Decode(IReadOnlyCollection<OrtValue> codes)
    {
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));

        var decoder = _decoderSession ?? throw new CodecException(
            "Decoder session not initialized.",
            "DAC",
            CodecOperation.Decoding);

        using var outputs = IoBindingUtils.Run(
            decoder, [new(DECODER_INPUT_NAME, codes.First())], DecoderOutputs, _cpuMemoryInfo);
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

    /// <summary>Runs the encoder, allocating outputs in <paramref name="outputMemory"/> or on the session's device.</summary>
    private IDisposableReadOnlyCollection<OrtValue> EncodeCore(float[] audio, OrtMemoryInfo? outputMemory)
    {
        ArgumentNullException.ThrowIfNull(audio);

        var encoder = _encoderSession ?? throw new CodecException(
            "Encoder session not initialized. Use constructor with encoder path.",
            "DAC",
            CodecOperation.Encoding);

        // DAC expects [batch, channels, samples]
        using var input = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, audio.AsMemory(), [1, 1, audio.Length]);
        return IoBindingUtils.Run(encoder, [new(ENCODER_INPUT_NAME, input)], EncoderOutputs, outputMemory);
    }

    #endregion

    #region Legacy API - Tensor-based (For Compatibility)

    /// <summary>
    /// Encodes audio into a managed tensor. The tensor owns its data, so it stays valid
    /// independently of the model. Consider using <see cref="Encode"/> to avoid the copy.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>Encoded audio codes tensor with codes of shape [batch, codebooks, frames]</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Tensor<long> EncodeAudio(float[] audio)
    {
        try
        {
            using var codes = EncodeCore(audio, _cpuMemoryInfo);
            return codes[0].ToDenseTensor<long>();
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
        {
            throw new CodecException($"Error encoding audio: {ex.Message}", "DAC", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Decodes audio from codes in a tensor. Consider using <see cref="Decode"/> with the output of
    /// <see cref="Encode"/> to avoid copies.
    /// </summary>
    /// <param name="codes">Encoded audio codes from the encoder</param>
    /// <returns>Reconstructed audio waveform</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(Tensor<long> codes)
    {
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
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Count == 0)
            throw new ArgumentException("Codes cannot be empty", nameof(codes));

        var value = codes.FirstOrDefault(c => c.Name == ENCODER_OUTPUT_NAME) ?? codes.First();
        return DecodeAudio(value.AsTensor<long>());
    }

    /// <summary>
    /// Encodes audio and returns the encoder outputs as named values for code that uses the
    /// <see cref="NamedOnnxValue"/> API. The caller disposes them.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IDisposableReadOnlyCollection<DisposableNamedOnnxValue> EncodeAudioOnnx(float[] audio)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder session not initialized. Use constructor with encoder path.");

        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, 1, audio.Length]);

        // Run encoder inference
        return _encoderSession.Run([NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)]);
    }

    #endregion

    #region Audio File Processing

    /// <summary>
    /// Processes an audio file through the complete encode-decode pipeline.
    /// </summary>
    /// <param name="inputPath">Path to input audio file</param>
    /// <param name="outputPath">Path to save reconstructed audio</param>
    /// <param name="targetSampleRate">Target sample rate for processing (uses config sample rate if null)</param>
    /// <returns>Reconstructed audio as float array</returns>
    public async Task<float[]> ProcessAudioFileAsync(
        string inputPath, string outputPath, int? targetSampleRate = null)
    {
        if (!File.Exists(inputPath))
            throw new LoadException($"Input audio file not found: {inputPath}", "DAC-Input", inputPath);

        var sampleRate = targetSampleRate ?? _config.SampleRate;

        try
        {
            // Load audio using NAudio
            var audio = await LoadAudioAsync(inputPath, sampleRate).ConfigureAwait(false);

            // Encode audio
            var codes = Encode(audio);

            // Decode audio
            var reconstructedAudio = Decode(codes);

            // Save reconstructed audio
            await SaveAudioAsync(outputPath, reconstructedAudio, sampleRate).ConfigureAwait(false);

            // Cleanup
            foreach (var ortValue in codes)
            {
                ortValue?.Dispose();
            }

            return reconstructedAudio;
        }
        catch (Exception ex) when (ex is not CodecException and not LoadException)
        {
            throw new CodecException($"Error processing audio file: {ex.Message}", "DAC", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Loads audio from a file and converts it to the target format.
    /// </summary>
    /// <param name="filePath">Path to the audio file</param>
    /// <param name="targetSampleRate">Target sample rate</param>
    /// <returns>Audio data as float array</returns>
    public Task<float[]> LoadAudioAsync(string filePath, int targetSampleRate) =>
        AudioFile.LoadAsync(filePath, targetSampleRate);

    /// <summary>
    /// Saves audio data to a WAV file.
    /// </summary>
    /// <param name="filePath">Output file path</param>
    /// <param name="audio">Audio data</param>
    /// <param name="sampleRate">Sample rate</param>
    public Task SaveAudioAsync(string filePath, float[] audio, int sampleRate) =>
        AudioFile.WriteWavAsync(filePath, audio, sampleRate, WavSampleFormat.Float32);

    #endregion

    /// <summary>
    /// Gets metadata information about the loaded models.
    /// </summary>
    /// <returns>Dictionary containing encoder and decoder metadata</returns>
    public Dictionary<string, OnnxSessionManager.ModelMetadataInfo> GetModelMetadata()
    {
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