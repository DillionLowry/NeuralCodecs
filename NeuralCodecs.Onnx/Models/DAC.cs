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
using NeuralCodecs.Onnx.Utils;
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
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public DAC(string encoderPath, string decoderPath, DACConfig? config = null, bool useGpu = false)
    {
        _encoderPath = encoderPath ?? throw new ArgumentNullException(nameof(encoderPath));
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? DACConfig.DAC16kHz;

        if (!File.Exists(_encoderPath))
            throw new LoadException($"Encoder model not found at: {_encoderPath}", "DAC-Encoder", _encoderPath);

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "DAC-Decoder", _decoderPath);

        var deviceConfig = useGpu ? DeviceConfiguration.CUDA(0) : DeviceConfiguration.CPU;

        _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
        {
            Device = deviceConfig,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            EnableMemoryPattern = true,
            IntraOpNumThreads = 0
        });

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
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public DAC(string decoderPath, DACConfig? config = null, bool useGpu = false)
    {
        _encoderPath = null;
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? DACConfig.DAC16kHz;

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "DAC-Decoder", _decoderPath);

        var deviceConfig = useGpu ? DeviceConfiguration.CUDA() : DeviceConfiguration.CPU;

        _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
        {
            Device = deviceConfig,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            EnableMemoryPattern = true,
            IntraOpNumThreads = 0
        });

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

    /// <summary>
    /// Encodes audio using optimized OrtValue for zero-copy performance.
    /// This is the recommended encoding method.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>OrtValue collection containing encoded audio codes</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IReadOnlyCollection<OrtValue> Encode(float[] audio)
    {
        ArgumentNullException.ThrowIfNull(audio);

        if (_encoderSession == null)
            throw new CodecException(
                "Encoder session not initialized. Use constructor with encoder path.",
                "DAC",
                CodecOperation.Encoding);

        // Create input tensor
        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, 1, audio.Length]);

        // Create OrtValue from the tensor buffer
        using var inputOrtValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance,
            audioTensor.Buffer,
            new long[] { 1, 1, audio.Length });

        // Get memory info for outputs
        using var outputMemoryInfos = _encoderSession.GetMemoryInfosForOutputs();

        // Create RunOptions and IO binding
        using var runOptions = new RunOptions();
        using var ioBinding = _encoderSession.CreateIoBinding();

        // Bind input
        ioBinding.BindInput(ENCODER_INPUT_NAME, inputOrtValue);

        // Bind output to device for auto-allocation
        ioBinding.BindOutputToDevice(ENCODER_OUTPUT_NAME, outputMemoryInfos[0]);

        // Run inference with IO binding
        _encoderSession.RunWithBinding(runOptions, ioBinding);

        // Get the output values
        return ioBinding.GetOutputValues();
    }

    /// <summary>
    /// Decodes audio from DAC codes using optimized OrtValue for zero-copy performance.
    /// This is the recommended decoding method.
    /// </summary>
    /// <param name="codes">OrtValue collection containing encoded audio codes</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] Decode(IReadOnlyCollection<OrtValue> codes)
    {
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));

        if (_decoderSession == null)
            throw new CodecException(
                "Decoder session not initialized.",
                "DAC",
                CodecOperation.Decoding);

        // Get memory info for decoder output
        using var outputMemoryInfos = _decoderSession.GetMemoryInfosForOutputs();

        // Create RunOptions and IO binding
        using var runOptions = new RunOptions();
        using var ioBinding = _decoderSession.CreateIoBinding();

        // Bind the encoder output as decoder input
        var codesList = codes.ToList();
        ioBinding.BindInput(DECODER_INPUT_NAME, codesList[0]);

        // Bind output to CPU memory
        ioBinding.BindOutputToDevice(DECODER_OUTPUT_NAME, _cpuMemoryInfo);

        // Run decoder inference with IO binding
        _decoderSession.RunWithBinding(runOptions, ioBinding);

        // Get the output values
        using var outputValues = ioBinding.GetOutputValues();
        return outputValues[0].GetTensorMutableDataAsSpan<float>().ToArray();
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

    #endregion

    #region Legacy API - Tensor-based (For Compatibility)

    /// <summary>
    /// Encodes audio using the DAC encoder (legacy tensor-based API).
    /// Consider using Encode() for better performance.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>Encoded audio codes tensor</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Tensor<long> EncodeAudio(float[] audio)
    {
        ArgumentNullException.ThrowIfNull(audio);

        if (_encoderSession == null)
        {
            throw new CodecException(
                "Encoder session not initialized. Use constructor with encoder path.",
                "DAC",
                CodecOperation.Encoding);
        }

        try
        {
            // Prepare input tensor - DAC expects shape [batch_size, channels, samples]
            var audioTensor = new DenseTensor<float>(new[] { 1, 1, audio.Length });

            // Optimized: Use Span<T> for fast memory copy
            audio.AsSpan().CopyTo(audioTensor.Buffer.Span);

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)
            };

            // Run encoder inference
            using var results = _encoderSession.Run(inputs);
            if (results == null || results.Count == 0)
            {
                throw new CodecException("Encoder returned null or empty results", "DAC", CodecOperation.Encoding);
            }

            return results[0].AsTensor<long>();
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error encoding audio: {ex.Message}", "DAC", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Decodes audio from DAC codes (legacy tensor-based API).
    /// Consider using Decode() for better performance.
    /// </summary>
    /// <param name="codes">Encoded audio codes from the encoder</param>
    /// <returns>Reconstructed audio waveform as float enumerable</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(Tensor<long> codes)
    {
        ArgumentNullException.ThrowIfNull(codes);

        if (_decoderSession == null)
        {
            throw new CodecException(
                "Decoder session not initialized.",
                "DAC",
                CodecOperation.Decoding);
        }

        try
        {
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(DECODER_INPUT_NAME, codes)
            };

            // Run decoder inference
            using var results = _decoderSession.Run(inputs);
            if (results == null || results.Count == 0)
            {
                throw new CodecException("Decoder returned null or empty results", "DAC", CodecOperation.Decoding);
            }

            return results[0].AsEnumerable<float>();
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error decoding audio: {ex.Message}", "DAC", CodecOperation.Decoding, innerException: ex);
        }
    }

    /// <summary>
    /// Decodes audio from disposable ONNX values.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> codes)
    {
        ArgumentNullException.ThrowIfNull(codes);

        if (_decoderSession == null)
        {
            throw new CodecException(
                "Decoder session not initialized.",
                "DAC",
                CodecOperation.Decoding);
        }

        try
        {
            // Run decoder inference
            var results = _decoderSession.Run(codes);
            return (IEnumerable<float>)results[0].Value;
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error decoding audio: {ex.Message}", "DAC", CodecOperation.Decoding, innerException: ex);
        }
    }

    /// <summary>
    /// Encodes audio and returns disposable ONNX values.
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

    /// <summary>
    /// Legacy sync wrapper (for compatibility).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    [Obsolete("Use Run() instead")]
    public IEnumerable<float> RunAsync(float[] audio)
    {
        return Run(audio);
    }

    /// <summary>
    /// Legacy method names (for compatibility).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    [Obsolete("Use Encode() instead for better performance")]
    public IReadOnlyCollection<OrtValue> EncodeAudioWithBinding(float[] audio) => Encode(audio);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    [Obsolete("Use Decode() instead for better performance")]
    public float[] DecodeAudioWithBinding(IReadOnlyCollection<OrtValue> codes) => Decode(codes);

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
            var audio = await LoadAudioAsync(inputPath, sampleRate);

            // Encode audio
            var codes = Encode(audio);

            // Decode audio
            var reconstructedAudio = Decode(codes);

            // Save reconstructed audio
            await SaveAudioAsync(outputPath, reconstructedAudio, sampleRate);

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
    public async Task<float[]> LoadAudioAsync(string filePath, int targetSampleRate)
    {
        return await Task.Run(() =>
        {
            using var audioFile = new AudioFileReader(filePath);
            var sampleProvider = audioFile.ToSampleProvider();

            // Convert to mono if needed
            if (sampleProvider.WaveFormat.Channels > 1)
            {
                sampleProvider = sampleProvider.ToMono();
            }

            if (sampleProvider.WaveFormat.SampleRate != targetSampleRate)
            {
                sampleProvider = new NAudio.Wave.SampleProviders.WdlResamplingSampleProvider(sampleProvider, targetSampleRate);
            }

            // Read all samples
            var samples = new List<float>();
            var buffer = new float[8192];
            int samplesRead;

            while ((samplesRead = sampleProvider.Read(buffer.AsSpan())) > 0)
            {
                samples.AddRange(buffer.AsSpan(0, samplesRead).ToArray());
            }

            return samples.ToArray();
        });
    }

    /// <summary>
    /// Saves audio data to a WAV file.
    /// </summary>
    /// <param name="filePath">Output file path</param>
    /// <param name="audio">Audio data</param>
    /// <param name="sampleRate">Sample rate</param>
    public async Task SaveAudioAsync(string filePath, float[] audio, int sampleRate)
    {
        await Task.Run(() =>
        {
            var waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);
            using var writer = new WaveFileWriter(filePath, waveFormat);
            writer.WriteSamples(audio, 0, audio.Length);
        });
    }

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