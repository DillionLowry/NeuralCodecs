using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Utils;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Implements the Mimi neural audio codec developed by Kyutai.
/// Mimi is a state-of-the-art audio codec that combines semantic and acoustic information
/// into audio tokens running at 12.5Hz with a bitrate of 1.1kbps.
/// </summary>
public partial class Mimi : INeuralCodec
{
    private readonly MimiConfig _config;
    public IModelConfig Config => _config;

    private const string ENCODER_INPUT_NAME = "input_values";
    private const string ENCODER_OUTPUT_NAME = "audio_codes";
    private const string DECODER_INPUT_NAME = "audio_codes";
    private const string DECODER_OUTPUT_NAME = "audio_values";

    private readonly string? _encoderPath;
    private readonly string? _decoderPath;
    private readonly OnnxSessionManager _sessionManager;
    private InferenceSession? _encoderSession;
    private InferenceSession? _decoderSession;
    private OrtMemoryInfo _cpuMemoryInfo;
    private bool _disposed = false;

    /// <summary>
    /// Initializes a new instance of the Mimi codec with both encoder and decoder.
    /// </summary>
    /// <param name="encoderPath">Path to the Mimi encoder ONNX model</param>
    /// <param name="decoderPath">Path to the Mimi decoder ONNX model</param>
    /// <param name="config">Optional configuration for the Mimi model</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public Mimi(string encoderPath, string decoderPath, MimiConfig? config = null, bool useGpu = false)
    {
        _encoderPath = encoderPath ?? throw new ArgumentNullException(nameof(encoderPath));
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? MimiConfig.Default;

        if (!File.Exists(_encoderPath))
            throw new LoadException($"Encoder model not found at: {_encoderPath}", "Mimi-Encoder", _encoderPath);

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "Mimi-Decoder", _decoderPath);

        var deviceConfig = useGpu ? DeviceConfiguration.CUDA(0) : DeviceConfiguration.CPU;

        _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
        {
            Device = deviceConfig,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            EnableMemoryPattern = true,
            IntraOpNumThreads = 0
        });

        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            OrtAllocatorType.ArenaAllocator,
            0,
            OrtMemType.Default);

        InitializeSessions();
    }

    /// <summary>
    /// Initializes a new instance of the Mimi codec with decoder only.
    /// </summary>
    /// <param name="decoderPath">Path to the Mimi decoder ONNX model</param>
    /// <param name="config">Optional configuration for the Mimi model</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public Mimi(string decoderPath, MimiConfig? config = null, bool useGpu = false)
    {
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? MimiConfig.Default;

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "Mimi-Decoder", _decoderPath);

        var deviceConfig = useGpu ? DeviceConfiguration.CUDA(0) : DeviceConfiguration.CPU;

        _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
        {
            Device = deviceConfig,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            EnableMemoryPattern = true,
            IntraOpNumThreads = 0
        });

        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            OrtAllocatorType.ArenaAllocator,
            0,
            OrtMemType.Default);

        _decoderSession = _sessionManager.CreateSession(_decoderPath);
    }

    /// <summary>
    /// Initializes the ONNX Runtime inference sessions for encoder and decoder.
    /// </summary>
    private void InitializeSessions()
    {
        try
        {
            if (_encoderPath != null)
            {
                _encoderSession = _sessionManager.CreateSession(_encoderPath);
            }

            if (_decoderPath != null)
            {
                _decoderSession = _sessionManager.CreateSession(_decoderPath);
            }
        }
        catch (Exception ex)
        {
            throw new LoadException($"Error loading Mimi models: {ex.Message}", ex, "Mimi",
                _encoderPath ?? _decoderPath);
        }
    }

    /// <summary>
    /// Loads the model weights from the specified file path.
    /// </summary>
    /// <param name="path">Path to the ONNX model file</param>
    /// <exception cref="LoadException">Thrown when the model file is not found or loading fails</exception>
    public virtual void LoadWeights(string path)
    {
        if (!File.Exists(path))
            throw new LoadException($"ONNX model not found at {path}", "Mimi", path);

        try
        {
            var fileType = FileUtils.DetectFileType(path);

            if (fileType != ModelFileType.ONNX)
            {
                throw new LoadException(
                    $"File at {path} is not a valid ONNX model. Detected type: {fileType}", "Mimi", path);
            }

            InitializeSessions();
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load ONNX model from {path}: {ex.Message}", ex, "Mimi", path);
        }
    }

    #region Primary API - OrtValue-based (Recommended)

    /// <summary>
    /// Encodes audio using optimized OrtValue for zero-copy performance.
    /// This is the recommended encoding method.
    /// </summary>
    /// <param name="audio">Audio waveform as float array (24kHz sample rate)</param>
    /// <returns>OrtValue collection containing encoded audio codes with shape [batch, 32, codes_length]</returns>
    /// <exception cref="CodecException">Thrown when encoder is not initialized or encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IReadOnlyCollection<OrtValue> Encode(float[] audio)
    {
        if (_encoderSession == null)
            throw new CodecException(
                "Encoder not initialized. Use the constructor with encoderPath.",
                "Mimi",
                CodecOperation.Encoding);

        ArgumentNullException.ThrowIfNull(audio);

        // Create input tensor
        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, _config.AudioChannels, audio.Length]);

        // Create OrtValue from the tensor buffer
        using var inputOrtValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance,
            audioTensor.Buffer,
            new long[] { 1, _config.AudioChannels, audio.Length });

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
    /// Decodes audio from Mimi codes using optimized OrtValue for zero-copy performance.
    /// This is the recommended decoding method.
    /// </summary>
    /// <param name="codes">OrtValue collection containing encoded audio codes</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="CodecException">Thrown when decoder is not initialized or decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] Decode(IReadOnlyCollection<OrtValue> codes)
    {
        if (_decoderSession == null)
            throw new CodecException(
                "Decoder not initialized.",
                "Mimi",
                CodecOperation.Decoding);

        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));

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
    /// Encodes audio using the Mimi encoder (legacy tensor-based API).
    /// The encoder outputs a single tensor with shape [batch_size, num_quantizers=32, codes_length].
    /// Consider using Encode() for better performance.
    /// </summary>
    /// <param name="audio">Audio waveform as float array (24kHz sample rate)</param>
    /// <returns>Encoded audio codes tensor with shape [batch, 32, codes_length]</returns>
    /// <exception cref="CodecException">Thrown when encoder is not initialized or encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Tensor<long> EncodeAudio(float[] audio)
    {
        ArgumentNullException.ThrowIfNull(audio);

        if (_encoderSession == null)
        {
            throw new CodecException(
                "Encoder not initialized. Use the constructor with encoderPath.",
                "Mimi",
                CodecOperation.Encoding);
        }

        try
        {
            // Prepare input tensor - shape: [batch_size=1, channels=1, samples]
            var audioTensor = new DenseTensor<float>(new[] { 1, _config.AudioChannels, audio.Length });
            audio.AsSpan().CopyTo(audioTensor.Buffer.Span);

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)
            };

            // Run encoder inference
            using var results = _encoderSession.Run(inputs);

            if (results == null || !results.Any())
                throw new CodecException("Encoder returned no results", "Mimi", CodecOperation.Encoding);

            // Mimi encoder returns a single tensor: audio_codes [batch, num_quantizers=32, codes_length]
            return results[0].AsTensor<long>();
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error encoding audio: {ex.Message}", "Mimi", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Decodes audio from Mimi codes (legacy tensor-based API).
    /// Consider using Decode() for better performance.
    /// </summary>
    /// <param name="codes">Encoded audio codes tensor with shape [batch, 32, codes_length]</param>
    /// <returns>Reconstructed audio waveform as float enumerable</returns>
    /// <exception cref="CodecException">Thrown when decoder is not initialized or decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(Tensor<long> codes)
    {
        ArgumentNullException.ThrowIfNull(codes);

        if (_decoderSession == null)
        {
            throw new CodecException(
                "Decoder not initialized.",
                "Mimi",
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

            if (results == null || !results.Any())
                throw new CodecException("Decoder returned no results", "Mimi", CodecOperation.Decoding);

            return results[0].AsEnumerable<float>();
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error decoding audio: {ex.Message}", "Mimi", CodecOperation.Decoding, innerException: ex);
        }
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
    /// <returns>Reconstructed audio waveform</returns>
    public async Task<float[]> ProcessAudioFileAsync(string inputPath, string outputPath)
    {
        if (!File.Exists(inputPath))
            throw new LoadException($"Input audio file not found: {inputPath}", "Mimi-Input", inputPath);

        try
        {
            // Load audio using NAudio
            var audio = await LoadAudioAsync(inputPath, _config.SamplingRate);

            // Encode audio
            var codes = Encode(audio);

            // Decode audio
            var reconstructedAudio = Decode(codes);

            // Save reconstructed audio
            await SaveAudioAsync(outputPath, reconstructedAudio, _config.SamplingRate);

            return reconstructedAudio;
        }
        catch (Exception ex) when (ex is not CodecException and not LoadException)
        {
            throw new CodecException($"Error processing audio file: {ex.Message}", "Mimi", CodecOperation.Encoding, innerException: ex);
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
            ISampleProvider sampleProvider = audioFile;

            // Resample if necessary
            if (audioFile.WaveFormat.SampleRate != targetSampleRate)
            {
                sampleProvider = new WdlResamplingSampleProvider(sampleProvider, targetSampleRate);
            }

            // Convert to mono if necessary
            if (sampleProvider.WaveFormat.Channels > 1)
            {
                sampleProvider = sampleProvider.ToMono();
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