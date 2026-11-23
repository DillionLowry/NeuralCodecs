using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NAudio.Wave;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Utils;
using System.Collections.ObjectModel;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Implements the SNAC (Specialized Neural Audio Codec) model for efficient audio compression and
/// reconstruction. SNAC uses a hierarchical vector quantization approach with three levels of audio codes.
/// </summary>
public partial class SNAC : INeuralCodec
{
    private readonly SNACConfig _config;
    public IModelConfig Config => _config;

    // Input/Output tensor names
    private const string ENCODER_INPUT_NAME = "input_values";

    private const string ENCODER_OUTPUT_CODE0 = "audio_codes.0";
    private const string ENCODER_OUTPUT_CODE1 = "audio_codes.1";
    private const string ENCODER_OUTPUT_CODE2 = "audio_codes.2";
    private const string DECODER_OUTPUT_NAME = "audio_values";

    private readonly ReadOnlyCollection<string> _encoderOutputNames =
        new([ENCODER_OUTPUT_CODE0, ENCODER_OUTPUT_CODE1, ENCODER_OUTPUT_CODE2]);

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
    /// <param name="config">Optional SNAC configuration. If null, uses default configuration.</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public SNAC(string encoderPath, string decoderPath, SNACConfig? config = null, bool useGpu = false)
    {
        _encoderPath = encoderPath ?? throw new ArgumentNullException(nameof(encoderPath));
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? SNACConfig.SNAC44kHz;

        if (!File.Exists(_encoderPath))
            throw new LoadException($"Encoder model not found at: {_encoderPath}", "SNAC-Encoder", _encoderPath);

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "SNAC-Decoder", _decoderPath);

        var sessionOptions = new OnnxSessionManager.OnnxSessionOptions
        {
            Device = useGpu ? DeviceConfiguration.CUDA() : DeviceConfiguration.CPU,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = 0,
            EnableMemoryPattern = true,
            EnableCpuMemArena = true
        };

        _sessionManager = new OnnxSessionManager(sessionOptions);
        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
            0,
            OrtMemType.Default);

        InitializeSessions();
    }

    /// <summary>
    /// Initializes a new instance of the SNAC codec with decoder only.
    /// </summary>
    /// <param name="decoderPath">Path to the SNAC decoder ONNX model</param>
    /// <param name="config">Optional SNAC configuration. If null, uses default configuration.</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public SNAC(string decoderPath, SNACConfig? config = null, bool useGpu = false)
    {
        _encoderPath = null;
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? SNACConfig.SNAC44kHz;

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "SNAC-Decoder", _decoderPath);

        var sessionOptions = new OnnxSessionManager.OnnxSessionOptions
        {
            Device = useGpu ? DeviceConfiguration.CUDA() : DeviceConfiguration.CPU,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = 0,
            //EnableMemoryPattern = true,
            //EnableCpuMemArena = true
        };

        _sessionManager = new OnnxSessionManager(sessionOptions);
        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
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
    /// Loads the model weights from the specified file path.
    /// </summary>
    /// <param name="path">Path to the ONNX model file</param>
    /// <exception cref="LoadException">
    /// Thrown when the model file is not found or loading fails
    /// </exception>
    public virtual void LoadWeights(string path)
    {
        if (!File.Exists(path))
            throw new LoadException($"ONNX model not found at {path}", "SNAC", path);

        try
        {
            var fileType = FileUtils.DetectFileType(path);

            if (fileType != ModelFileType.ONNX)
            {
                throw new LoadException(
                    $"File at {path} is not a valid ONNX model. Detected type: {fileType}", "SNAC", path);
            }

            InitializeSessions();
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load ONNX model from {path}: {ex.Message}", ex, "SNAC", path);
        }
    }

    #region Primary API - OrtValue-based (Recommended)

    /// <summary>
    /// Encodes audio using optimized OrtValue for zero-copy performance. This is the recommended
    /// encoding method.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>OrtValue collection containing the three SNAC codebook levels</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IReadOnlyCollection<OrtValue> Encode(float[] audio)
    {
        ArgumentNullException.ThrowIfNull(audio);

        if (_encoderSession == null)
            throw new CodecException(
                "Encoder session not initialized. Use constructor with encoder path.",
                "SNAC",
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

        // Create RunOptions
        using var runOptions = new RunOptions();

        // Use OrtIoBinding for dynamic output shapes
        using var ioBinding = _encoderSession.CreateIoBinding();

        // Bind input
        ioBinding.BindInput(ENCODER_INPUT_NAME, inputOrtValue);

        // Bind outputs to device - auto-allocate on the appropriate device
        for (int i = 0; i < _encoderOutputNames.Count; i++)
        {
            ioBinding.BindOutputToDevice(_encoderOutputNames[i], outputMemoryInfos[i]);
        }

        // Run inference with IO binding
        _encoderSession.RunWithBinding(runOptions, ioBinding);

        // Get the output values - auto-allocated by ONNX Runtime
        return ioBinding.GetOutputValues();
    }

    /// <summary>
    /// Decodes audio from SNAC codes using optimized OrtValue for zero-copy performance. This is
    /// the recommended decoding method.
    /// </summary>
    /// <param name="codes">OrtValue collection containing the three SNAC codebook levels</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] Decode(IReadOnlyCollection<OrtValue> codes)
    {
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));

        if (_decoderSession == null)
            throw new CodecException(
                "Decoder session not initialized",
                "SNAC",
                CodecOperation.Decoding);

        // Get memory info for decoder output
        using var outputMemoryInfos = _decoderSession.GetMemoryInfosForOutputs();

        // Create RunOptions
        using var runOptions = new RunOptions();

        // Use OrtIoBinding for dynamic output shapes
        using var ioBinding = _decoderSession.CreateIoBinding();

        // Bind the encoder outputs as decoder inputs
        var codesList = codes.ToList();
        for (int i = 0; i < _encoderOutputNames.Count; i++)
        {
            ioBinding.BindInput(_encoderOutputNames[i], codesList[i]);
        }

        // Bind output to CPU memory
        ioBinding.BindOutputToDevice(DECODER_OUTPUT_NAME, _cpuMemoryInfo);

        // Run decoder inference with IO binding
        _decoderSession.RunWithBinding(runOptions, ioBinding);

        // Get the output values - auto-allocated by ONNX Runtime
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

    #endregion Primary API - OrtValue-based (Recommended)

    #region Legacy API - Tensor-based (For Compatibility)

    /// <summary>
    /// Encodes audio using the SNAC encoder (legacy tensor-based API). Consider using Encode() for
    /// better performance.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>List of encoded representations at different hierarchical levels</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public List<Tensor<long>> EncodeAudio(float[] audio)
    {
        ArgumentNullException.ThrowIfNull(audio);

        if (_encoderSession == null)
            throw new CodecException(
                "Encoder session not initialized. Use constructor with encoder path.",
                "SNAC",
                CodecOperation.Encoding);

        try
        {
            // Prepare input tensor - shape: [batch_size, channels, samples]
            var audioTensor = OnnxTensorUtils.CreateTensorFromFlat(audio, 1, 1, audio.Length);

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)
            };

            // Run encoder inference
            using var results = _encoderSession.Run(inputs);

            if (results == null || !results.Any())
                throw new CodecException(
                    "Encoder returned no results",
                    "SNAC",
                    CodecOperation.Encoding);

            return
            [
                results[0].AsTensor<long>(),
                results[1].AsTensor<long>(),
                results[2].AsTensor<long>()
            ];
        }
        catch (Exception ex) when (ex is not CodecException)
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
    /// Decodes audio from SNAC codes (legacy tensor-based API). Consider using Decode() for better performance.
    /// </summary>
    /// <param name="codes">List of encoded representations from the encoder</param>
    /// <returns>Reconstructed audio waveform as float enumerable</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(List<Tensor<long>> codes)
    {
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));

        if (_decoderSession == null)
            throw new CodecException(
                "Decoder session not initialized",
                "SNAC",
                CodecOperation.Decoding);

        if (codes.Count != 3)
            throw new ArgumentException($"SNAC requires exactly 3 code levels, got {codes.Count}", nameof(codes));

        try
        {
            var inputs = new List<NamedOnnxValue>(3)
            {
                NamedOnnxValue.CreateFromTensor(ENCODER_OUTPUT_CODE0, codes[0]),
                NamedOnnxValue.CreateFromTensor(ENCODER_OUTPUT_CODE1, codes[1]),
                NamedOnnxValue.CreateFromTensor(ENCODER_OUTPUT_CODE2, codes[2])
            };

            // Run decoder inference
            using var results = _decoderSession.Run(inputs);

            return results[0].AsEnumerable<float>();
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException(
                $"Failed to decode audio: {ex.Message}",
                "SNAC",
                CodecOperation.Decoding,
                null,
                ex);
        }
    }

    /// <summary>
    /// Decodes audio from SNAC codes (disposable collection variant).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> codes)
    {
        if (_decoderSession == null)
            throw new CodecException(
                "Decoder session not initialized",
                "SNAC",
                CodecOperation.Decoding);

        // Run decoder inference
        return (IEnumerable<float>)_decoderSession.Run(codes)[0].Value;
    }

    /// <summary>
    /// Encodes audio and returns disposable ONNX values.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IDisposableReadOnlyCollection<DisposableNamedOnnxValue> EncodeAudioOnnx(float[] audio)
    {
        if (_encoderSession == null)
            throw new CodecException(
                "Encoder session not initialized. Use constructor with encoder path.",
                "SNAC",
                CodecOperation.Encoding);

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

    #endregion Legacy API - Tensor-based (For Compatibility)

    #region Audio File Processing

    /// <summary>
    /// Processes an audio file through the complete encode-decode pipeline.
    /// </summary>
    /// <param name="inputPath">Path to input audio file</param>
    /// <param name="outputPath">Path to save reconstructed audio</param>
    /// <param name="targetSampleRate">Target sample rate for processing</param>
    /// <returns>Reconstructed audio as float array</returns>
    public async Task<float[]> ProcessAudioFileAsync(
        string inputPath, string outputPath, int targetSampleRate = 24000)
    {
        if (!File.Exists(inputPath))
            throw new LoadException($"Input audio file not found: {inputPath}", "SNAC-Input", inputPath);

        try
        {
            // Load audio
            var audio = await LoadAudioAsync(inputPath, targetSampleRate);

            // Encode audio
            var codes = Encode(audio);

            // Decode audio
            var reconstructedAudio = Decode(codes);

            // Save reconstructed audio
            await SaveAudioAsync(outputPath, reconstructedAudio, targetSampleRate);

            return reconstructedAudio;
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
    public async Task<float[]> LoadAudioAsync(string filePath, int targetSampleRate)
    {
        return await Task.Run(() =>
        {
            using var audioFile = new AudioFileReader(filePath);

            // Convert to target sample rate if necessary
            ISampleProvider sampleProvider = audioFile;
            if (audioFile.WaveFormat.SampleRate != targetSampleRate)
            {
                sampleProvider = new MediaFoundationResampler(audioFile, targetSampleRate).ToSampleProvider();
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

    #endregion Audio File Processing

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