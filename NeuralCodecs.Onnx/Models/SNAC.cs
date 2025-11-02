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
/// Implements the SNAC (Specialized Neural Audio Codec) model for efficient audio compression and reconstruction.
/// SNAC uses a hierarchical vector quantization approach with three levels of audio codes.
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
            throw new LoadException($"Encoder model not found at: {_encoderPath}");

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}");

        // Configure session manager with device settings
        var sessionOptions = new OnnxSessionManager.OnnxSessionOptions
        {
            Device = useGpu ? DeviceConfiguration.CUDA() : DeviceConfiguration.CPU,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = 0, // Auto-detect
            EnableMemoryPattern = true,
            EnableCpuMemArena = true
        };

        _sessionManager = new OnnxSessionManager(sessionOptions);
        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
            0,
            OrtMemType.Default);

        // Initialize sessions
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
            throw new LoadException($"Decoder model not found at: {_decoderPath}");

        // Configure session manager with device settings
        var sessionOptions = new OnnxSessionManager.OnnxSessionOptions
        {
            Device = useGpu ? DeviceConfiguration.CUDA() : DeviceConfiguration.CPU,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = 0, // Auto-detect
            EnableMemoryPattern = true,
            EnableCpuMemArena = true
        };

        _sessionManager = new OnnxSessionManager(sessionOptions);
        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
            0,
            OrtMemType.Default);

        // Initialize decoder session only
        _decoderSession = _sessionManager.CreateSession(_decoderPath);
    }
    /// <summary>
    /// Loads the model weights from the specified file path.
    /// </summary>
    /// <param name="path">Path to the ONNX model file</param>
    /// <exception cref="LoadException">Thrown when the model file is not found or loading fails</exception>
    public virtual void LoadWeights(string path)
    {
        if (!File.Exists(path))
            throw new LoadException($"ONNX model not found at {path}");

        try
        {
            var fileType = FileUtils.DetectFileType(path);

            if (fileType != ModelFileType.ONNX)
            {
                throw new LoadException(
                    $"File at {path} is not a valid ONNX model. Detected type: {fileType}");
            }

            InitializeSessions();
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load ONNX model from {path}: {ex.Message}", ex);
        }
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
            throw new LoadException($"Error loading SNAC models: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Encodes audio using the SNAC encoder.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>List of encoded representations at different hierarchical levels</returns>
    /// <exception cref="CodecException">Thrown when encoding fails</exception>
    public List<Tensor<long>> EncodeAudio(float[] audio)
    {
        if (audio == null)
            throw new ArgumentNullException(nameof(audio));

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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> Run(float[] audio)
    {
        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, 1, audio.Length]);
        return DecodeAudio(EncodeAudio(audio));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> RunAsync(float[] audio)
    {
        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, 1, audio.Length]);
        return DecodeAudio(EncodeAudio(audio));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IDisposableReadOnlyCollection<DisposableNamedOnnxValue> EncodeAudioOnnx(float[] audio)
    {
        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, 1, audio.Length]);

        // Run encoder inference
        return _encoderSession!.Run([NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)]);
    }

    /// <summary>
    /// Decodes audio from SNAC codes using the decoder.
    /// </summary>
    /// <param name="codes">List of encoded representations from the encoder</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    /// <exception cref="CodecException">Thrown when decoding fails</exception>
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IReadOnlyCollection<OrtValue> EncodeAudioWithBinding(float[] audio)
    {
        if (audio == null)
            throw new ArgumentNullException(nameof(audio));

        // Create input tensor
        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, 1, audio.Length]);

        // Create OrtValue from the tensor buffer
        using var inputOrtValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance,
            audioTensor.Buffer,
            new long[] { 1, 1, audio.Length });

        // Get memory info for outputs - this is needed for proper allocation
        using var outputMemoryInfos = _encoderSession!.GetMemoryInfosForOutputs();

        // Create RunOptions
        using var runOptions = new RunOptions();

        // Use OrtIoBinding for dynamic output shapes
        // This allows ONNX Runtime to allocate outputs automatically since we don't know the shape ahead of time
        using var ioBinding = _encoderSession.CreateIoBinding();

        // Bind input
        ioBinding.BindInput(ENCODER_INPUT_NAME, inputOrtValue);

        // Bind outputs to device - this tells ONNX Runtime to auto-allocate on the appropriate device
        for (int i = 0; i < _encoderOutputNames.Count; i++)
        {
            ioBinding.BindOutputToDevice(_encoderOutputNames[i], outputMemoryInfos[i]);
        }

        // Run inference asynchronously with IO binding
        // RunWithBindingAndNames auto-allocates outputs for dynamic shapes
        _encoderSession.RunWithBinding(runOptions, ioBinding);

        // Get the output values - these are owned by ONNX Runtime and auto-allocated
        return ioBinding.GetOutputValues();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeAudioWithBinding(IReadOnlyCollection<OrtValue> codes)
    {
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));

        // Get memory info for decoder output
        using var outputMemoryInfos = _decoderSession!.GetMemoryInfosForOutputs();

        // Create RunOptions
        using var runOptions = new RunOptions();

        // Use OrtIoBinding for dynamic output shapes
        // The decoder output length may differ slightly from input due to padding/stride
        using var ioBinding = _decoderSession.CreateIoBinding();

        // Bind the encoder outputs as decoder inputs
        var codesList = codes.ToList();
        for (int i = 0; i < _encoderOutputNames.Count; i++)
        {
            ioBinding.BindInput(_encoderOutputNames[i], codesList[i]);
        }

        // Bind output to CPU memory
        ioBinding.BindOutputToDevice(DECODER_OUTPUT_NAME, _cpuMemoryInfo);

        // Run decoder inference asynchronously with IO binding
        _decoderSession.RunWithBinding(runOptions, ioBinding);

        // Get the output values - auto-allocated by ONNX Runtime
        using var outputValues = ioBinding.GetOutputValues();
        // Extract the reconstructed audio
        return outputValues[0].GetTensorMutableDataAsSpan<float>().ToArray();
    }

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
            throw new LoadException($"Input audio file not found: {inputPath}");

        try
        {
            // Load audio
            var audio = await LoadAudioAsync(inputPath, targetSampleRate);

            // Encode audio
            var codes = EncodeAudioWithBinding(audio);

            // Decode audio
            var reconstructedAudio = DecodeAudioWithBinding(codes);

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
    /// Loads audio from a file and converts it to the target format (public wrapper).
    /// </summary>
    /// <param name="filePath">Path to the audio file</param>
    /// <param name="targetSampleRate">Target sample rate</param>
    /// <returns>Audio data as float array</returns>
    public async Task<float[]> LoadAudioAsyncPublic(string filePath, int targetSampleRate) =>
        await LoadAudioAsync(filePath, targetSampleRate);

    /// <summary>
    /// Saves audio data to a WAV file (public wrapper).
    /// </summary>
    /// <param name="filePath">Output file path</param>
    /// <param name="audio">Audio data</param>
    /// <param name="sampleRate">Sample rate</param>
    public async Task SaveAudioAsyncPublic(string filePath, float[] audio, int sampleRate) =>
        await SaveAudioAsync(filePath, audio, sampleRate);

    /// <summary>
    /// Loads audio from a file and converts it to the target format.
    /// </summary>
    /// <param name="filePath">Path to the audio file</param>
    /// <param name="targetSampleRate">Target sample rate</param>
    /// <returns>Audio data as float array</returns>
    private async Task<float[]> LoadAudioAsync(string filePath, int targetSampleRate)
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

            while ((samplesRead = sampleProvider.Read(buffer, 0, buffer.Length)) > 0)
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
    private async Task SaveAudioAsync(string filePath, float[] audio, int sampleRate)
    {
        await Task.Run(() =>
        {
            var waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);

            using var writer = new WaveFileWriter(filePath, waveFormat);
            writer.WriteSamples(audio, 0, audio.Length);
        });
    }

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