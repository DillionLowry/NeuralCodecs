using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NAudio.Wave;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Onnx;
using NeuralCodecs.Onnx.Config;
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
    private readonly SessionOptions _sessionOptions;
    private InferenceSession? _encoderSession;
    private InferenceSession? _decoderSession;
    private OrtMemoryInfo _cpuMemoryInfo;
    private bool _disposed = false;

    /// <summary>
    /// Initializes a new instance of the DAC Audio Processor class.
    /// </summary>
    /// <param name="encoderPath">Path to the DAC encoder ONNX model</param>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    /// <param name="config">Optional DAC configuration. If null, uses default 16kHz config</param>
    public DAC(string encoderPath, string decoderPath, bool useGpu = false, DACConfig? config = null)
    {
        _encoderPath = encoderPath ?? throw new ArgumentNullException(nameof(encoderPath));
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? DACConfig.DAC16kHz;

        if (!File.Exists(_encoderPath))
            throw new FileNotFoundException($"Encoder model not found at: {_encoderPath}");

        if (!File.Exists(_decoderPath))
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        // Configure session options with performance optimizations
        _sessionOptions = new SessionOptions();
        _sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        
        // Let ONNX Runtime auto-configure threads (0 = auto-detect optimal count)
        _sessionOptions.IntraOpNumThreads = 0;

        // Enable memory optimizations
        _sessionOptions.EnableMemoryPattern = true;

        Console.WriteLine($"Configured ONNX Runtime with automatic thread optimization for DAC");

        // Configure execution providers
        ConfigureExecutionProviders(useGpu);

        _cpuMemoryInfo = new OrtMemoryInfo(OrtMemoryInfo.allocatorCPU, 
            _sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator, 
            0, OrtMemType.Default);

        // Initialize sessions
        InitializeSessions();
    }

    /// <summary>
    /// Initializes a decoder-only DAC instance for inference.
    /// </summary>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    /// <param name="config">Optional DAC configuration. If null, uses default 16kHz config</param>
    public DAC(string decoderPath, bool useGpu = false, DACConfig? config = null)
    {
        _encoderPath = null;
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? DACConfig.DAC16kHz;

        if (!File.Exists(_decoderPath))
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        // Configure session options with performance optimizations
        _sessionOptions = new SessionOptions();
        _sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        _sessionOptions.IntraOpNumThreads = 0;
        _sessionOptions.EnableMemoryPattern = true;

        Console.WriteLine($"Configured ONNX Runtime with automatic thread optimization for DAC decoder-only");

        // Configure execution providers
        ConfigureExecutionProviders(useGpu);

        _cpuMemoryInfo = new OrtMemoryInfo(OrtMemoryInfo.allocatorCPU, 
            _sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator, 
            0, OrtMemType.Default);

        // Initialize decoder session only
        Console.WriteLine($"Loading DAC decoder from: {_decoderPath}");
        _decoderSession = new InferenceSession(_decoderPath, _sessionOptions);
    }

    /// <summary>
    /// Configures the execution providers for ONNX Runtime sessions.
    /// </summary>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    private void ConfigureExecutionProviders(bool useGpu)
    {
        if (!useGpu)
        {
            Console.WriteLine("Using CPU execution provider for DAC");
            _sessionOptions.EnableCpuMemArena = true;
            return;
        }

        var availableProviders = OrtEnv.Instance().GetAvailableProviders();
        Console.WriteLine($"Available execution providers: {string.Join(", ", availableProviders)}");

        if (availableProviders.Contains("CUDAExecutionProvider"))
        {
            _sessionOptions.AppendExecutionProvider_CUDA();
            Console.WriteLine("Using CUDA execution provider for DAC GPU acceleration");
        }
        else if (availableProviders.Contains("DmlExecutionProvider"))
        {
            // DirectML configuration for optimal performance
            var dmlOptions = new Dictionary<string, string>
            {
                { "disable_metacommands", "1" }
            };
            try
            {
                _sessionOptions.AppendExecutionProvider("DML", dmlOptions);
                Console.WriteLine("Using DirectML execution provider for DAC GPU acceleration (optimized)");
            }
            catch
            {
                _sessionOptions.AppendExecutionProvider_DML();
                Console.WriteLine("Using DirectML execution provider for DAC GPU acceleration");
            }
        }
        else
        {
            Console.WriteLine("GPU acceleration requested but not available for DAC, using CPU");
            _sessionOptions.EnableCpuMemArena = true;
        }
    }

    /// <summary>
    /// Loads the model weights from the specified file path
    /// </summary>
    /// <param name="path">Path to the ONNX model file</param>
    /// <exception cref="FileNotFoundException">Thrown when the model file is not found</exception>
    /// <exception cref="InvalidOperationException">Thrown when loading fails</exception>
    public virtual void LoadWeights(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"ONNX model not found at {path}", path);

        try
        {
            var fileType = FileUtils.DetectFileType(path);

            if (fileType != ModelFileType.ONNX)
            {
                throw new InvalidOperationException(
                    $"File at {path} is not a valid ONNX model. Detected type: {fileType}");
            }

            InitializeSessions();
        }
        catch (Exception ex) when (ex is not FileNotFoundException and not InvalidOperationException)
        {
            throw new InvalidOperationException($"Failed to load ONNX model from {path}: {ex.Message}", ex);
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
                Console.WriteLine($"Loading DAC encoder from: {_encoderPath}");
                _encoderSession = new InferenceSession(_encoderPath, _sessionOptions);
            }

            Console.WriteLine($"Loading DAC decoder from: {_decoderPath}");
            _decoderSession = new InferenceSession(_decoderPath, _sessionOptions);

            Console.WriteLine("DAC models loaded successfully");
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Error loading DAC models: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Encodes audio using the DAC encoder.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>Encoded audio codes tensor</returns>
    public Tensor<long> EncodeAudio(float[] audio)
    {
        if (audio == null)
            throw new ArgumentNullException(nameof(audio));

        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder session not initialized. Use constructor with encoder path.");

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
        ArgumentNullException.ThrowIfNull(results, "Encoder results are null");

        return results[0].AsTensor<long>();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> Run(float[] audio)
    {
        return DecodeAudio(EncodeAudio(audio));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> RunAsync(float[] audio)
    {
        return DecodeAudio(EncodeAudio(audio));
    }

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
    /// Decodes audio from DAC codes using the decoder.
    /// </summary>
    /// <param name="codes">Encoded audio codes from the encoder</param>
    /// <returns>Reconstructed audio waveform as float enumerable</returns>
    public IEnumerable<float> DecodeAudio(Tensor<long> codes)
    {
        if (codes == null)
            throw new ArgumentException("Codes cannot be null", nameof(codes));

        if (_decoderSession == null)
            throw new InvalidOperationException("Decoder session not initialized.");

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(DECODER_INPUT_NAME, codes)
        };

        Console.WriteLine($"Preparing DAC decoder input with codes shape: {string.Join("x", codes.Dimensions.ToArray())}");

        // Run decoder inference
        using var results = _decoderSession.Run(inputs);
        return results[0].AsEnumerable<float>();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> codes)
    {
        if (_decoderSession == null)
            throw new InvalidOperationException("Decoder session not initialized.");

        // Run decoder inference
        return (IEnumerable<float>)_decoderSession.Run(codes)[0].Value;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IReadOnlyCollection<OrtValue> EncodeAudioWithBinding(float[] audio)
    {
        if (audio == null)
            throw new ArgumentNullException(nameof(audio));

        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder session not initialized. Use constructor with encoder path.");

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

        // Bind output to device - auto-allocate on the appropriate device
        ioBinding.BindOutputToDevice(ENCODER_OUTPUT_NAME, outputMemoryInfos[0]);

        // Run inference with IO binding
        _encoderSession.RunWithBinding(runOptions, ioBinding);

        // Get the output values - auto-allocated by ONNX Runtime
        return ioBinding.GetOutputValues();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeAudioWithBinding(IReadOnlyCollection<OrtValue> codes)
    {
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));

        if (_decoderSession == null)
            throw new InvalidOperationException("Decoder session not initialized.");

        // Get memory info for decoder output
        using var outputMemoryInfos = _decoderSession.GetMemoryInfosForOutputs();

        // Create RunOptions
        using var runOptions = new RunOptions();

        // Use OrtIoBinding for dynamic output shapes
        using var ioBinding = _decoderSession.CreateIoBinding();

        // Bind the encoder output as decoder input
        var codesList = codes.ToList();
        ioBinding.BindInput(DECODER_INPUT_NAME, codesList[0]);

        // Bind output to CPU memory
        ioBinding.BindOutputToDevice(DECODER_OUTPUT_NAME, _cpuMemoryInfo);

        // Run decoder inference with IO binding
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
    /// <param name="targetSampleRate">Target sample rate for processing (uses config sample rate if null)</param>
    /// <returns>Reconstructed audio as float array</returns>
    public async Task<float[]> ProcessAudioFileAsync(
        string inputPath, string outputPath, int? targetSampleRate = null)
    {
        if (!File.Exists(inputPath))
            throw new FileNotFoundException($"Input audio file not found: {inputPath}");

        var sampleRate = targetSampleRate ?? _config.SampleRate;

        try
        {
            Console.WriteLine($"Loading audio from: {inputPath}");

            // Load audio using NAudio
            var audio = await LoadAudioAsync(inputPath, sampleRate);

            Console.WriteLine($"Original audio length: {audio.Length} samples, Sample rate: {sampleRate}Hz");
            Console.WriteLine($"Duration: {audio.Length / (double)sampleRate:F2} seconds");

            // Encode audio
            Console.WriteLine("Encoding audio with DAC...");
            var encStartTime = DateTime.UtcNow;

            var codes = EncodeAudioWithBinding(audio);

            var encodeTime = DateTime.UtcNow - encStartTime;
            Console.WriteLine($"DAC encoding completed in {encodeTime.TotalMilliseconds:F1}ms");

            // Decode audio
            Console.WriteLine("Decoding audio with DAC...");
            var decStartTime = DateTime.UtcNow;

            var reconstructedAudio = DecodeAudioWithBinding(codes);

            var decodeTime = DateTime.UtcNow - decStartTime;
            Console.WriteLine($"DAC decoding completed in {decodeTime.TotalMilliseconds:F1}ms");

            // Save reconstructed audio
            Console.WriteLine($"Saving reconstructed audio to: {outputPath}");
            await SaveAudioAsync(outputPath, reconstructedAudio, sampleRate);

            Console.WriteLine($"DAC processing completed. Total time: {(encodeTime + decodeTime).TotalMilliseconds:F1}ms");

            // Cleanup
            foreach (var ortValue in codes)
            {
                ortValue?.Dispose();
            }

            return reconstructedAudio;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Error processing audio file: {ex.Message}", ex);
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
            var sampleProvider = audioFile.ToSampleProvider();

            // Check sample rate compatibility
            if (audioFile.WaveFormat.SampleRate != targetSampleRate)
            {
                Console.WriteLine($"Warning: Input audio sample rate ({audioFile.WaveFormat.SampleRate}Hz) differs from target ({targetSampleRate}Hz).");
                Console.WriteLine("For best results, ensure input audio matches the model's expected sample rate.");
                // Note: Advanced resampling would require additional NAudio packages
            }

            // Convert to mono if needed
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
                for (int i = 0; i < samplesRead; i++)
                {
                    samples.Add(buffer[i]);
                }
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
    public void GetModelMetadata()
    {
        if (_decoderSession == null)
            throw new InvalidOperationException("Models not initialized");

        var decoderMeta = _decoderSession.ModelMetadata;

        if (_encoderSession != null)
        {
            var encoderMeta = _encoderSession.ModelMetadata;
            Console.WriteLine("\nDAC Encoder Model Metadata:");
            Console.WriteLine($"  Producer: {encoderMeta.ProducerName ?? "Unknown"}");
            Console.WriteLine($"  Version: {encoderMeta.Version}");
            Console.WriteLine($"  Description: {encoderMeta.Description ?? "No description"}");
        }

        Console.WriteLine("\nDAC Decoder Model Metadata:");
        Console.WriteLine($"  Producer: {decoderMeta.ProducerName ?? "Unknown"}");
        Console.WriteLine($"  Version: {decoderMeta.Version}");
        Console.WriteLine($"  Description: {decoderMeta.Description ?? "No description"}");

        Console.WriteLine($"\nDAC Configuration:");
        Console.WriteLine($"  Sample Rate: {_config.SampleRate}Hz");
        Console.WriteLine($"  Codebook Size: {_config.CodebookSize}");
        Console.WriteLine($"  Number of Codebooks: {_config.NumCodebooks}");
        Console.WriteLine($"  Codebook Dimension: {_config.CodebookDim}");
        Console.WriteLine($"  Downsampling Ratios: [{string.Join(", ", _config.DownsamplingRatios)}]");
        Console.WriteLine($"  Upsampling Ratios: [{string.Join(", ", _config.UpsamplingRatios)}]");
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
            _sessionOptions?.Dispose();
            _cpuMemoryInfo?.Dispose();

            _disposed = true;
        }
    }
}