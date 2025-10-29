using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NAudio.Wave;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Onnx.Config;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Implements the NeMo Nano neural audio codec for efficient audio compression and reconstruction.
/// NeMo Nano is a lightweight codec operating at 22.05kHz with approximately 0.6kbps bitrate.
/// </summary>
public class NeMoNano : INeuralCodec
{
    private readonly NeMoNanoConfig _config;
    public IModelConfig Config => _config;

    // Input/Output names based on the ONNX export
    private const string ENCODER_INPUT_NAME = "audio";
    private const string ENCODER_OUTPUT_NAME = "encoded_audio";
    private const string DECODER_INPUT_NAME = "encoded_features";
    private const string DECODER_OUTPUT_NAME = "reconstructed_audio";

    private readonly string? _encoderPath;
    private readonly string _decoderPath;
    private readonly SessionOptions _sessionOptions;
    private InferenceSession? _encoderSession;
    private InferenceSession? _decoderSession;
    private OrtMemoryInfo _cpuMemoryInfo;
    private bool _disposed = false;

    /// <summary>
    /// Initializes a new instance of the NeMoNano codec with both encoder and decoder.
    /// </summary>
    /// <param name="encoderPath">Path to the NeMo Nano encoder ONNX model</param>
    /// <param name="decoderPath">Path to the NeMo Nano decoder ONNX model</param>
    /// <param name="config">Optional configuration. If null, uses default settings for 22.05kHz.</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public NeMoNano(string encoderPath, string decoderPath, NeMoNanoConfig? config = null, bool useGpu = false)
    {
        _encoderPath = encoderPath ?? throw new ArgumentNullException(nameof(encoderPath));
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? new NeMoNanoConfig();

        if (!File.Exists(_encoderPath))
            throw new FileNotFoundException($"Encoder model not found at: {_encoderPath}");

        if (!File.Exists(_decoderPath))
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        _sessionOptions = ConfigureSessionOptions(useGpu);
        _cpuMemoryInfo = CreateMemoryInfo();

        InitializeSessions();
    }

    /// <summary>
    /// Initializes a new instance of the NeMoNano codec with decoder only (for playback/decoding scenarios).
    /// </summary>
    /// <param name="decoderPath">Path to the NeMo Nano decoder ONNX model</param>
    /// <param name="config">Optional configuration. If null, uses default settings for 22.05kHz.</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public NeMoNano(string decoderPath, NeMoNanoConfig? config = null, bool useGpu = false)
    {
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));
        _config = config ?? new NeMoNanoConfig();

        if (!File.Exists(_decoderPath))
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        _sessionOptions = ConfigureSessionOptions(useGpu);
        _cpuMemoryInfo = CreateMemoryInfo();

        Console.WriteLine($"Loading NeMo Nano decoder from: {_decoderPath}");
        _decoderSession = new InferenceSession(_decoderPath, _sessionOptions);
        Console.WriteLine("NeMo Nano decoder loaded successfully");
    }

    /// <summary>
    /// Configures session options with performance optimizations.
    /// </summary>
    private SessionOptions ConfigureSessionOptions(bool useGpu)
    {
        var options = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = 0, // Auto-detect optimal thread count
            EnableMemoryPattern = true
        };

        Console.WriteLine("Configured ONNX Runtime with automatic thread optimization");
        ConfigureExecutionProviders(options, useGpu);

        return options;
    }

    /// <summary>
    /// Creates memory info for tensor allocation.
    /// </summary>
    private OrtMemoryInfo CreateMemoryInfo()
    {
        return new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            _sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
            0,
            OrtMemType.Default);
    }

    /// <summary>
    /// Configures the execution providers for ONNX Runtime sessions.
    /// </summary>
    private void ConfigureExecutionProviders(SessionOptions options, bool useGpu)
    {
        if (!useGpu)
        {
            Console.WriteLine("Using CPU execution provider");
            options.EnableCpuMemArena = true;
            return;
        }

        var availableProviders = OrtEnv.Instance().GetAvailableProviders();
        Console.WriteLine($"Available execution providers: {string.Join(", ", availableProviders)}");

        if (availableProviders.Contains("CUDAExecutionProvider"))
        {
            options.AppendExecutionProvider_CUDA();
            Console.WriteLine("Using CUDA execution provider for GPU acceleration");
        }
        else if (availableProviders.Contains("DmlExecutionProvider"))
        {
            var dmlOptions = new Dictionary<string, string>
            {
                { "disable_metacommands", "1" }
            };
            try
            {
                options.AppendExecutionProvider("DML", dmlOptions);
                Console.WriteLine("Using DirectML execution provider for GPU acceleration (optimized)");
            }
            catch
            {
                options.AppendExecutionProvider_DML();
                Console.WriteLine("Using DirectML execution provider for GPU acceleration");
            }
        }
        else
        {
            Console.WriteLine("GPU acceleration requested but not available, using CPU");
            options.EnableCpuMemArena = true;
        }
    }

    /// <summary>
    /// Loads the model weights from the specified file path.
    /// </summary>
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
            if (_encoderPath != null)
            {
                Console.WriteLine($"Loading NeMo Nano encoder from: {_encoderPath}");
                _encoderSession = new InferenceSession(_encoderPath, _sessionOptions);
            }

            Console.WriteLine($"Loading NeMo Nano decoder from: {_decoderPath}");
            _decoderSession = new InferenceSession(_decoderPath, _sessionOptions);

            Console.WriteLine("NeMo Nano models loaded successfully");
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Error loading NeMo Nano models: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Encodes audio using the NeMo Nano encoder.
    /// The encoder expects mono audio at 22.05kHz sample rate.
    /// Input shape: [batch_size, num_samples]
    /// Output shape: [batch_size, embedding_dim, num_frames] where embedding_dim=16
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>Encoded audio features tensor</returns>
    /// <exception cref="InvalidOperationException">Thrown when encoder is not initialized</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Tensor<float> EncodeAudio(float[] audio)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder not initialized. Use constructor with encoderPath.");

        if (audio == null)
            throw new ArgumentNullException(nameof(audio));

        // NeMo encoder expects shape: [batch_size, num_samples]
        var audioTensor = new DenseTensor<float>(new[] { 1, audio.Length });
        audio.AsSpan().CopyTo(audioTensor.Buffer.Span);

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)
        };

        // Run encoder inference
        using var results = _encoderSession.Run(inputs);
        return results[0].AsTensor<float>();
    }

    /// <summary>
    /// Encodes audio and returns ONNX values for efficient pipeline processing.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IDisposableReadOnlyCollection<DisposableNamedOnnxValue> EncodeAudioOnnx(float[] audio)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder not initialized. Use constructor with encoderPath.");

        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, audio.Length]);
        return _encoderSession.Run([NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)]);
    }

    /// <summary>
    /// Encodes audio using IO binding for optimal performance with dynamic shapes.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public OrtValue EncodeAudioWithBinding(float[] audio)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder not initialized. Use constructor with encoderPath.");

        if (audio == null)
            throw new ArgumentNullException(nameof(audio));

        // Create input tensor
        var audioTensor = new DenseTensor<float>(audio.AsMemory<float>(), [1, audio.Length]);

        // Create OrtValue from the tensor buffer
        using var inputOrtValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance,
            audioTensor.Buffer,
            new long[] { 1, audio.Length });

        // Get memory info for output
        using var outputMemoryInfos = _encoderSession.GetMemoryInfosForOutputs();

        // Create RunOptions
        using var runOptions = new RunOptions();

        // Use OrtIoBinding for dynamic output shapes
        using var ioBinding = _encoderSession.CreateIoBinding();

        // Bind input
        ioBinding.BindInput(ENCODER_INPUT_NAME, inputOrtValue);

        // Bind output to device - auto-allocate
        ioBinding.BindOutputToDevice(ENCODER_OUTPUT_NAME, outputMemoryInfos[0]);

        // Run inference
        _encoderSession.RunWithBinding(runOptions, ioBinding);

        // Get the output value
        var outputValues = ioBinding.GetOutputValues();
        return outputValues[0];
    }

    /// <summary>
    /// Decodes audio from encoded features using the NeMo Nano decoder.
    /// Input shape: [batch_size, embedding_dim, num_frames]
    /// Output shape: [batch_size, num_samples]
    /// </summary>
    /// <param name="encodedFeatures">Encoded features tensor from encoder</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(Tensor<float> encodedFeatures)
    {
        if (encodedFeatures == null)
            throw new ArgumentNullException(nameof(encodedFeatures));

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(DECODER_INPUT_NAME, encodedFeatures)
        };

        // Run decoder inference
        using var results = _decoderSession!.Run(inputs);
        return results[0].AsEnumerable<float>();
    }

    /// <summary>
    /// Decodes audio from ONNX values (for pipeline processing).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> encodedFeatures)
    {
        if (encodedFeatures == null || encodedFeatures.Count == 0)
            throw new ArgumentException("Encoded features cannot be null or empty", nameof(encodedFeatures));

        // Run decoder inference
        return _decoderSession!.Run(encodedFeatures)[0].AsEnumerable<float>();
    }

    /// <summary>
    /// Decodes audio using IO binding for optimal performance.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeAudioWithBinding(OrtValue encodedFeatures)
    {
        if (encodedFeatures == null)
            throw new ArgumentNullException(nameof(encodedFeatures));

        // Get memory info for decoder output
        using var outputMemoryInfos = _decoderSession!.GetMemoryInfosForOutputs();

        // Create RunOptions
        using var runOptions = new RunOptions();

        // Use OrtIoBinding for dynamic output shapes
        using var ioBinding = _decoderSession.CreateIoBinding();

        // Bind the encoder output as decoder input
        ioBinding.BindInput(DECODER_INPUT_NAME, encodedFeatures);

        // Bind output to CPU memory
        ioBinding.BindOutputToDevice(DECODER_OUTPUT_NAME, _cpuMemoryInfo);

        // Run decoder inference
        _decoderSession.RunWithBinding(runOptions, ioBinding);

        // Get the output values
        using var outputValues = ioBinding.GetOutputValues();
        
        // Extract the reconstructed audio
        return outputValues[0].GetTensorMutableDataAsSpan<float>().ToArray();
    }

    /// <summary>
    /// Processes audio through the complete encode-decode pipeline.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> Run(float[] audio)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder not initialized. Use constructor with encoderPath.");

        var encoded = EncodeAudio(audio);
        return DecodeAudio(encoded);
    }

    /// <summary>
    /// Processes audio through the complete encode-decode pipeline (async variant for compatibility).
    /// Note: This is not truly async as ONNX Runtime inference is synchronous.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> RunAsync(float[] audio)
    {
        return Run(audio);
    }

    /// <summary>
    /// Processes an audio file through the complete encode-decode pipeline.
    /// </summary>
    /// <param name="inputPath">Path to input audio file</param>
    /// <param name="outputPath">Path to save reconstructed audio</param>
    /// <param name="targetSampleRate">Target sample rate for processing (default: 22050Hz for NeMo Nano)</param>
    /// <returns>Reconstructed audio as float array</returns>
    public async Task<float[]> ProcessAudioFileAsync(
        string inputPath, 
        string outputPath, 
        int targetSampleRate = 22050)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder not initialized. Use constructor with encoderPath.");

        if (!File.Exists(inputPath))
            throw new FileNotFoundException($"Input audio file not found: {inputPath}");

        try
        {
            Console.WriteLine($"Loading audio from: {inputPath}");

            // Load audio
            var audio = await LoadAudioAsync(inputPath, targetSampleRate);

            Console.WriteLine($"Original audio length: {audio.Length} samples, Sample rate: {targetSampleRate}Hz");
            Console.WriteLine($"Duration: {audio.Length / (double)targetSampleRate:F2} seconds");

            // Encode audio
            Console.WriteLine("Encoding audio...");
            var encStartTime = DateTime.UtcNow;

            var encodedFeatures = EncodeAudioWithBinding(audio);

            var encodeTime = DateTime.UtcNow - encStartTime;
            Console.WriteLine($"Encoding completed in {encodeTime.TotalMilliseconds:F1}ms");

            // Decode audio
            Console.WriteLine("Decoding audio...");
            var decStartTime = DateTime.UtcNow;

            var reconstructedAudio = DecodeAudioWithBinding(encodedFeatures);

            var decodeTime = DateTime.UtcNow - decStartTime;
            Console.WriteLine($"Decoding completed in {decodeTime.TotalMilliseconds:F1}ms");

            // Save reconstructed audio
            Console.WriteLine($"Saving reconstructed audio to: {outputPath}");
            await SaveAudioAsync(outputPath, reconstructedAudio, targetSampleRate);

            // Calculate metrics
            var originalSize = audio.Length * sizeof(float);
            var encodedShape = encodedFeatures.GetTensorTypeAndShape();
            var encodedElements = encodedShape.Shape.Aggregate(1L, (a, b) => a * b);
            var compressedSize = encodedElements * sizeof(float);
            var compressionRatio = compressedSize > 0 ? (double)originalSize / compressedSize : 0;

            Console.WriteLine($"\nCompression Statistics:");
            Console.WriteLine($"  Original size: {originalSize / 1024.0:F1} KB");
            Console.WriteLine($"  Encoded size: {compressedSize / 1024.0:F1} KB");
            Console.WriteLine($"  Compression ratio: {compressionRatio:F2}:1");
            Console.WriteLine($"  Encoded shape: [{string.Join(", ", encodedShape.Shape)}]");

            return reconstructedAudio;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Error processing audio file: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loads audio from a file and converts it to the target format.
    /// </summary>
    private async Task<float[]> LoadAudioAsync(string filePath, int targetSampleRate)
    {
        return await Task.Run(() =>
        {
            using var audioFile = new AudioFileReader(filePath);

            // Convert to target sample rate if necessary
            ISampleProvider sampleProvider = audioFile;
            if (audioFile.WaveFormat.SampleRate != targetSampleRate)
            {
                Console.WriteLine($"Resampling from {audioFile.WaveFormat.SampleRate}Hz to {targetSampleRate}Hz");
                sampleProvider = new MediaFoundationResampler(audioFile, targetSampleRate).ToSampleProvider();
            }

            // Convert to mono if necessary
            if (sampleProvider.WaveFormat.Channels > 1)
            {
                Console.WriteLine("Converting to mono");
                sampleProvider = sampleProvider.ToMono();
            }

            // Read all samples
            var samples = new List<float>();
            var buffer = new float[1024];
            int samplesRead;

            while ((samplesRead = sampleProvider.Read(buffer, 0, buffer.Length)) > 0)
            {
                samples.AddRange(buffer.Take(samplesRead));
            }

            return samples.ToArray();
        });
    }

    /// <summary>
    /// Saves audio data to a WAV file.
    /// </summary>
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
            throw new InvalidOperationException("Decoder not initialized");

        if (_encoderSession != null)
        {
            var encoderMeta = _encoderSession.ModelMetadata;
            Console.WriteLine("\nEncoder Model Metadata:");
            Console.WriteLine($"  Producer: {encoderMeta.ProducerName ?? "Unknown"}");
            Console.WriteLine($"  Version: {encoderMeta.Version}");
            Console.WriteLine($"  Description: {encoderMeta.Description ?? "No description"}");
        }

        var decoderMeta = _decoderSession.ModelMetadata;
        Console.WriteLine("\nDecoder Model Metadata:");
        Console.WriteLine($"  Producer: {decoderMeta.ProducerName ?? "Unknown"}");
        Console.WriteLine($"  Version: {decoderMeta.Version}");
        Console.WriteLine($"  Description: {decoderMeta.Description ?? "No description"}");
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
