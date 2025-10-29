using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Onnx.Config;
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
    private readonly SessionOptions _sessionOptions;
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
            throw new FileNotFoundException($"Encoder model not found at: {_encoderPath}");

        if (!File.Exists(_decoderPath))
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        // Configure session options
        _sessionOptions = ConfigureSessionOptions();
        ConfigureExecutionProviders(useGpu);

        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            _sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
            0,
            OrtMemType.Default);

        // Initialize sessions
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
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        // Configure session options
        _sessionOptions = ConfigureSessionOptions();
        ConfigureExecutionProviders(useGpu);

        _cpuMemoryInfo = new OrtMemoryInfo(
            OrtMemoryInfo.allocatorCPU,
            _sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
            0,
            OrtMemType.Default);

        // Initialize decoder session only
        Console.WriteLine($"Loading Mimi decoder from: {_decoderPath}");
        _decoderSession = new InferenceSession(_decoderPath, _sessionOptions);
    }

    /// <summary>
    /// Configures the session options for ONNX Runtime.
    /// </summary>
    private SessionOptions ConfigureSessionOptions()
    {
        var options = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = 0, // Auto-detect optimal thread count
            EnableMemoryPattern = true
        };

        Console.WriteLine("Configured ONNX Runtime with automatic thread optimization");
        return options;
    }

    /// <summary>
    /// Configures the execution providers for ONNX Runtime sessions.
    /// </summary>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    private void ConfigureExecutionProviders(bool useGpu)
    {
        if (!useGpu)
        {
            Console.WriteLine("Using CPU execution provider");
            _sessionOptions.EnableCpuMemArena = true;
            return;
        }

        var availableProviders = OrtEnv.Instance().GetAvailableProviders();
        Console.WriteLine($"Available execution providers: {string.Join(", ", availableProviders)}");

        if (availableProviders.Contains("CUDAExecutionProvider"))
        {
            _sessionOptions.AppendExecutionProvider_CUDA();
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
                _sessionOptions.AppendExecutionProvider("DML", dmlOptions);
                Console.WriteLine("Using DirectML execution provider for GPU acceleration (optimized)");
            }
            catch
            {
                _sessionOptions.AppendExecutionProvider_DML();
                Console.WriteLine("Using DirectML execution provider for GPU acceleration");
            }
        }
        else
        {
            Console.WriteLine("GPU acceleration requested but not available, using CPU");
            _sessionOptions.EnableCpuMemArena = true;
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
                Console.WriteLine($"Loading Mimi encoder from: {_encoderPath}");
                _encoderSession = new InferenceSession(_encoderPath, _sessionOptions);
            }

            if (_decoderPath != null)
            {
                Console.WriteLine($"Loading Mimi decoder from: {_decoderPath}");
                _decoderSession = new InferenceSession(_decoderPath, _sessionOptions);
            }

            Console.WriteLine("Mimi models loaded successfully");
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Error loading Mimi models: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loads the model weights from the specified file path.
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
    /// Encodes audio using the Mimi encoder.
    /// The encoder outputs a single tensor with shape [batch_size, num_quantizers=32, codes_length].
    /// </summary>
    /// <param name="audio">Audio waveform as float array (24kHz sample rate)</param>
    /// <returns>Encoded audio codes tensor with shape [batch, 32, codes_length]</returns>
    /// <exception cref="InvalidOperationException">Thrown when encoder is not initialized</exception>
    public Tensor<long> EncodeAudio(float[] audio)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder not initialized. Use the constructor with encoderPath.");

        if (audio == null)
            throw new ArgumentNullException(nameof(audio));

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
            throw new InvalidOperationException("Encoder returned no results");

        // Mimi encoder returns a single tensor: audio_codes [batch, num_quantizers=32, codes_length]
        return results[0].AsTensor<long>();
    }

    /// <summary>
    /// Decodes audio from Mimi codes using the decoder.
    /// </summary>
    /// <param name="codes">Encoded audio codes tensor with shape [batch, 32, codes_length]</param>
    /// <returns>Reconstructed audio waveform as float enumerable</returns>
    /// <exception cref="InvalidOperationException">Thrown when decoder is not initialized</exception>
    public IEnumerable<float> DecodeAudio(Tensor<long> codes)
    {
        if (_decoderSession == null)
            throw new InvalidOperationException("Decoder not initialized.");

        if (codes == null)
            throw new ArgumentNullException(nameof(codes));

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(DECODER_INPUT_NAME, codes)
        };

        // Run decoder inference
        using var results = _decoderSession.Run(inputs);

        if (results == null || !results.Any())
            throw new InvalidOperationException("Decoder returned no results");

        return results[0].AsEnumerable<float>();
    }

    /// <summary>
    /// Runs the complete encode-decode pipeline.
    /// </summary>
    /// <param name="audio">Input audio waveform</param>
    /// <returns>Reconstructed audio waveform</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> Run(float[] audio)
    {
        var codes = EncodeAudio(audio);
        return DecodeAudio(codes);
    }

    /// <summary>
    /// Runs the complete encode-decode pipeline asynchronously.
    /// </summary>
    /// <param name="audio">Input audio waveform</param>
    /// <returns>Reconstructed audio waveform</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> RunAsync(float[] audio)
    {
        return Run(audio); // Synchronous implementation for now
    }

    /// <summary>
    /// Encodes audio using OrtValue for optimized memory handling with dynamic shapes.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>OrtValue collection containing encoded audio codes</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IReadOnlyCollection<OrtValue> EncodeAudioWithBinding(float[] audio)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder not initialized. Use the constructor with encoderPath.");

        if (audio == null)
            throw new ArgumentNullException(nameof(audio));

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
    /// Decodes audio using OrtValue for optimized memory handling.
    /// </summary>
    /// <param name="codes">OrtValue collection containing encoded audio codes</param>
    /// <returns>Reconstructed audio waveform as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeAudioWithBinding(IReadOnlyCollection<OrtValue> codes)
    {
        if (_decoderSession == null)
            throw new InvalidOperationException("Decoder not initialized.");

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
        var outputTensor = outputValues[0];
        
        // Get tensor shape: [batch=1, channels=1, samples]
        var shape = outputTensor.GetTensorTypeAndShape().Shape;
        var totalElements = outputTensor.GetTensorMutableDataAsSpan<float>();
        
        Console.WriteLine($"Decoder output tensor shape: [{string.Join(", ", shape)}]");
        Console.WriteLine($"Decoder output total elements: {totalElements.Length}");
        
        // Extract just the audio samples (remove batch and channel dimensions)
        // Shape is [1, 1, samples], so we need to skip the first 2 dimensions
        if (shape.Length == 3 && shape[0] == 1 && shape[1] == 1)
        {
            // Just return the samples directly - they're already a flat array
            return totalElements.ToArray();
        }
        else if (shape.Length == 2 && shape[0] == 1)
        {
            // Shape is [1, samples] - also just return as-is
            return totalElements.ToArray();
        }
        else
        {
            // Unexpected shape - return all data but log warning
            Console.WriteLine($"Warning: Unexpected decoder output shape: [{string.Join(", ", shape)}]");
            return totalElements.ToArray();
        }
    }

    /// <summary>
    /// Processes an audio file through the complete encode-decode pipeline.
    /// </summary>
    /// <param name="inputPath">Path to input audio file</param>
    /// <param name="outputPath">Path to save reconstructed audio</param>
    /// <returns>Reconstructed audio waveform</returns>
    public async Task<float[]> ProcessAudioFileAsync(string inputPath, string outputPath)
    {
        if (!File.Exists(inputPath))
            throw new FileNotFoundException($"Input audio file not found: {inputPath}");

        try
        {
            Console.WriteLine($"Loading audio from: {inputPath}");

            // Load audio using NAudio
            var audio = await LoadAudioAsync(inputPath, _config.SamplingRate);

            Console.WriteLine($"Original audio length: {audio.Length} samples, Sample rate: {_config.SamplingRate}Hz");
            Console.WriteLine($"Duration: {audio.Length / (double)_config.SamplingRate:F2} seconds");

            // Encode audio
            Console.WriteLine("Encoding audio...");
            var encStartTime = DateTime.UtcNow;
            var codes = EncodeAudioWithBinding(audio);
            var encodeTime = DateTime.UtcNow - encStartTime;
            Console.WriteLine($"Encoding completed in {encodeTime.TotalMilliseconds:F1}ms");

            // Decode audio
            Console.WriteLine("Decoding audio...");
            var decStartTime = DateTime.UtcNow;
            var reconstructedAudio = DecodeAudioWithBinding(codes);
            var decodeTime = DateTime.UtcNow - decStartTime;
            Console.WriteLine($"Decoding completed in {decodeTime.TotalMilliseconds:F1}ms");

            Console.WriteLine($"Reconstructed audio length: {reconstructedAudio.Length} samples");
            Console.WriteLine($"Total processing time: {(encodeTime + decodeTime).TotalMilliseconds:F1}ms");

            // Save reconstructed audio
            Console.WriteLine($"Saving reconstructed audio to: {outputPath}");
            await SaveAudioAsync(outputPath, reconstructedAudio, _config.SamplingRate);

            Console.WriteLine("Audio processing completed successfully");
            return reconstructedAudio;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error processing audio file: {ex.Message}");
            throw;
        }
    }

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
            ISampleProvider sampleProvider = audioFile;

            Console.WriteLine($"Input file: {audioFile.WaveFormat.Channels} channels, {audioFile.WaveFormat.SampleRate}Hz");

            // Resample if necessary
            if (audioFile.WaveFormat.SampleRate != targetSampleRate)
            {
                sampleProvider = new WdlResamplingSampleProvider(sampleProvider, targetSampleRate);
                Console.WriteLine($"Resampled to {targetSampleRate}Hz");
            }

            // Convert to mono if necessary
            if (sampleProvider.WaveFormat.Channels > 1)
            {
                sampleProvider = sampleProvider.ToMono();
                Console.WriteLine($"Converted to mono");
            }

            // Read all samples
            var samples = new List<float>();
            var buffer = new float[audioFile.WaveFormat.SampleRate];
            int samplesRead;

            while ((samplesRead = sampleProvider.Read(buffer, 0, buffer.Length)) > 0)
            {
                samples.AddRange(buffer.Take(samplesRead));
            }

            Console.WriteLine($"Loaded {samples.Count} samples (mono, {targetSampleRate}Hz)");
            return samples.ToArray();
        });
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
    /// Saves audio data to a WAV file.
    /// </summary>
    /// <param name="filePath">Output file path</param>
    /// <param name="audio">Audio data</param>
    /// <param name="sampleRate">Sample rate</param>
    private async Task SaveAudioAsync(string filePath, float[] audio, int sampleRate)
    {
        await Task.Run(() =>
        {
            Console.WriteLine($"Saving audio: {audio.Length} samples, {sampleRate}Hz, 1 channel (mono)");
            var waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);
            Console.WriteLine($"Wave format: {waveFormat.BitsPerSample} bits/sample, {waveFormat.Channels} channels");
            using var writer = new WaveFileWriter(filePath, waveFormat);
            writer.WriteSamples(audio, 0, audio.Length);
            Console.WriteLine($"File written: {new FileInfo(filePath).Length} bytes");
        });
    }

    /// <summary>
    /// Saves audio data to a WAV file (public wrapper).
    /// </summary>
    /// <param name="filePath">Output file path</param>
    /// <param name="audio">Audio data</param>
    /// <param name="sampleRate">Sample rate</param>
    public async Task SaveAudioAsyncPublic(string filePath, float[] audio, int sampleRate) =>
        await SaveAudioAsync(filePath, audio, sampleRate);

    /// <summary>
    /// Gets metadata information about the loaded models.
    /// </summary>
    public void GetModelMetadata()
    {
        Console.WriteLine("\n=== Mimi Model Metadata ===");

        if (_encoderSession != null)
        {
            var encoderMeta = _encoderSession.ModelMetadata;
            Console.WriteLine("\nEncoder Model:");
            Console.WriteLine($"  Producer: {encoderMeta.ProducerName ?? "Unknown"}");
            Console.WriteLine($"  Version: {encoderMeta.Version}");
            Console.WriteLine($"  Description: {encoderMeta.Description ?? "No description"}");
        }

        if (_decoderSession != null)
        {
            var decoderMeta = _decoderSession.ModelMetadata;
            Console.WriteLine("\nDecoder Model:");
            Console.WriteLine($"  Producer: {decoderMeta.ProducerName ?? "Unknown"}");
            Console.WriteLine($"  Version: {decoderMeta.Version}");
            Console.WriteLine($"  Description: {decoderMeta.Description ?? "No description"}");
        }

        Console.WriteLine("\nConfiguration:");
        Console.WriteLine($"  Sample Rate: {_config.SamplingRate} Hz");
        Console.WriteLine($"  Frame Rate: {_config.FrameRate} Hz");
        Console.WriteLine($"  Num Quantizers: {_config.NumQuantizers}");
        Console.WriteLine($"  Codebook Size: {_config.CodebookSize}");
        Console.WriteLine($"  Audio Channels: {_config.AudioChannels}");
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
