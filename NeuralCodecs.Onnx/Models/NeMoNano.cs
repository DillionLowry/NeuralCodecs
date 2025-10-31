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
/// Implements the NeMo Nano neural audio codec with external padding support.
/// This codec uses bypassed internal padding to enable dynamic input/output shapes.
/// 
/// Supported Variants:
/// - 0.6kbps @ 12.5fps: 4 codebooks, 1764 samples/frame (4032 tokens, for fine-tuning)
/// - 1.78kbps @ 12.5fps: 13 codebooks, 1764 samples/frame (2016 tokens, recommended)
/// - 1.89kbps @ 21.5fps: 8 codebooks, 1024 samples/frame (2016 tokens, best with Magpie TTS)
/// 
/// Common Features:
/// - Sample Rate: 22,050 Hz (all variants)
/// - Dynamic input/output shapes
/// - Finite Scalar Quantization (FSQ)
/// 
/// IMPORTANT: This implementation requires EXTERNAL PADDING of audio to complete frames.
/// Audio must be padded to multiples of samplesPerFrame before encoding.
/// </summary>
public class NeMoNano : INeuralCodec
{
    private readonly NeMoNanoConfig _config;
    public IModelConfig Config => _config;

    // Model parameters (set from config)
    private int _samplesPerFrame;
    private int _numCodebooks;
    private const int SAMPLE_RATE = 22050; // All variants use 22050 Hz

    // Input/Output names for the ONNX models (with bypassed padding)
    private const string ENCODER_INPUT_AUDIO = "audio";
    private const string ENCODER_INPUT_AUDIO_LEN = "audio_len";
    private const string ENCODER_OUTPUT_TOKENS = "encoded_tokens";
    private const string ENCODER_OUTPUT_LEN = "encoded_len";

    private const string DECODER_INPUT_TOKENS = "encoded_tokens";
    private const string DECODER_INPUT_TOKENS_LEN = "tokens_len";
    private const string DECODER_OUTPUT_AUDIO = "reconstructed_audio";
    private const string DECODER_OUTPUT_AUDIO_LEN = "audio_len";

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
    /// <param name="config">Configuration for the specific variant (default: 0.6kbps)</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public NeMoNano(string encoderPath, string decoderPath, NeMoNanoConfig? config = null, bool useGpu = false)
    {
        _encoderPath = encoderPath ?? throw new ArgumentNullException(nameof(encoderPath));
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));

        if (!File.Exists(_encoderPath))
            throw new FileNotFoundException($"Encoder model not found at: {_encoderPath}");

        if (!File.Exists(_decoderPath))
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        _config = config ?? NeMoNanoConfig.NeMoNano0_6Kbps;
        _samplesPerFrame = _config.SamplesPerFrame;
        _numCodebooks = _config.NumCodebooks;

        _sessionOptions = ConfigureSessionOptions(useGpu);
        _cpuMemoryInfo = CreateMemoryInfo();

        InitializeSessions();
    }

    /// <summary>
    /// Initializes a new instance of the NeMoNano codec with decoder only (for playback/decoding scenarios).
    /// </summary>
    /// <param name="decoderPath">Path to the NeMo Nano decoder ONNX model</param>
    /// <param name="config">Configuration for the specific variant (default: 0.6kbps)</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public NeMoNano(string decoderPath, NeMoNanoConfig? config = null, bool useGpu = false)
    {
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));

        if (!File.Exists(_decoderPath))
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        _config = config ?? NeMoNanoConfig.NeMoNano0_6Kbps;
        _samplesPerFrame = _config.SamplesPerFrame;
        _numCodebooks = _config.NumCodebooks;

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
    /// Pads audio to complete frames (multiples of _samplesPerFrame).
    /// This is REQUIRED before encoding since the model has bypassed internal padding.
    /// </summary>
    /// <param name="audio">Input audio samples</param>
    /// <returns>Tuple of (padded audio, original length, number of frames)</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (float[] paddedAudio, int originalLength, int numFrames) PadAudioToFrames(float[] audio)
    {
        int originalLength = audio.Length;
        int numFrames = (originalLength + _samplesPerFrame - 1) / _samplesPerFrame; // Round up
        int paddedLength = numFrames * _samplesPerFrame;

        if (paddedLength == originalLength)
        {
            // Already aligned to frame boundaries
            return (audio, originalLength, numFrames);
        }

        // Pad with zeros
        var paddedAudio = new float[paddedLength];
        Array.Copy(audio, paddedAudio, originalLength);

        return (paddedAudio, originalLength, numFrames);
    }

    /// <summary>
    /// Creates a NeMo Nano codec instance for a specific variant.
    /// </summary>
    /// <param name="encoderPath">Path to encoder ONNX model</param>
    /// <param name="decoderPath">Path to decoder ONNX model</param>
    /// <param name="variant">Variant identifier (e.g., "0.6kbps", "1.78kbps", "1.89kbps")</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    /// <returns>Configured NeMo Nano codec instance</returns>
    public static NeMoNano FromVariant(string encoderPath, string decoderPath, string variant, bool useGpu = false)
    {
        var config = NeMoNanoConfig.FromVariant(variant);
        return new NeMoNano(encoderPath, decoderPath, config, useGpu);
    }

    /// <summary>
    /// Encodes audio to discrete tokens using the NeMo Nano encoder.
    /// Audio will be automatically padded to complete frames.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>Tuple containing tokens tensor [batch, codebooks, frames] and frame count</returns>
    /// <exception cref="InvalidOperationException">Thrown when encoder is not initialized</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (Tensor<int> tokens, int frameCount) EncodeAudio(float[] audio)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder not initialized. Use constructor with encoderPath.");

        if (audio == null)
            throw new ArgumentNullException(nameof(audio));

        // Pad audio to complete frames
        var (paddedAudio, originalLength, numFrames) = PadAudioToFrames(audio);

        Console.WriteLine($"Encoding: {originalLength} samples → {paddedAudio.Length} samples ({numFrames} frames)");

        // Create input tensors
        // audio: [batch=1, samples]
        var audioTensor = new DenseTensor<float>(new[] { 1, paddedAudio.Length });
        paddedAudio.AsSpan().CopyTo(audioTensor.Buffer.Span);

        // audio_len: [batch=1]
        var audioLenTensor = new DenseTensor<long>(new[] { 1 });
        audioLenTensor[0] = paddedAudio.Length;

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_AUDIO, audioTensor),
            NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_AUDIO_LEN, audioLenTensor)
        };

        // Run encoder inference
        using var results = _encoderSession.Run(inputs);

        // Extract results
        // encoded_tokens: [batch, codebooks=4, frames] - int32
        var tokensTensor = results.First(r => r.Name == ENCODER_OUTPUT_TOKENS).AsTensor<int>();
        
        // encoded_len: [batch] - int64
        var encodedLenTensor = results.First(r => r.Name == ENCODER_OUTPUT_LEN).AsTensor<long>();
        int frameCount = (int)encodedLenTensor[0];

        Console.WriteLine($"Encoded to {frameCount} frames, token shape: [{string.Join(", ", tokensTensor.Dimensions.ToArray())}]");

        return (tokensTensor, frameCount);
    }

    /// <summary>
    /// Decodes discrete tokens back to audio using the NeMo Nano decoder.
    /// </summary>
    /// <param name="tokens">Discrete tokens tensor [batch, codebooks, frames]</param>
    /// <param name="frameCount">Number of frames to decode</param>
    /// <returns>Reconstructed audio waveform</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeAudio(Tensor<int> tokens, int frameCount)
    {
        if (_decoderSession == null)
            throw new InvalidOperationException("Decoder not initialized.");

        if (tokens == null)
            throw new ArgumentNullException(nameof(tokens));

        Console.WriteLine($"Decoding {frameCount} frames...");

        // Create tokens_len tensor: [batch=1]
        var tokensLenTensor = new DenseTensor<long>(new[] { 1 });
        tokensLenTensor[0] = frameCount;

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(DECODER_INPUT_TOKENS, tokens),
            NamedOnnxValue.CreateFromTensor(DECODER_INPUT_TOKENS_LEN, tokensLenTensor)
        };

        // Run decoder inference
        using var results = _decoderSession.Run(inputs);

        // Extract reconstructed audio
        // reconstructed_audio: [batch, samples] - float32
        var audioTensor = results.First(r => r.Name == DECODER_OUTPUT_AUDIO).AsTensor<float>();
        
        // audio_len: [batch] - int64
        var audioLenTensor = results.First(r => r.Name == DECODER_OUTPUT_AUDIO_LEN).AsTensor<long>();
        int audioLength = (int)audioLenTensor[0];

        Console.WriteLine($"Decoded to {audioLength} samples");

        // Convert to array
        var audio = new float[audioLength];
        for (int i = 0; i < audioLength; i++)
        {
            audio[i] = audioTensor[0, i];
        }

        return audio;
    }

    /// <summary>
    /// Processes audio through the complete encode-decode pipeline.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> Run(float[] audio)
    {
        if (_encoderSession == null)
            throw new InvalidOperationException("Encoder not initialized. Use constructor with encoderPath.");

        var (tokens, frameCount) = EncodeAudio(audio);
        return DecodeAudio(tokens, frameCount);
    }

    /// <summary>
    /// Async version of the complete encode-decode pipeline.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public async Task<IEnumerable<float>> RunAsync(float[] audio)
    {
        return await Task.Run(() => Run(audio));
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

            var (tokens, frameCount) = EncodeAudio(audio);

            var encodeTime = DateTime.UtcNow - encStartTime;
            Console.WriteLine($"Encoding completed in {encodeTime.TotalMilliseconds:F1}ms");

            // Decode audio
            Console.WriteLine("Decoding audio...");
            var decStartTime = DateTime.UtcNow;

            var reconstructedAudio = DecodeAudio(tokens, frameCount);

            var decodeTime = DateTime.UtcNow - decStartTime;
            Console.WriteLine($"Decoding completed in {decodeTime.TotalMilliseconds:F1}ms");

            // Save reconstructed audio
            Console.WriteLine($"Saving reconstructed audio to: {outputPath}");
            await SaveAudioAsync(outputPath, reconstructedAudio, targetSampleRate);

            // Calculate metrics
            var originalSize = audio.Length * sizeof(float);
            var compressedSize = frameCount * _numCodebooks * sizeof(int);
            var compressionRatio = compressedSize > 0 ? (double)originalSize / compressedSize : 0;

            Console.WriteLine($"\nCompression Statistics:");
            Console.WriteLine($"  Original size: {originalSize / 1024.0:F1} KB");
            Console.WriteLine($"  Compressed size: {compressedSize / 1024.0:F1} KB");
            Console.WriteLine($"  Compression ratio: {compressionRatio:F2}:1");
            Console.WriteLine($"  Frames: {frameCount}, Codebooks: {_numCodebooks}");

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
