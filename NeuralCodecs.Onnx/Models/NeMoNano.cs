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
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Implements the NeMo Nano neural audio codec with external padding support. This codec uses
/// bypassed internal padding to enable dynamic input/output shapes.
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
/// IMPORTANT: This implementation requires EXTERNAL PADDING of audio to complete frames. Audio must
/// be padded to multiples of samplesPerFrame before encoding.
/// </summary>
public class NeMoNano : INeuralCodec
{
    private readonly NeMoNanoConfig _config;
    public IModelConfig Config => _config;

    // Model parameters (set from config)
    private readonly int _samplesPerFrame;

    private readonly int _numCodebooks;
    private const int SAMPLE_RATE = 22050; // All variants use 22050 Hz

    // Input/Output names for the ONNX models (with bypassed padding)
    private const string ENCODER_INPUT_AUDIO = "audio";

    private const string ENCODER_INPUT_AUDIO_LEN = "audio_len";
    private const string ENCODER_OUTPUT_TOKENS = "tokens";
    private const string ENCODER_OUTPUT_LEN = "tokens_len";

    private const string DECODER_INPUT_TOKENS = "tokens";
    private const string DECODER_INPUT_TOKENS_LEN = "tokens_len";
    private const string DECODER_OUTPUT_AUDIO = "audio";
    private const string DECODER_OUTPUT_AUDIO_LEN = "audio_len";

    private readonly string? _encoderPath;
    private readonly string _decoderPath;
    private readonly OnnxSessionManager _sessionManager;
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
            throw new LoadException($"Encoder model not found at: {_encoderPath}", "NeMoNano-Encoder", _encoderPath);

        if (!File.Exists(_decoderPath))
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "NeMoNano-Decoder", _decoderPath);

        _config = config ?? NeMoNanoConfig.NeMoNano0_6Kbps;
        _samplesPerFrame = _config.SamplesPerFrame;
        _numCodebooks = _config.NumCodebooks;

        var deviceConfig = useGpu ? DeviceConfiguration.CUDA(0) : DeviceConfiguration.CPU;
        _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
        {
            Device = deviceConfig,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            EnableMemoryPattern = true,
            IntraOpNumThreads = 0
        });

        _cpuMemoryInfo = new OrtMemoryInfo(OrtMemoryInfo.allocatorCPU, OrtAllocatorType.ArenaAllocator, 0, OrtMemType.Default);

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
            throw new LoadException($"Decoder model not found at: {_decoderPath}", "NeMoNano-Decoder", _decoderPath);

        _config = config ?? NeMoNanoConfig.NeMoNano0_6Kbps;
        _samplesPerFrame = _config.SamplesPerFrame;
        _numCodebooks = _config.NumCodebooks;

        var deviceConfig = useGpu ? DeviceConfiguration.CUDA(0) : DeviceConfiguration.CPU;
        _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
        {
            Device = deviceConfig,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            EnableMemoryPattern = true,
            IntraOpNumThreads = 0
        });

        _cpuMemoryInfo = new OrtMemoryInfo(OrtMemoryInfo.allocatorCPU, OrtAllocatorType.ArenaAllocator, 0, OrtMemType.Default);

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

            _decoderSession = _sessionManager.CreateSession(_decoderPath);
        }
        catch (Exception ex)
        {
            throw new LoadException($"Error loading NeMo Nano models: {ex.Message}", ex, "NeMoNano",
                _encoderPath ?? _decoderPath);
        }
    }

    /// <summary>
    /// Loads the model weights from the specified file path.
    /// </summary>
    public virtual void LoadWeights(string path)
    {
        if (!File.Exists(path))
            throw new LoadException($"ONNX model not found at {path}", "NeMoNano", path);

        try
        {
            var fileType = FileUtils.DetectFileType(path);

            if (fileType != ModelFileType.ONNX)
            {
                throw new LoadException(
                    $"File at {path} is not a valid ONNX model. Detected type: {fileType}", "NeMoNano", path);
            }

            InitializeSessions();
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load ONNX model from {path}: {ex.Message}", ex, "NeMoNano", path);
        }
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
    /// Pads audio to complete frames (multiples of _samplesPerFrame). This is REQUIRED before
    /// encoding since the model has bypassed internal padding.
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

    #region Primary API - Standard Tensor-based (NeMoNano's natural format)

    /// <summary>
    /// Encodes audio to discrete tokens using the NeMo Nano encoder. Audio will be automatically
    /// padded to complete frames. This is the primary encoding method for NeMoNano.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>Tuple containing tokens tensor [batch, codebooks, frames] and frame count</returns>
    /// <exception cref="CodecException">
    /// Thrown when encoder is not initialized or encoding fails
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (Tensor<int> tokens, int frameCount) EncodeAudio(float[] audio)
    {
        if (_encoderSession == null)
            throw new CodecException(
                "Encoder not initialized. Use constructor with encoderPath.",
                "NeMoNano",
                CodecOperation.Encoding);

        ArgumentNullException.ThrowIfNull(audio);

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
    /// Decodes discrete tokens back to audio using the NeMo Nano decoder. This is the primary
    /// decoding method for NeMoNano.
    /// </summary>
    /// <param name="tokens">Discrete tokens tensor [batch, codebooks, frames]</param>
    /// <param name="frameCount">Number of frames to decode</param>
    /// <returns>Reconstructed audio waveform</returns>
    /// <exception cref="CodecException">
    /// Thrown when decoder is not initialized or decoding fails
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] DecodeAudio(Tensor<int> tokens, int frameCount)
    {
        if (_decoderSession == null)
            throw new CodecException(
                "Decoder not initialized.",
                "NeMoNano",
                CodecOperation.Decoding);

        ArgumentNullException.ThrowIfNull(tokens);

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
    /// Processes audio through the complete encode-decode pipeline. Returns the reconstructed audio
    /// with frame metadata.
    /// </summary>
    /// <param name="audio">Input audio waveform</param>
    /// <returns>Reconstructed audio waveform</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] Run(float[] audio)
    {
        if (_encoderSession == null)
            throw new CodecException(
                "Encoder not initialized. Use constructor with encoderPath.",
                "NeMoNano",
                CodecOperation.Encoding);

        var (tokens, frameCount) = EncodeAudio(audio);
        return DecodeAudio(tokens, frameCount);
    }

    #endregion Primary API - Standard Tensor-based (NeMoNano's natural format)

    #region Legacy API - For Consistency with Other Codecs

    /// <summary>
    /// Encodes audio (wrapper for consistency with other codec APIs). Returns encoded data, but
    /// note that NeMoNano requires frame count for decoding. Consider using EncodeAudio() directly
    /// for full control.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    [Obsolete("Use EncodeAudio() for NeMoNano as it returns necessary frame count")]
    public IReadOnlyCollection<OrtValue> Encode(float[] audio)
    {
        throw new NotSupportedException(
            "NeMoNano requires frame count for decoding. Use EncodeAudio() which returns (tokens, frameCount).");
    }

    /// <summary>
    /// Decodes audio (wrapper for consistency with other codec APIs).
    /// Note: NeMoNano's Decode requires frame count which is not available from generic OrtValue.
    /// Consider using DecodeAudio(tokens, frameCount) directly.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    [Obsolete("Use DecodeAudio(tokens, frameCount) for NeMoNano as it requires frame count")]
    public float[] Decode(IReadOnlyCollection<OrtValue> codes)
    {
        throw new NotSupportedException(
            "NeMoNano requires frame count for decoding. Use DecodeAudio(tokens, frameCount).");
    }

    /// <summary>
    /// Legacy async wrapper (for compatibility).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    [Obsolete("Use Run() instead")]
    public async Task<IEnumerable<float>> RunAsync(float[] audio)
    {
        return await Task.Run(() => Run(audio));
    }

    #endregion Legacy API - For Consistency with Other Codecs

    #region Audio File Processing

    /// <summary>
    /// Processes an audio file through the complete encode-decode pipeline.
    /// </summary>
    /// <param name="inputPath">Path to input audio file</param>
    /// <param name="outputPath">Path to save reconstructed audio</param>
    /// <param name="targetSampleRate">
    /// Target sample rate for processing (default: 22050Hz for NeMo Nano)
    /// </param>
    /// <returns>Reconstructed audio as float array</returns>
    public async Task<float[]> ProcessAudioFileAsync(
        string inputPath,
        string outputPath,
        int targetSampleRate = 22050)
    {
        if (_encoderSession == null)
            throw new CodecException(
                "Encoder not initialized. Use constructor with encoderPath.",
                "NeMoNano",
                CodecOperation.Encoding);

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
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error processing audio file: {ex.Message}", "NeMoNano", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Loads audio from a file and converts it to the target format.
    /// </summary>
    public async Task<float[]> LoadAudioAsync(string filePath, int targetSampleRate)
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
            _sessionManager?.Dispose();
            _cpuMemoryInfo?.Dispose();

            _disposed = true;
        }
    }
}