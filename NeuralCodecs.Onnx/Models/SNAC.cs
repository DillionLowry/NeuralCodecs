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
/// Implements a neural audio codec that combines encoding, quantization, and decoding
/// for efficient audio compression and reconstruction.
/// </summary>
public partial class SNAC : INeuralCodec
{
    private readonly SNACConfig _config;
    public IModelConfig Config => _config;
    private const string ENCODER_INPUT_NAME = "input_values";

    private const string ENCODER_OUTPUT_CODE0 = "audio_codes.0";
    private const string ENCODER_OUTPUT_CODE1 = "audio_codes.1";
    private const string ENCODER_OUTPUT_CODE2 = "audio_codes.2";
    private const string DECODER_OUTPUT_NAME = "audio_values";

    private readonly ReadOnlyCollection<string> _encoderOutputNames =
        new([ENCODER_OUTPUT_CODE0, ENCODER_OUTPUT_CODE1, ENCODER_OUTPUT_CODE2]);

    private readonly string _encoderPath;
    private readonly string _decoderPath;
    private readonly SessionOptions _sessionOptions;
    private InferenceSession? _encoderSession;
    private InferenceSession? _decoderSession;
    private OrtMemoryInfo _cpuMemoryInfo;
    private bool _disposed = false;


    /// <summary>
    /// Initializes a new instance of the SNACAudioProcessor class.
    /// </summary>
    /// <param name="encoderPath">Path to the SNAC encoder ONNX model</param>
    /// <param name="decoderPath">Path to the SNAC decoder ONNX model</param>
    /// <param name="useGpu">Whether to use GPU acceleration if available</param>
    public SNAC(string encoderPath, string decoderPath, bool useGpu = false)
    {
        _encoderPath = encoderPath ?? throw new ArgumentNullException(nameof(encoderPath));
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));

        if (!File.Exists(_encoderPath))
            throw new FileNotFoundException($"Encoder model not found at: {_encoderPath}");

        if (!File.Exists(_decoderPath))
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        // Configure session options with performance optimizations
        _sessionOptions = new SessionOptions();
        _sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        //_sessionOptions.ExecutionMode = ExecutionMode.ORT_PARALLEL;

        // Let ONNX Runtime auto-configure threads (0 = auto-detect optimal count)
        _sessionOptions.IntraOpNumThreads = 0;

        // Enable memory optimizations
        _sessionOptions.EnableMemoryPattern = true;
        //_sessionOptions.EnableProfiling = false;
        //_sessionOptions.EnableCpuMemArena = true;

        Console.WriteLine($"Configured ONNX Runtime with automatic thread optimization");

        // Configure execution providers
        ConfigureExecutionProviders(useGpu);

        _cpuMemoryInfo = new OrtMemoryInfo(OrtMemoryInfo.allocatorCPU, _sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);

        // Initialize sessions
        InitializeSessions();
    }
    public SNAC(string decoderPath, bool useGpu = false)
    {
        _decoderPath = decoderPath ?? throw new ArgumentNullException(nameof(decoderPath));

        if (!File.Exists(_decoderPath))
            throw new FileNotFoundException($"Decoder model not found at: {_decoderPath}");

        // Configure session options with performance optimizations
        _sessionOptions = new SessionOptions();
        _sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        //_sessionOptions.ExecutionMode = ExecutionMode.ORT_PARALLEL;

        // Let ONNX Runtime auto-configure threads (0 = auto-detect optimal count)
        _sessionOptions.IntraOpNumThreads = 0;

        // Enable memory optimizations
        _sessionOptions.EnableMemoryPattern = true;
        //_sessionOptions.EnableProfiling = false;
        //_sessionOptions.EnableCpuMemArena = true;

        Console.WriteLine($"Configured ONNX Runtime with automatic thread optimization");

        // Configure execution providers
        ConfigureExecutionProviders(useGpu);

        _cpuMemoryInfo = new OrtMemoryInfo(OrtMemoryInfo.allocatorCPU, _sessionOptions.EnableCpuMemArena ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);

        // Initialize sessions
        Console.WriteLine($"Loading SNAC decoder from: {_decoderPath}");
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
            // DirectML often has high overhead for small models - disable for better performance
            var dmlOptions = new Dictionary<string, string>
          {
              // Disable metacommands which can add overhead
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
            Console.WriteLine($"Loading SNAC encoder from: {_encoderPath}");
            _encoderSession = new InferenceSession(_encoderPath, _sessionOptions);

            Console.WriteLine($"Loading SNAC decoder from: {_decoderPath}");
            _decoderSession = new InferenceSession(_decoderPath, _sessionOptions);

            Console.WriteLine("SNAC models loaded successfully");
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Error loading SNAC models: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Encodes audio using the SNAC encoder.
    /// </summary>
    /// <param name="audio">Audio waveform as float array</param>
    /// <returns>List of encoded representations at different hierarchical levels</returns>
    public List<Tensor<long>> EncodeAudio(float[] audio)
    {
        if (audio == null)
        {
            throw new ArgumentNullException(nameof(audio));
        }
        // Prepare input tensor - assuming input shape [batch_size, channels, samples]
        var audioTensor = new DenseTensor<float>(new[] { 1, 1, audio.Length });

        // Optimized: Use Span<T> for fast memory copy instead of element-by-element indexing
        audio.AsSpan().CopyTo(audioTensor.Buffer.Span);

        //Console.WriteLine($"Using input name: '{ENCODER_INPUT_NAME}'");
        //Console.WriteLine($"Input tensor shape: {string.Join("x", audioTensor.Dimensions.ToArray())}");

        var inputs = new List<NamedOnnxValue>
      {
          NamedOnnxValue.CreateFromTensor(ENCODER_INPUT_NAME, audioTensor)
      };

        // Run encoder inference
        using var results = _encoderSession?.Run(inputs);

        ArgumentNullException.ThrowIfNull(results, "Encoder results are null");
        // Optimized: Avoid LINQ and create list directly with known output count
        return
        [
            results[0].AsTensor<long>(),
          results[1].AsTensor<long>(),
          results[2].AsTensor<long>()
        ];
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
    public IEnumerable<float> DecodeAudio(List<Tensor<long>> codes)
    {
        if (codes == null || codes.Count == 0)
            throw new ArgumentException("Codes cannot be null or empty", nameof(codes));

        // Optimized: Use known input names instead of dynamic lookup
        var inputs = new List<NamedOnnxValue>(3)
          {
              NamedOnnxValue.CreateFromTensor(ENCODER_OUTPUT_CODE0, codes[0]),
              NamedOnnxValue.CreateFromTensor(ENCODER_OUTPUT_CODE1, codes[1]),
              NamedOnnxValue.CreateFromTensor(ENCODER_OUTPUT_CODE2, codes[2])
          };

        Console.WriteLine($"Preparing decoder inputs with {codes.Count} codes");

        // Run decoder inference
        using var results = _decoderSession.Run(inputs);

        return results[0].AsEnumerable<float>();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IEnumerable<float> DecodeAudio(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> codes)
    {
        // Run decoder inference
        return (IEnumerable<float>)_decoderSession!.Run(codes)[0].Value;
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
    /// <returns>Tuple containing reconstructed audio and encoded representations</returns>
    public async Task<float[]> ProcessAudioFileAsync(
        string inputPath, string outputPath, int targetSampleRate = 24000)
    {
        if (!File.Exists(inputPath))
            throw new FileNotFoundException($"Input audio file not found: {inputPath}");

        try
        {
            Console.WriteLine($"Loading audio from: {inputPath}");

            // Load audio using NAudio
            var audio = await LoadAudioAsync(inputPath, targetSampleRate);

            Console.WriteLine($"Original audio length: {audio.Length} samples, Sample rate: {targetSampleRate}Hz");
            Console.WriteLine($"Duration: {audio.Length / (double)targetSampleRate:F2} seconds");

            // Encode audio
            Console.WriteLine("Encoding audio onnx...");
            var encStartTime = DateTime.UtcNow;

            //var codes = EncodeAudio(audio);
            var codes = EncodeAudioWithBinding(audio);

            var encodeTime = DateTime.UtcNow - encStartTime;

            Console.WriteLine($"Encoding completed in {encodeTime.TotalMilliseconds:F1}ms");
            // Decode audio
            Console.WriteLine("Decoding audio...");
            var startTime = DateTime.UtcNow;

            //var reconstructedAudio = DecodeAudio(codes).ToArray(); // todo: optimize
            var reconstructedAudio = DecodeAudioWithBinding(codes);
            var decodeTime = DateTime.UtcNow - startTime;
            Console.WriteLine($"Decoding completed in {decodeTime.TotalMilliseconds:F1}ms");

            // Save reconstructed audio
            Console.WriteLine($"Saving reconstructed audio to: {outputPath}");
            await SaveAudioAsync(outputPath, reconstructedAudio, targetSampleRate);

            //// Calculate compression metrics
            //var originalSize = audio.Length * sizeof(float);
            //var compressedSize = codes.Sum(code => code.Length * sizeof(long));
            //var compressionRatio = compressedSize > 0 ? (double)originalSize / compressedSize : 0;

            //Console.WriteLine($"Compression ratio: {compressionRatio:F2}x");
            //Console.WriteLine($"Original size: {originalSize / 1024.0:F1} KB");
            //Console.WriteLine($"Compressed size: {compressedSize / 1024.0:F1} KB");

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
                Console.WriteLine("Converting stereo to mono");
                sampleProvider = sampleProvider.ToMono();
            }

            // Read all samples
            var samples = new List<float>();
            var buffer = new float[1024];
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
        if (_encoderSession == null || _decoderSession == null)
            throw new InvalidOperationException("Models not initialized");

        var encoderMeta = _encoderSession.ModelMetadata;
        var decoderMeta = _decoderSession.ModelMetadata;

        Console.WriteLine("\nEncoder Model Metadata:");
        Console.WriteLine($"  Producer: {encoderMeta.ProducerName ?? "Unknown"}");
        Console.WriteLine($"  Version: {encoderMeta.Version}");
        Console.WriteLine($"  Description: {encoderMeta.Description ?? "No description"}");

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