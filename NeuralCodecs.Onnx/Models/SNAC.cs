using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.OnnxRuntimeGenAI;
using NAudio.Wave;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Utils;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Torch.Models;

/// <summary>
/// Implements a neural audio codec that combines encoding, quantization, and decoding
/// for efficient audio compression and reconstruction.
/// </summary>
public partial class SNAC : INeuralCodec
{
    private const string ENCODER_INPUT_NAME = "input_values";
    private const string ENCODER_OUTPUT_CODE0 = "audio_codes.0";
    private const string ENCODER_OUTPUT_CODE1 = "audio_codes.1";
    private const string ENCODER_OUTPUT_CODE2 = "audio_codes.2";
    private const string DECODER_OUTPUT_NAME = "audio_values";

    private SNACConfig _config;
    public IModelConfig Config => _config;
    private readonly SessionOptions _sessionOptions;
    private InferenceSession? _encoderSession;
    private InferenceSession? _decoderSession;

    /// <summary>
    /// Initializes a new instance of the SNAC neural audio codec.
    /// </summary>
    /// <param name="config">Configuration parameters for the codec</param>
    public SNAC(SNACConfig config)
    {
        _sessionOptions = new SessionOptions();
        _sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        _sessionOptions.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
        _sessionOptions.IntraOpNumThreads = 0;

        // Enable memory optimizations
        _sessionOptions.EnableMemoryPattern = true;
        ConfigureExecutionProviders();
    }

    // todo: better parsing of device from config
    private void ConfigureExecutionProviders(bool useGpu = false)
    {
        if (useGpu)
        {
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
        else
        {
            Console.WriteLine("Using CPU execution provider");
            _sessionOptions.EnableCpuMemArena = true;

        }
    }
    /// <summary>
    /// Preprocessing method for input audio
    /// </summary>
    /// <param name="audioData">Raw audio tensor</param>
    /// <returns>Padded and normalized audio tensor</returns>
    private Tensor Preprocess(Tensor audioData)
    {
        var length = audioData.size(-1);

        long lcm = MathUtils.LCM(_config.VQStrides[0], _config.AttnWindowSize ?? 1);
        long padTo = _hopLength * lcm;

        long rightPad = (long)(Math.Ceiling((double)length / padTo) * padTo) - length;

        return nn.functional.pad(audioData, (0, rightPad));
    }

    /// <summary>
    /// Performs forward pass through the complete codec pipeline
    /// </summary>
    /// <param name="audioData">Input audio tensor</param>
    /// <returns>
    /// Tuple containing:
    /// - Reconstructed audio tensor
    /// - List of quantization codes
    /// </returns>
    public override (Tensor audio, List<Tensor> codes) forward(Tensor audioData)
    {
        using var mode = inference_mode();

        var length = audioData.shape[^1];
        audioData = Preprocess(audioData);

        using var z = encoder.forward(audioData);
        var (zQ, codes) = quantizer.forward(z);
        var audioHat = decoder.forward(zQ);

        // Trim to original length
        audioHat = audioHat.narrow(-1, 0, length);

        return (audioHat.MoveToOuterDisposeScope(), codes);
    }

    /// <summary>
    /// Encodes audio data into a list of quantized codes.
    /// </summary>
    /// <param name="audioData">Input audio tensor</param>
    /// <returns>A list of quantized code tensors</returns>
    public List<Tensor> Encode(Tensor audioData)
    {
        using var mode = inference_mode();

        using var preprocessed = Preprocess(audioData);
        using var z = encoder.forward(audioData);
        var (_, codes) = quantizer.forward(z);

        return codes;
    }

    /// <summary>
    /// Encodes audio data into a list of quantized codes.
    /// </summary>
    /// <param name="audioData">Input audio samples</param>
    /// <returns>A list of quantized code arrays</returns>
    public List<float[]> Encode(float[] audioData)
    {
        ArgumentNullException.ThrowIfNull(audioData);

        using var scope = torch.NewDisposeScope();
        using var mode = inference_mode();

        // Convert input audio data to tensor
        var inputTensor = torch.tensor(audioData, dtype: torch.float32)
                              .reshape(1, 1, -1)
                              .to(_device);

        // Preprocess and encode
        var preprocessed = Preprocess(inputTensor);
        var z = encoder.forward(preprocessed);
        var (_, codes) = quantizer.forward(z);

        // Convert codes to float arrays
        var codeArrays = codes.ConvertAll(code => code.cpu().detach().to(torch.float32).data<float>().ToArray());

        return codeArrays;
    }

    /// <summary>
    /// Decodes a list of quantized codes back into audio.
    /// </summary>
    /// <param name="codes">List of quantized code tensors</param>
    /// <returns>Reconstructed audio tensor</returns>
    public Tensor Decode(List<Tensor> codes)
    {
        using var scope = torch.NewDisposeScope();

        var zQ = quantizer.FromCodes(codes);
        var audio = decoder.forward(zQ);

        return audio.MoveToOuterDisposeScope();
    }


    /// <summary>
    /// Decodes a list of quantized codes back into audio.
    /// </summary>
    /// <param name="codes">List of quantized code arrays</param>
    /// <returns>Reconstructed audio samples</returns>
    public float[] Decode(List<float[]> codes)
    {
        ArgumentNullException.ThrowIfNull(codes);

        if (codes.Count == 0 || codes.Any(code => code == null))
        {
            throw new ArgumentException("Codes list cannot be empty or contain null arrays", nameof(codes));
        }

        using var scope = torch.NewDisposeScope();

        // Convert code arrays to tensors with int64 dtype for indices
        var codeTensors = codes.ConvertAll(code => torch.tensor(code, dtype: torch.int64).reshape(1, -1).to(_device));

        var zQ = quantizer.FromCodes(codeTensors);
        var audio = decoder.forward(zQ);

        // Convert output tensor to float array
        return audio.cpu().detach().data<float>().ToArray();
    }

    /// <summary>
    /// Loads pre-trained model weights from a file.
    /// </summary>
    /// <param name="path">Path to the weights file</param>
    /// <exception cref="FileNotFoundException">Thrown when the weights file is not found</exception>
    /// <exception cref="InvalidOperationException">Thrown when loading weights fails</exception>
    public void LoadWeights(string path) => LoadWeights(path, null);

    /// <summary>
    /// Loads the neural codec weights from the specified file path with optional loading options.
    /// </summary>
    /// <param name="path">The file path to the weights file or directory containing sharded checkpoint.</param>
    /// <param name="options">Optional loading options (currently not used by SNAC, provided for interface compatibility).</param>
    /// <exception cref="FileNotFoundException">Thrown when the weights file is not found</exception>
    /// <exception cref="InvalidOperationException">Thrown when loading weights fails</exception>
    public void LoadWeights(string path, ModelLoadOptions? options)
    {
        if (!File.Exists(path) && !Directory.Exists(path))
            throw new FileNotFoundException($"PyTorch weights not found at {path}");

        string encoderPath = Path.Combine(path, "snac_encoder.onnx"); // todo: config for filenames
        string decoderPath = Path.Combine(path, "snac_decoder.onnx");

        Console.WriteLine($"Loading SNAC encoder from: {encoderPath}");
        _encoderSession = new InferenceSession(encoderPath, _sessionOptions);

        Console.WriteLine($"Loading SNAC decoder from: {decoderPath}");
        _decoderSession = new InferenceSession(decoderPath, _sessionOptions);
    }

    /// <summary>
    /// Processes audio data through the codec pipeline, optionally resampling if needed.
    /// </summary>
    /// <param name="audioData">Raw audio samples</param>
    /// <param name="sampleRate">Sample rate of the input audio</param>
    /// <returns>Processed audio samples</returns>
    /// <exception cref="ArgumentException">Thrown when audio data is null or empty</exception>
    public float[] ProcessAudio(float[] audioData, int sampleRate)
    {
        if (audioData == null || audioData.Length == 0)
            throw new ArgumentException("Audio data cannot be empty", nameof(audioData));

        // Load audio using NAudio
        var audio = await LoadAudioAsync(inputPath, targetSampleRate);

        Console.WriteLine($"Original audio length: {audio.Length} samples, Sample rate: {targetSampleRate}Hz");
        Console.WriteLine($"Duration: {audio.Length / (double)targetSampleRate:F2} seconds");

        // Encode audio
        Console.WriteLine("Encoding audio...");
        var encStartTime = DateTime.UtcNow;

        var codes = EncodeAudio(audio);
        var encodeTime = DateTime.UtcNow - encStartTime;

        Console.WriteLine($"Encoding completed in {encodeTime.TotalMilliseconds:F1}ms");
        // Decode audio
        Console.WriteLine("Decoding audio...");
        var startTime = DateTime.UtcNow;

        var reconstructedAudio = DecodeAudio(codes).ToArray(); // todo: optimize
        var decodeTime = DateTime.UtcNow - startTime;
        Console.WriteLine($"Decoding completed in {decodeTime.TotalMilliseconds:F1}ms");

        // Save reconstructed audio
        //Console.WriteLine($"Saving reconstructed audio to: {outputPath}");
        //await SaveAudioAsync(outputPath, reconstructedAudio, targetSampleRate);

        // Calculate compression metrics
        var originalSize = audio.Length * sizeof(float);
        var compressedSize = codes.Sum(code => code.Length * sizeof(long));
        var compressionRatio = compressedSize > 0 ? (double)originalSize / compressedSize : 0;

        Console.WriteLine($"Compression ratio: {compressionRatio:F2}x");
        Console.WriteLine($"Original size: {originalSize / 1024.0:F1} KB");
        Console.WriteLine($"Compressed size: {compressedSize / 1024.0:F1} KB");

        return reconstructedAudio;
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
    private static float[] ResampleAudio(float[] input, int sourceSampleRate, int targetSampleRate)
    {
        var ratio = (double)targetSampleRate / sourceSampleRate;
        var outputLength = (int)(input.Length * ratio);
        var output = new float[outputLength];

        for (int i = 0; i < outputLength; i++)
        {
            var position = i / ratio;
            var index = (int)position;
            var fraction = position - index;

            if (index >= input.Length - 1)
            {
                output[i] = input[input.Length - 1];
            }
            else
            {
                output[i] = (float)((1 - fraction) * input[index] +
                           (fraction * input[index + 1]));
            }
        }

        return output;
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
            _disposed = true;
        }
    }
}
}