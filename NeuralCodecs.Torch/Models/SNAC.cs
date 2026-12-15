using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Torch.Config;
using NeuralCodecs.Torch.Config.SNAC;
using NeuralCodecs.Torch.Modules.SNAC;
using NeuralCodecs.Torch.Utils;
using TorchSharp;
using TorchSharp.PyBridge;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace NeuralCodecs.Torch.Models;

/// <summary>
/// Implements a neural audio codec that combines encoding, quantization, and decoding
/// for efficient audio compression and reconstruction.
/// </summary>
public partial class SNAC : Module<Tensor, (Tensor audio, List<Tensor> codes)>, INeuralCodec<long[][]>, IWeightLoadable
{
    private readonly int _hopLength;
    private torch.Device _device => TorchUtils.GetDevice(_config.Device);
    private readonly Encoder encoder;
    private readonly ResidualVectorQuantizer quantizer;
    private readonly Decoder decoder;

    private SNACConfig _config;
    public IModelConfig Config => _config;
    /// <summary>
    /// Gets the sample rate in Hz of the audio the model takes and returns.
    /// </summary>
    public int SampleRate => _config.SampleRate;

    /// <inheritdoc/>
    public int InputSampleRate => _config.SampleRate;

    /// <inheritdoc/>
    public int OutputSampleRate => _config.SampleRate;

    /// <inheritdoc/>
    public bool CanEncode => true;

    /// <summary>
    /// Initializes a new instance of the SNAC neural audio codec.
    /// </summary>
    /// <param name="config">Configuration parameters for the codec</param>
    public SNAC(SNACConfig config) : base("SNAC")
    {
        _config = config;
        _config.LatentDim = config.LatentDim ?? config.EncoderDim * (1 << config.EncoderRates.Length);
        _hopLength = config.EncoderRates.Aggregate((a, b) => a * b);

        encoder = new Encoder(
            _config.EncoderDim,
            _config.EncoderRates,
            _config.Depthwise,
            _config.AttnWindowSize);

        quantizer = new ResidualVectorQuantizer(
            _config.LatentDim.Value,
            _config.CodebookSize,
            _config.CodebookDim,
            _config.VQStrides);

        decoder = new Decoder(
            _config.LatentDim.Value,
            _config.DecoderDim,
            _config.DecoderRates,
            _config.Noise,
            _config.Depthwise,
            _config.AttnWindowSize);

        RegisterComponents();

        this.to(_device);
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

    /// <inheritdoc/>
    public AudioResult Run(ReadOnlyMemory<float> audio)
    {
        using var scope = torch.NewDisposeScope();
        var inputTensor = TorchUtils.AudioToTensor(audio, _device);
        var (outputTensor, _) = forward(inputTensor);
        return new AudioResult(outputTensor.ToFloatArray(), _config.SampleRate);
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
        using var z = encoder.forward(preprocessed);
        var (_, codes) = quantizer.forward(z);

        return codes;
    }

    /// <summary>
    /// Encodes mono audio to one code array per level, coarsest level first. The audio is padded
    /// to a whole number of frames first.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <returns>Codes per level. Each level holds twice as many codes as the one before it.</returns>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    public long[][] Encode(ReadOnlyMemory<float> audio)
    {
        using var scope = torch.NewDisposeScope();
        var inputTensor = TorchUtils.AudioToTensor(audio, _device);
        var codes = Encode(inputTensor);
        return [.. codes.Select(code => code.cpu().to(torch.int64).data<long>().ToArray())];
    }

    /// <summary>
    /// Same as <see cref="Encode(ReadOnlyMemory{float})"/>. This overload exists because a float array also converts to
    /// <see cref="Tensor"/>, which makes a call with an array ambiguous.
    /// </summary>
    public long[][] Encode(float[] audio) => Encode((ReadOnlyMemory<float>)audio);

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
    /// Decodes codes from <see cref="Encode(ReadOnlyMemory{float})"/> to mono audio.
    /// </summary>
    /// <param name="codes">One code array per level, coarsest level first.</param>
    /// <returns>Audio at <see cref="SampleRate"/>, covering whole frames.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="codes"/> does not hold one non-null array per level.</exception>
    public AudioResult Decode(long[][] codes)
    {
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Length != _config.VQStrides.Length || codes.Any(code => code is null))
            throw new ArgumentException(
                $"SNAC decodes {_config.VQStrides.Length} non-null code levels, got {codes.Length}.", nameof(codes));

        using var scope = torch.NewDisposeScope();
        using var mode = inference_mode();
        var codeTensors = codes.Select(code => torch.tensor(code, dtype: torch.int64).reshape(1, -1).to(_device)).ToList();
        return new AudioResult(Decode(codeTensors).ToFloatArray(), _config.SampleRate);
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

        try
        {
            set_default_device(CPU);
            if (_device != CPU)
            {
                using (no_grad())
                {
                    this.to(CPU);
                }
            }

            switch (FileUtils.DetectFileType(path))
            {
                case ModelFileType.PyTorch:
                case ModelFileType.Weights:
                    this.load_py(path);
                    break;
                case ModelFileType.SafeTensors:
                    this.load_safetensors(path);
                    break;
                case ModelFileType.Checkpoint:
                    this.load_checkpoint(path);
                    break;
                case ModelFileType.ShardedCheckpoint:
                    LoadShardedCheckpoint(path, options);
                    break;
                default:
                    this.load(path);
                    break;
            }

            if (_device != CPU)
            {
                using (no_grad())
                {
                    this.to(_device);
                    set_default_device(_device);
                }
            }
        }
        catch (Exception ex) when (ex is not (FileNotFoundException))
        {
            throw new InvalidOperationException($"Failed to load PyTorch weights from {path} {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loads sharded checkpoint from a directory containing model shards and index file.
    /// </summary>
    /// <param name="directoryPath">Path to directory containing sharded checkpoint files.</param>
    /// <param name="options">Loading options containing sharded checkpoint parameters.</param>
    private void LoadShardedCheckpoint(string directoryPath, ModelLoadOptions? options)
    {
        var checkpointName = options?.CheckpointName ?? "model";
        var strict = options?.StrictLoading ?? true;
        var skip = options?.SkipParameters?.ToArray();
        var useTqdm = options?.UseTqdm ?? true;

        this.load_checkpoint(
            directoryPath,
            checkpointName,
            strict,
            skip,
            loadedParameters: null,
            useTqdm
        );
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

        using var scope = torch.NewDisposeScope();

        // Resample if needed
        if (sampleRate != _config.SampleRate)
        {
            audioData = ResampleAudio(audioData, sampleRate, _config.SampleRate);
        }

        // Convert to tensor with correct shape
        var inputTensor = torch.tensor(audioData, dtype: float32)
                              .reshape(1, 1, -1)
                              .to(_device);

        // Process through model
        using (torch.inference_mode())
        {
            var (outputTensor, _) = this.forward(inputTensor.MoveToOuterDisposeScope());
            return outputTensor.cpu()
                             .detach()
                             .data<float>()
                             .ToArray();
        }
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
}