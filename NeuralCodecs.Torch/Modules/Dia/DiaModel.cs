using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Torch.Config;
using NeuralCodecs.Torch.Config.Dia;
using NeuralCodecs.Torch.Utils;
using TorchSharp;
using TorchSharp.PyBridge;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace NeuralCodecs.Torch.Modules.Dia;

public class DiaModel : Module<Tensor, EncoderInferenceState, Tensor>, IWeightLoadable
{
    private readonly DiaConfig _config;
    private readonly Encoder encoder;
    private readonly Decoder decoder;
    private Device _device;

    public DiaModel(DiaConfig config) : this(config, ScalarType.Float32, TorchUtils.GetDevice(config.Device))
    {
    }

    /// <summary>
    /// Creates a new Dia model.
    /// </summary>
    /// <param name="config">Model configuration</param>
    /// <param name="computeDtype">Computation data type</param>
    public DiaModel(DiaConfig config, ScalarType computeDtype, Device device)
        : base(nameof(DiaModel))
    {
        _config = config;
        encoder = new Encoder(config, computeDtype);
        decoder = new Decoder(config, computeDtype);
        _device = device;
        RegisterComponents();
    }

    /// <summary>
    /// Gets the encoder component of the Dia model.
    /// </summary>
    public Encoder Encoder => encoder;

    /// <summary>
    /// Gets the decoder component of the Dia model.
    /// </summary>
    public Decoder Decoder => decoder;

    /// <summary>
    /// Gets the model configuration.
    /// </summary>
    public IModelConfig Config => _config;

    /// <summary>
    /// Processes the input tensor through the encoder and returns the resulting tensor.
    /// </summary>
    /// <param name="x">The input tensor to be processed by the encoder.</param>
    /// <param name="state">The inference state used to manage the encoder's internal state during processing.</param>
    /// <returns>A tensor representing the output of the encoder after processing the input tensor.</returns>
    public override Tensor forward(Tensor x, EncoderInferenceState state) => encoder.forward(x, state);

    /// <summary>
    /// Loads model weights from a PyTorch, SafeTensors or checkpoint file.
    /// </summary>
    /// <remarks>A model on another device is moved to the CPU for loading and then moved back.</remarks>
    /// <param name="path">Path to the weights file.</param>
    /// <exception cref="FileNotFoundException">Thrown if <paramref name="path"/> does not exist.</exception>
    /// <exception cref="InvalidOperationException">Thrown if loading fails, such as for an unsupported
    /// format.</exception>
    public void LoadWeights(string path, ModelLoadOptions? options = null)
    {
        // TODO: model load options
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Weights not found at {path}");
        }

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

                default:
                    load(path, false);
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
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to load weights from {path}: {ex.Message}", ex);
        }
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            encoder.Dispose();
            decoder.Dispose();
        }

        base.Dispose(disposing);
    }
}