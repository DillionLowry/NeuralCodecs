using NeuralCodecs.Torch.Config.Dia;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace NeuralCodecs.Torch.Modules.Dia;

/// <summary>
/// Transformer Encoder Stack.
/// Processes text input through multiple transformer encoder layers.
/// Each layer consists of self-attention and feed-forward components.
/// </summary>
public class Encoder : Module<Tensor, EncoderInferenceState, Tensor>
{
    private readonly Embedding embedding;
    private readonly ModuleList<EncoderLayer> layers;
    private readonly RMSNorm norm;
    private readonly ScalarType _computeDtype;

    /// <summary>
    /// Initializes the transformer encoder.
    /// </summary>
    /// <param name="config">Model and encoder settings, such as vocabulary size, embedding dimensions and
    /// layer count.</param>
    /// <param name="computeDtype">Data type for computation, such as <see cref="ScalarType.Float32"/> or
    /// <see cref="ScalarType.Float16"/>.</param>
    public Encoder(DiaConfig config, ScalarType computeDtype)
        : base(nameof(Encoder))
    {
        var modelConfig = config.Model;
        var encConfig = config.Model.Encoder;
        _computeDtype = computeDtype;

        embedding = Embedding(
            num_embeddings: modelConfig.SrcVocabSize,
            embedding_dims: encConfig.NEmbedding,
            device: Utils.TorchUtils.GetDevice( config.Device),
            dtype: computeDtype

        );

        layers = new();
        for (int i = 0; i < encConfig.NLayer; i++)
        {
            layers.Add(new EncoderLayer(config, computeDtype));
        }

        norm = new RMSNorm(
            encConfig.NEmbedding,
            eps: modelConfig.NormalizationLayerEpsilon,
            elementwiseAffine: true,
            dtype: ScalarType.Float32
        );

        RegisterComponents();
    }

    /// <summary>
    /// Runs the embedding, transformer and normalization layers.
    /// </summary>
    /// <param name="xIds">Input token IDs.</param>
    /// <param name="state">Inference state shared by the transformer layers.</param>
    /// <returns>The output, in the compute data type.</returns>
    public override Tensor forward(Tensor xIds, EncoderInferenceState state)
    {
        using var scope = NewDisposeScope();

        var x = embedding.forward(xIds);

        for (int i = 0; i < layers.Count; i++)
        {
            x = layers[i].forward(x, state);
        }
        x = norm.forward(x).to(_computeDtype);

        return x.MoveToOuterDisposeScope();
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            embedding?.Dispose();
            layers?.Dispose();
            norm?.Dispose();
        }

        base.Dispose(disposing);
    }
}