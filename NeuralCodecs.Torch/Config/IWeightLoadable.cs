using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;

namespace NeuralCodecs.Torch.Config;

/// <summary>
/// A TorchSharp model whose weights are loaded from a file after construction.
/// </summary>
/// <remarks>
/// <see cref="TorchModelLoader"/> creates models of this type from their config and then calls
/// <see cref="LoadWeights"/>.
/// </remarks>
public interface IWeightLoadable : IDisposable
{
    /// <summary>
    /// Gets the configuration the model was created with.
    /// </summary>
    IModelConfig Config { get; }

    /// <summary>
    /// Loads the model weights from the specified file path with optional loading options.
    /// </summary>
    /// <param name="path">The file path to the weights file or directory containing sharded checkpoint.</param>
    /// <param name="options">Optional loading options for sharded checkpoints and other parameters.</param>
    void LoadWeights(string path, ModelLoadOptions? options);
}
