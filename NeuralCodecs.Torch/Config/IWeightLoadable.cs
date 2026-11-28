using NeuralCodecs.Core.Loading;
using System;
using System.Collections.Generic;
using System.Text;

namespace NeuralCodecs.Torch.Config;


/// <summary>
/// A model whose weights are loaded from a file after construction.
/// </summary>
public interface IWeightLoadable
{
    /// <summary>
    /// Loads the model weights from the specified file path with optional loading options.
    /// </summary>
    /// <param name="path">The file path to the weights file or directory containing sharded checkpoint.</param>
    /// <param name="options">Optional loading options for sharded checkpoints and other parameters.</param>
    void LoadWeights(string path, ModelLoadOptions? options);
}