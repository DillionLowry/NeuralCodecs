using NeuralCodecs.Core.Loading;
using NeuralCodecs.Torch.Config.DAC;
using NeuralCodecs.Torch.Config.Dia;
using NeuralCodecs.Torch.Config.Encodec;
using NeuralCodecs.Torch.Config.SNAC;
using NeuralCodecs.Torch.Models;
using NeuralCodecs.Torch.Modules.Dia;

namespace NeuralCodecs.Torch;

/// <summary>
/// Provides methods for creating and loading neural network models using Torch.
/// </summary>
public static partial class NeuralCodecs
{
    /// <summary>
    /// Creates an instance of TorchModelLoader.
    /// </summary>
    /// <returns>A new instance of TorchModelLoader.</returns>
    public static TorchModelLoader CreateTorchLoader()
    {
        return new TorchModelLoader();
    }

    /// <summary>
    /// Loads a <see cref="SNAC"/> model from a file and sets it to evaluation mode.
    /// </summary>
    /// <param name="path">Path to the model file. Cannot be null or empty.</param>
    /// <param name="config">Model configuration. Null uses the defaults.</param>
    /// <param name="options">Loading options. Null uses the defaults.</param>
    /// <returns>The loaded <see cref="SNAC"/> model.</returns>
    public static async Task<SNAC> CreateSNACAsync(string path, SNACConfig? config = null, ModelLoadOptions? options = null)
    {
        var loader = new TorchModelLoader();
        var model = await loader.LoadModelAsync<SNAC, SNACConfig>(path, config, options);
        model.eval();
        return model;
    }

    /// <summary>
    /// Asynchronously creates a new instance of the <see cref="DAC"/> model by loading it from the specified file path.
    /// </summary>
    /// <remarks>The method uses a <see cref="TorchModelLoader"/> to load the model and sets it to evaluation
    /// mode after loading.</remarks>
    /// <param name="path">The file path to the model to be loaded. This cannot be null or empty.</param>
    /// <param name="config">Model configuration. Null uses the defaults.</param>
    /// <param name="options">Loading options. Null uses the defaults.</param>
    /// <returns>The loaded <see cref="DAC"/> model.</returns>
    public static async Task<DAC> CreateDACAsync(string path, DACConfig? config = null, ModelLoadOptions? options = null)
    {
        var loader = new TorchModelLoader();
        options ??= new ModelLoadOptions() { HasConfigFile = false, ValidateModel = false };
        var model = await loader.LoadModelAsync<DAC, DACConfig>(path, config, options);
        model.eval();
        return model;
    }
    /// <summary>
    /// Loads an <see cref="Encodec"/> model from a file and sets it to evaluation mode.
    /// </summary>
    /// <param name="path">Path to the model file. Cannot be null or empty.</param>
    /// <param name="config">Model configuration. Null uses the defaults.</param>
    /// <param name="options">Loading options. Null uses the defaults.</param>
    /// <returns>The loaded <see cref="Encodec"/> model.</returns>
    public static async Task<Encodec> CreateEncodecAsync(string path, EncodecConfig? config = null, ModelLoadOptions? options = null)
    {
        var loader = new TorchModelLoader();
        var model = await loader.LoadModelAsync<Encodec, EncodecConfig>(path, config, options);
        model.eval();
        return model;
    }

    /// <summary>
    /// Loads a <see cref="Dia"/> model from a file and sets it to evaluation mode.
    /// </summary>
    /// <param name="path">Path to the model file. Cannot be null or empty.</param>
    /// <param name="config">Model configuration. Null uses the defaults.</param>
    /// <param name="options">Loading options. Null uses the defaults.</param>
    /// <returns>The loaded <see cref="Dia"/> model.</returns>
    public static async Task<Dia> CreateDiaAsync(string path, DiaConfig? config = null, ModelLoadOptions? options = null)
    {
        var loader = new TorchModelLoader();
        options ??= new ModelLoadOptions() { HasConfigFile = false, ValidateModel = false };
        var model = await loader.LoadModelAsync<Dia, DiaConfig>(path, config, options);
        model.eval();
        return model;
    }
}