using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;


namespace NeuralCodecs.Onnx;

/// <summary>
/// Provides methods for creating and loading neural network models using Torch.
/// </summary>
public static partial class NeuralCodecs
{
    /// <summary>
    /// Creates an instance of TorchModelLoader.
    /// </summary>
    /// <returns>A new instance of TorchModelLoader.</returns>
    public static OnnxModelLoader CreateOnnxLoader()
    {
        return new OnnxModelLoader();
    }

    /// <summary>
    /// Asynchronously creates a model of type <typeparamref name="TModel"/> by loading it from the specified file path.
    /// </summary>
    /// <typeparam name="TModel">The type of the model to be created. Must implement <see cref="INeuralCodec"/>.</typeparam>
    /// <typeparam name="TConfig">The type of the configuration object. Must implement <see cref="IModelConfig"/>.</typeparam>
    /// <param name="path">The file path to the model to be loaded.</param>
    /// <param name="config">An optional configuration object of type <typeparamref name="TConfig"/> to customize the model's behavior. If null,
    /// default configuration settings will be used.</param>
    /// <param name="options">Optional model loading options of type <see cref="ModelLoadOptions"/> to control how the model is loaded. If
    /// null, default options will be applied.</param>
    /// <returns>A task that represents the asynchronous operation. The task result contains the loaded model of type <typeparamref name="TModel"/>.</returns>
    public static async Task<TModel> CreateModelAsync<TModel, TConfig>(string path? = null, TConfig? config = null, ModelLoadOptions? options = null)
        where TModel : class, INeuralCodec
        where TConfig : class, IModelConfig
    {
        var loader = new OnnxModelLoader();
        var model = await loader.LoadModelAsync<TModel, TConfig>(path, config, options);
        return model;
    }

    /// <summary>
    /// Asynchronously creates an instance of the <see cref="SNAC"/> model by loading it from the specified file path.
    /// </summary>
    /// <remarks>The returned <see cref="SNAC"/> model is set to evaluation mode after loading. This method is
    /// designed for scenarios where the model needs to be loaded asynchronously, such as in applications with
    /// non-blocking I/O requirements.</remarks>
    /// <param name="path">The file path to the model to be loaded. This cannot be null or empty.</param>
    /// <param name="config">An optional configuration object of type <see cref="SNACConfig"/> to customize the model's behavior. If null,
    /// default configuration settings will be used.</param>
    /// <param name="options">Optional model loading options of type <see cref="ModelLoadOptions"/> to control how the model is loaded. If
    /// null, default options will be applied.</param>
    /// <returns>A task that represents the asynchronous operation. The task result contains the loaded <see cref="SNAC"/> model
    /// instance.</returns>
    public static async Task<SNAC> CreateSNACAsync(string path, SNACConfig? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<SNAC, SNACConfig>(path, config, options);

    /// <summary>
    /// Asynchronously creates a new instance of the <see cref="DAC"/> model by loading it from the specified file path.
    /// </summary>
    /// <remarks>The method uses a <see cref="TorchModelLoader"/> to load the model and sets it to evaluation
    /// mode after loading.</remarks>
    /// <param name="path">The file path to the model to be loaded. This cannot be null or empty.</param>
    /// <param name="config">An optional configuration object of type <see cref="DACConfig"/> to customize the model loading process. If
    /// null, default configuration settings will be used.</param>
    /// <param name="options">Optional model loading options of type <see cref="ModelLoadOptions"/>. If null, default options will be applied.</param>
    /// <returns>A task that represents the asynchronous operation. The task result contains the loaded <see cref="DAC"/> model.</returns>
    public static async Task<DAC> CreateDACAsync(string? path, DACConfig? config = null, ModelLoadOptions? options = null)
        => await CreateModelAsync<DAC, DACConfig>(path, config, options);

    public static async Task<Orpheus> CreateOrpheusAsync(string path, OrpheusConfig? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<Orpheus, OrpheusConfig>(path, config, options);

    public static async Task<Chatterbox> CreateChatterboxAsync(string path, ChatterboxConfig? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<Chatterbox, ChatterboxConfig>(path, config, options);

    public static async Task<Maya1> CreateMaya1Async(string path, Maya1Config? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<Maya1, Maya1Config>(path, config, options);

    public static async Task<Mimi> CreateMimiAsync(string path, MimiConfig? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<Mimi, MimiConfig>(path, config, options);

    public static async Task<NeMoNano> CreateNeMoNanoAsync(string path, NeMoNanoConfig? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<NeMoNano, NeMoNanoConfig>(path, config, options);

    public static async Task<NeuCodecDecoder> CreateNeuCodecDecoderAsync(string path, NeuCodecConfig? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<NeuCodecDecoder, NeuCodecConfig>(path, config, options);

    public static async Task<OuteTTS> CreateOuteTTSAsync(string path, OuteTTSConfig? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<OuteTTS, OuteTTSConfig>(path, config, options);

    public static async Task<ParakeetCTC> CreateParakeetCTCAsync(string path, ParakeetConfig? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<ParakeetCTC, ParakeetConfig>(path, config, options);

    /// <summary>
    /// Asynchronously creates the verified managed Qwen3-TTS implementation.
    /// </summary>
    /// <remarks>Model parameters are read from config.json in <paramref name="path"/>. From
    /// <paramref name="config"/>, only <see cref="Qwen3TTSConfig.Device"/> and
    /// <see cref="Qwen3TTSConfig.TtsModelSize"/> are used. The older native-DLL implementation remains
    /// available by constructing <see cref="Models.Qwen3TTS"/> directly.</remarks>
    /// <param name="path">Directory containing config.json, vocab.json, merges.txt, and tokenizer_config.json.</param>
    /// <param name="config">Optional device and model-size selection.</param>
    /// <param name="options">Optional load options. <see cref="ModelLoadOptions.Device"/> takes precedence over the config.</param>
    /// <param name="onnxDirectory">ONNX model directory, or null to find it from the model size.</param>
    /// <returns>The loaded model.</returns>
    /// <exception cref="NotSupportedException">A CUDA device index other than 0 was requested.</exception>
    public static Task<Models.Qwen3.Qwen3TTS> CreateQwen3TTSAsync(
        string path,
        Qwen3TTSConfig? config = null,
        ModelLoadOptions? options = null,
        string? onnxDirectory = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);

        var device = options?.Device ?? config?.Device ?? DeviceConfiguration.CPU;
        if (device.Type == DeviceType.CUDA && device.Index != 0)
            throw new NotSupportedException(
                "Qwen3-TTS runs on the first visible CUDA device. Select another GPU with CUDA_VISIBLE_DEVICES.");

        return Task.Run(() =>
        {
            var onnxPath = onnxDirectory ?? Models.Qwen3.Qwen3TTS.ResolveOnnxDirectory(path, config, device.Type == DeviceType.CUDA);
            return new Models.Qwen3.Qwen3TTS(path, onnxPath, device.Type == DeviceType.CUDA ? "gpu" : "cpu");
        });
    }

    public static async Task<Supertonic> CreateSupertonicAsync(string path, SupertonicConfig? config = null, ModelLoadOptions? options = null) =>
        await CreateModelAsync<Supertonic, SupertonicConfig>(path, config, options);
}