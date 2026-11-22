using Microsoft.ML.OnnxRuntimeGenAI;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Loads ONNX Runtime GenAI models with an explicit execution provider, so the caller's device
/// choice takes precedence over whatever is listed in the model's genai_config.json.
/// </summary>
internal static class GenAiModelLoader
{
    private const string CudaProvider = "cuda";

    /// <summary>Loads a GenAI model on CUDA when <paramref name="useGpu"/> is true, otherwise on CPU.</summary>
    public static Model Load(string modelPath, bool useGpu)
    {
        using var config = new Microsoft.ML.OnnxRuntimeGenAI.Config(modelPath);
        config.ClearProviders();
        if (useGpu)
            config.AppendProvider(CudaProvider);

        return new Model(config);
    }
}
