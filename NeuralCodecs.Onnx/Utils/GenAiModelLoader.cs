using Microsoft.ML.OnnxRuntimeGenAI;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Loads ONNX Runtime GenAI models with an explicit execution provider, so the caller's device
/// choice takes precedence over whatever is listed in the model's genai_config.json.
/// </summary>
internal static class GenAiModelLoader
{
    private const string CudaProvider = "cuda";

    // GenAI must be shut down through OgaHandle before process exit, or native teardown can crash.
    private static readonly Lazy<OgaHandle> Handle = new(() =>
    {
        var handle = new OgaHandle();
        AppDomain.CurrentDomain.ProcessExit += (_, _) => handle.Dispose();
        return handle;
    });

    /// <summary>Loads a GenAI model on CUDA when <paramref name="useGpu"/> is true, otherwise on CPU.</summary>
    public static Model Load(string modelPath, bool useGpu)
    {
        _ = Handle.Value;
        using var config = new Microsoft.ML.OnnxRuntimeGenAI.Config(modelPath);
        config.ClearProviders();
        if (useGpu)
            config.AppendProvider(CudaProvider);

        return new Model(config);
    }
}
