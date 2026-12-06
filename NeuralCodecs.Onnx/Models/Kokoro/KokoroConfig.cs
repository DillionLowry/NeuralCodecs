using NeuralCodecs.Onnx.Text;

namespace NeuralCodecs.Onnx.Models;

internal sealed class KokoroConfig
{
    public const int MaxPhonemeLength = 510;
    public const int SampleRate = 24000;

    public string ModelPath { get; }
    public string VoicesPath { get; }
    public EspeakConfig? EspeakConfig { get; }

    public KokoroConfig(string modelPath, string voicesPath, EspeakConfig? espeakConfig = null)
    {
        ModelPath = modelPath;
        VoicesPath = voicesPath;
        EspeakConfig = espeakConfig;
    }

    public void Validate()
    {
        if (!File.Exists(VoicesPath) && !Directory.Exists(VoicesPath))
        {
            throw new FileNotFoundException(
                $"Voices file not found at {VoicesPath}\n" +
                "Download it with:\n" +
                "wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin");
        }

        if (!File.Exists(ModelPath))
        {
            throw new FileNotFoundException(
                $"Model file not found at {ModelPath}\n" +
                "Download it from https://github.com/thewh1teagle/kokoro-onnx/releases");
        }
    }
}
