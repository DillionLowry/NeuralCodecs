using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Embedding lookups backed by the text_embed, codec_embed and residual_embed graphs of an export.
/// </summary>
internal sealed class Qwen3Embeddings : ITalkerEmbeddings
{
    private readonly OrtSession _text;
    private readonly OrtSession _codec;
    private readonly OrtSession _residual;
    private readonly RunOptions _runOptions = new();

    public Qwen3Embeddings(Qwen3ExportManifest manifest, OnnxRuntimeOptions runtimeOptions)
    {
        try
        {
            _text = manifest.Open(Qwen3ExportManifest.TextEmbed, runtimeOptions);
            _codec = manifest.Open(Qwen3ExportManifest.CodecEmbed, runtimeOptions);
            _residual = manifest.Open(Qwen3ExportManifest.ResidualEmbed, runtimeOptions);
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned.
            Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public OrtValue TextProject(OrtValue inputIds) => Embed(_text, "text_ids", inputIds);

    /// <inheritdoc/>
    public OrtValue CodecEmbed(OrtValue inputIds) => Embed(_codec, "codec_ids", inputIds);

    /// <inheritdoc/>
    public OrtValue SumCodeEmbeddings((long[] Data, int Frames, int Groups) codes, int hiddenSize)
    {
        using var ids = OrtTensor.FromLong(codes.Data, [codes.Frames, codes.Groups]);
        var feeds = new Dictionary<string, OrtValue>(1) { ["codec_ids"] = ids };
        using var results = _residual.Run(_runOptions, feeds);
        return OrtTensor.CloneFloat(results[0], [1, codes.Frames, hiddenSize]);
    }

    private OrtValue Embed(OrtSession session, string inputName, OrtValue ids)
    {
        var feeds = new Dictionary<string, OrtValue>(1) { [inputName] = ids };
        using var results = session.Run(_runOptions, feeds);
        return OrtTensor.CloneFloat(results[0]);
    }

    public void Dispose()
    {
        _text?.Dispose();
        _codec?.Dispose();
        _residual?.Dispose();
        _runOptions.Dispose();
    }
}
