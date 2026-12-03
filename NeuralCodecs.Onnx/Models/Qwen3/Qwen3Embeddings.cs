using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Embedding lookups backed by the text_embed, codec_embed and residual_embed graphs of an export.
/// </summary>
internal sealed class Qwen3Embeddings : IDisposable
{
    private readonly OrtSession _text;
    private readonly OrtSession _codec;
    private readonly OrtSession _residual;
    private readonly RunOptions _runOptions = new();

    public Qwen3Embeddings(Qwen3Export export, OnnxRuntimeOptions runtimeOptions)
    {
        try
        {
            _text = export.Open(Qwen3ExportConfig.TextEmbed, runtimeOptions);
            _codec = export.Open(Qwen3ExportConfig.CodecEmbed, runtimeOptions);
            _residual = export.Open(Qwen3ExportConfig.ResidualEmbed, runtimeOptions);
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned.
            Dispose();
            throw;
        }
    }

    /// <summary>Projects text token IDs [B,S] to embeddings [B,S,D].</summary>
    public OrtValue TextProject(OrtValue inputIds) => Embed(_text, "text_ids", inputIds);

    /// <summary>Embeds first-codebook or control IDs [B,S] to embeddings [B,S,D].</summary>
    public OrtValue CodecEmbed(OrtValue inputIds) => Embed(_codec, "codec_ids", inputIds);

    /// <summary>Sums all code-group embeddings of each frame, returning [1,Frames,D].</summary>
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
