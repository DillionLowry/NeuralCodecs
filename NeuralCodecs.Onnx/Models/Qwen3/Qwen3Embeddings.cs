using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Embedding lookups backed by the Qwen3 text_embed, codec_embed and residual_embed graphs.
/// </summary>
internal sealed class Qwen3Embeddings : IDisposable
{
    private readonly OrtSession _text;
    private readonly OrtSession _codec;
    private readonly OrtSession _residual;
    private readonly RunOptions _runOptions = new();

    /// <summary>Creates the text, codec and residual embedding sessions.</summary>
    /// <param name="config">Model config with the ONNX graph settings read.</param>
    /// <param name="runtimeOptions">Resolved runtime options.</param>
    /// <exception cref="LoadException">A graph is not listed or its file is missing.</exception>
    public Qwen3Embeddings(Qwen3TTSConfig config, OnnxRuntimeOptions runtimeOptions)
    {
        try
        {
            _text = new OrtSession(config.RequireGraph(Qwen3TTSConfig.OnnxConfig.TextEmbed), runtimeOptions);
            _codec = new OrtSession(config.RequireGraph(Qwen3TTSConfig.OnnxConfig.CodecEmbed), runtimeOptions);
            _residual = new OrtSession(config.RequireGraph(Qwen3TTSConfig.OnnxConfig.ResidualEmbed), runtimeOptions);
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
    public OrtValue SumCodeEmbeddings((long[] Data, int Frames, int Groups) codes)
    {
        using var ids = OrtTensor.FromLong(codes.Data, [codes.Frames, codes.Groups]);
        var feeds = new Dictionary<string, OrtValue>(1) { ["codec_ids"] = ids };
        using var results = _residual.Run(_runOptions, feeds);
        long hiddenSize = results[0].GetTensorTypeAndShape().Shape[^1];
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
