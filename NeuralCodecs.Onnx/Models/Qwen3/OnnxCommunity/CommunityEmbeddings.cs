using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models.Qwen3.OnnxCommunity;

/// <summary>
/// Embedding lookups backed by the onnx-community text, codec, and residual models.
/// </summary>
internal sealed class CommunityEmbeddings : ITalkerEmbeddings
{
    private readonly OrtSession _text;
    private readonly OrtSession _codec;
    private readonly OrtSession _residual;
    private readonly RunOptions _runOptions = new();

    public CommunityEmbeddings(CommunityManifest manifest, OnnxRuntimeOptions runtimeOptions)
    {
        try
        {
            _text = manifest.Open("text_embed", runtimeOptions);
            _codec = manifest.Open("codec_embed", runtimeOptions);
            _residual = manifest.Open("residual_embed", runtimeOptions);
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned.
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Gets the session that embeds one 16-code frame for the talker.
    /// </summary>
    public OrtSession Residual => _residual;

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
        return CommunityTensors.ToFloat(results[0], [1, codes.Frames, hiddenSize]);
    }

    private OrtValue Embed(OrtSession session, string inputName, OrtValue ids)
    {
        var feeds = new Dictionary<string, OrtValue>(1) { [inputName] = ids };
        using var results = session.Run(_runOptions, feeds);
        return CommunityTensors.ToFloat(results[0], results[0].GetTensorTypeAndShape().Shape);
    }

    public void Dispose()
    {
        _text?.Dispose();
        _codec?.Dispose();
        _residual?.Dispose();
        _runOptions.Dispose();
    }
}