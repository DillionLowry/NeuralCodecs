using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The sampling settings and seed of one sequence. The Sub values apply to the residual codes.
/// </summary>
internal readonly record struct TalkerSampling(
    bool DoSample, int TopK, float TopP, float Temperature, float RepetitionPenalty,
    bool SubDoSample, int SubTopK, float SubTopP, float SubTemperature, int? Seed);

/// <summary>
/// One sequence to generate. The caller owns the tensors.
/// </summary>
/// <param name="InputsEmbeds">Prompt embeddings [1,S,D].</param>
/// <param name="TrailingTextHidden">Text embeddings [1,T,D] added to the first T generated frames.</param>
/// <param name="TtsPadEmbed">Embedding [1,1,D] added to every later frame.</param>
/// <param name="MaxNewTokens">Frame limit.</param>
/// <param name="Sampling">Sampling settings and seed.</param>
internal sealed record TalkerPrompt(
    OrtValue InputsEmbeds, OrtValue TrailingTextHidden, OrtValue TtsPadEmbed, int MaxNewTokens, TalkerSampling Sampling);

/// <summary>
/// Codes of each generated sequence: frame-major codes, frame count and codes per frame.
/// </summary>
internal sealed class GenerationResult
{
    public List<(long[] Codes, int Frames, int Groups)> Codes { get; init; } = [];
}

/// <summary>
/// One streaming chunk, and on the final yield the complete result.
/// </summary>
internal sealed class StreamingCoreOutput
{
    /// <summary>Codes generated since the previous yield.</summary>
    public CodeChunk Chunk { get; init; }

    /// <summary>The complete result, set on the final yield.</summary>
    public GenerationResult? Result { get; init; }
}
