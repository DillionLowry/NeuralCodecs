using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Learned embedding lookups used to build the talker prompt.
/// </summary>
internal interface ITalkerEmbeddings : IDisposable
{
    /// <summary>
    /// Projects text token IDs [B,S] to embeddings [B,S,D].
    /// </summary>
    OrtValue TextProject(OrtValue inputIds);

    /// <summary>
    /// Embeds first-codebook or control IDs [B,S] to embeddings [B,S,D].
    /// </summary>
    OrtValue CodecEmbed(OrtValue inputIds);

    /// <summary>
    /// Sums all code-group embeddings for each frame, returning [1,Frames,D].
    /// </summary>
    OrtValue SumCodeEmbeddings((long[] Data, int Frames, int Groups) codes, int hiddenSize);
}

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

/// <summary>
/// Autoregressive code generator.
/// </summary>
internal interface IQwen3Talker : IDisposable
{
    /// <summary>
    /// Gets the embedding lookups that belong to this talker.
    /// </summary>
    ITalkerEmbeddings Embeddings { get; }

    /// <summary>
    /// Gets the largest number of prompts one <see cref="GenerateCodes"/> call accepts.
    /// </summary>
    int MaxBatch { get; }

    /// <summary>
    /// Generates the codes of every prompt together, in one loop unless the KV cache of all
    /// prompts needs more than one buffer can hold. Each prompt keeps its own frame limit, sampling
    /// settings and seed, and the result holds one entry per prompt, in order.
    /// </summary>
    GenerationResult GenerateCodes(IReadOnlyList<TalkerPrompt> prompts, CancellationToken cancellationToken = default);

    /// <summary>
    /// Generates the codes of one prompt and yields them in chunks of <paramref name="chunkSizeFrames"/>.
    /// </summary>
    IEnumerable<StreamingCoreOutput> GenerateCodesStreaming(
        TalkerPrompt prompt, int chunkSizeFrames, CancellationToken cancellationToken = default);
}

/// <summary>
/// Audio codec that converts between waveforms and code frames.
/// </summary>
internal interface IQwen3Codec : IDisposable
{
    /// <summary>
    /// Gets the number of output samples per code frame.
    /// </summary>
    int DecodeUpsampleRate { get; }

    /// <summary>
    /// Sample rate of decoded audio.
    /// </summary>
    int OutputSampleRate { get; }

    /// <summary>
    /// Encodes waveforms to code frames.
    /// </summary>
    List<(long[] Codes, int Frames, int Groups)> Encode(List<float[]> wavs, List<int> sampleRates);

    /// <summary>
    /// Decodes code frames to waveforms.
    /// </summary>
    (List<float[]> Wavs, int SampleRate) Decode(List<(long[] Codes, int Frames, int Groups)> audioCodesList);
}
