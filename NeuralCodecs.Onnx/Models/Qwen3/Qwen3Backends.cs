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
/// The sampling settings and seed of one row of a batch.
/// </summary>
internal readonly record struct TalkerSampling(
    bool DoSample, int TopK, float TopP, float Temperature, float RepetitionPenalty,
    bool SubDoSample, int SubTopK, float SubTopP, float SubTemperature, int? Seed);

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
    /// Gets whether one generation loop can process more than one prompt.
    /// </summary>
    bool SupportsBatch { get; }

    /// <summary>
    /// Generates all codes and returns the complete result. <paramref name="rowSampling"/>, when
    /// given, holds one entry per batch row and replaces the shared sampling settings and seed.
    /// </summary>
    GenerationResult GenerateCodes(
        OrtValue inputsEmbeds, OrtValue attentionMask, OrtValue trailingTextHidden, OrtValue ttsPadEmbed,
        int maxNewTokens,
        bool doSample, int topK, float topP, float temperature,
        float repetitionPenalty,
        int eosTokenId, int[] suppressTokens,
        bool subDoSample, int subTopK, float subTopP, float subTemperature,
        int? seed = null,
        CancellationToken cancellationToken = default,
        IReadOnlyList<TalkerSampling>? rowSampling = null);

    /// <summary>
    /// Generates codes and yields them in chunks of <paramref name="chunkSizeFrames"/>.
    /// </summary>
    IEnumerable<StreamingCoreOutput> GenerateCodesStreaming(
        OrtValue inputsEmbeds, OrtValue attentionMask, OrtValue trailingTextHidden, OrtValue ttsPadEmbed,
        int maxNewTokens,
        bool doSample, int topK, float topP, float temperature,
        float repetitionPenalty,
        int eosTokenId, int[] suppressTokens,
        bool subDoSample, int subTopK, float subTopP, float subTemperature,
        int chunkSizeFrames,
        int? seed = null,
        CancellationToken cancellationToken = default);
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