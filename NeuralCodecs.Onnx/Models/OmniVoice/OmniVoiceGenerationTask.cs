using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Texts and resolved per-item settings of one OmniVoice generation.
/// </summary>
internal sealed class GenerationTask
{
    public required int BatchSize { get; init; }
    public required List<string> Texts { get; init; }
    public required List<int> TargetLens { get; init; }
    public required List<string?> Langs { get; init; }
    public required List<string?> Instructs { get; init; }
    public required List<string?> RefTexts { get; init; }
    public required List<long[,]?> RefAudioTokens { get; init; }
    public required List<float?> RefRms { get; init; }
    public List<double>? Speed { get; init; }

    public (List<int> ShortIdx, List<int> LongIdx) GetIndices(OmniVoiceGenerationOptions config, int frameRate)
    {
        var threshold = config.AudioChunkDuration > 0
            ? (int)(OptionChecks.Required(config.AudioChunkThreshold) * frameRate)
            : int.MaxValue;
        var shortIdx = new List<int>();
        var longIdx = new List<int>();
        for (var i = 0; i < TargetLens.Count; i++)
            (TargetLens[i] > threshold ? longIdx : shortIdx).Add(i);
        return (shortIdx, longIdx);
    }

    public GenerationTask Slice(IReadOnlyList<int> indices) => new()
    {
        BatchSize = indices.Count,
        Texts = Map(Texts, indices),
        TargetLens = Map(TargetLens, indices),
        Langs = Map(Langs, indices),
        Instructs = Map(Instructs, indices),
        RefTexts = Map(RefTexts, indices),
        RefAudioTokens = Map(RefAudioTokens, indices),
        RefRms = Map(RefRms, indices),
        Speed = Speed is null ? null : Map(Speed, indices),
    };

    private static List<T> Map<T>(List<T> source, IReadOnlyList<int> indices) =>
        [.. indices.Select(index => source[index])];
}