namespace NeuralCodecs.Onnx.Models.OmniVoice;

/// <summary>
/// Controls OmniVoice iterative decoding and audio post-processing.
/// </summary>
public class OmniVoiceGenerationConfig
{
    public int NumStep { get; init; } = 32;
    public float GuidanceScale { get; init; } = 2.0f;
    public double TShift { get; init; } = 0.1;
    public float LayerPenaltyFactor { get; init; } = 5.0f;
    public float PositionTemperature { get; init; } = 5.0f;
    public float ClassTemperature { get; init; }
    public bool Denoise { get; init; } = true;
    public bool PreprocessPrompt { get; init; } = true;
    public bool PostprocessOutput { get; init; } = true;
    public double AudioChunkDuration { get; init; } = 15.0;
    public double AudioChunkThreshold { get; init; } = 30.0;
    public double PadDuration { get; init; } = 0.1;
    public double FadeDuration { get; init; } = 0.1;

    /// <summary>
    /// Seeds position and class sampling. Null uses a shared random source.
    /// </summary>
    public int? Seed { get; init; }
}

/// <summary>
/// Settings for one OmniVoice utterance: the voice and pacing, plus the decoding settings it
/// inherits. With no voice clone prompt and no instruction, OmniVoice picks a voice automatically.
/// </summary>
public sealed class OmniVoiceOptions : OmniVoiceGenerationConfig
{
    /// <summary>
    /// Language name or id, such as "English" or "en". Null lets the model infer it.
    /// </summary>
    public string? Language { get; init; }

    /// <summary>
    /// Voice design instruction, such as "female, low pitch".
    /// </summary>
    public string? Instruct { get; init; }

    /// <summary>
    /// Voice to clone. Create it with <see cref="OmniVoiceTts.CreateVoiceClonePrompt(string,
    /// string?, bool)"/>.
    /// </summary>
    public VoiceClonePrompt? VoiceClonePrompt { get; init; }

    /// <summary>
    /// Fixed output duration in seconds. Overrides <see cref="Speed"/>.
    /// </summary>
    public double? Duration { get; init; }

    /// <summary>
    /// Speech rate multiplier used to estimate the output length.
    /// </summary>
    public double? Speed { get; init; }
}

/// <summary>
/// Reusable voice-clone conditioning created from reference audio.
/// </summary>
public sealed class VoiceClonePrompt
{
    /// <summary>
    /// Reference codes shaped (codebooks, frames).
    /// </summary>
    public required long[,] RefAudioTokens { get; init; }
    public required string RefText { get; init; }
    public required float RefRms { get; init; }
}

/// <summary>
/// A batch request. Each optional list holds either one value for every text or one value per text.
/// </summary>
public sealed class OmniVoiceRequest
{
    public required IReadOnlyList<string> Texts { get; init; }
    public IReadOnlyList<string?>? Languages { get; init; }
    public IReadOnlyList<string?>? Instructs { get; init; }
    public IReadOnlyList<VoiceClonePrompt>? VoiceClonePrompts { get; init; }

    /// <summary>
    /// Reference WAV paths, used when <see cref="VoiceClonePrompts"/> is null.
    /// </summary>
    public IReadOnlyList<string>? RefAudioPaths { get; init; }

    /// <summary>
    /// Reference transcripts for <see cref="RefAudioPaths"/>. A null entry uses the configured transcriber.
    /// </summary>
    public IReadOnlyList<string?>? RefTexts { get; init; }

    /// <summary>
    /// Fixed output durations in seconds. These override <see cref="Speeds"/>.
    /// </summary>
    public IReadOnlyList<double?>? Durations { get; init; }

    public IReadOnlyList<double?>? Speeds { get; init; }
}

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

    public (List<int> ShortIdx, List<int> LongIdx) GetIndices(OmniVoiceGenerationConfig config, int frameRate)
    {
        var threshold = config.AudioChunkDuration > 0
            ? (int)(config.AudioChunkThreshold * frameRate)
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