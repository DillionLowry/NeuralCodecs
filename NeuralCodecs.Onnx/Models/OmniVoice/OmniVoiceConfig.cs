using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models.OmniVoice;

/// <summary>
/// Controls OmniVoice iterative decoding and audio post-processing.
/// </summary>
public class OmniVoiceGenerationConfig
{
    /// <summary>
    /// Number of iterative decoding steps. Each step unmasks part of the audio tokens. Default: 32.
    /// </summary>
    public int NumStep { get; init; } = 32;
    /// <summary>
    /// Classifier-free guidance scale. The log probabilities are conditional + scale * (conditional
    /// - unconditional), so 0 uses the conditional pass alone. Default: 2.0.
    /// </summary>
    public float GuidanceScale { get; init; } = 2.0f;
    /// <summary>
    /// Time shift of the unmasking schedule. Values below 1 unmask fewer tokens in the early steps
    /// and more in the late ones. Default: 0.1.
    /// </summary>
    public double TShift { get; init; } = 0.1;
    /// <summary>
    /// Score penalty per codebook index when choosing which tokens to unmask, so lower codebooks
    /// fill first. Default: 5.0.
    /// </summary>
    public float LayerPenaltyFactor { get; init; } = 5.0f;
    /// <summary>
    /// Temperature of the Gumbel noise used when choosing which positions to unmask. 0 picks the
    /// most confident positions. Default: 5.0.
    /// </summary>
    public float PositionTemperature { get; init; } = 5.0f;
    /// <summary>
    /// Sampling temperature of the token predicted at each position. 0 picks the most likely token.
    /// Default: 0.
    /// </summary>
    public float ClassTemperature { get; init; }
    /// <summary>
    /// Adds the denoise style token to the prompt when a voice is cloned. Default: true.
    /// </summary>
    public bool Denoise { get; init; } = true;
    /// <summary>
    /// Preprocesses reference audio that a request gives as a path: removes silence, trims long
    /// audio that has no transcript, and adds end punctuation to the transcript. Default: true.
    /// </summary>
    public bool PreprocessPrompt { get; init; } = true;
    /// <summary>
    /// Removes long silences from the generated audio. Default: true.
    /// </summary>
    public bool PostprocessOutput { get; init; } = true;
    /// <summary>
    /// Target length in seconds of each chunk when long text is split. 0 turns chunking off.
    /// Default: 15.
    /// </summary>
    public double AudioChunkDuration { get; init; } = 15.0;
    /// <summary>
    /// Estimated output length in seconds above which the text is split into chunks. Default: 30.
    /// </summary>
    public double AudioChunkThreshold { get; init; } = 30.0;
    /// <summary>
    /// Seconds of silence added to each end of the output. Default: 0.1.
    /// </summary>
    public double PadDuration { get; init; } = 0.1;
    /// <summary>
    /// Seconds of fade in and fade out applied to the output. Default: 0.1.
    /// </summary>
    public double FadeDuration { get; init; } = 0.1;

    /// <summary>
    /// Seeds position and class sampling. Null uses a shared random source.
    /// </summary>
    public int? Seed { get; init; }

    /// <summary>
    /// Checks the settings. <see cref="NumStep"/>, <see cref="TShift"/> and
    /// <see cref="AudioChunkThreshold"/> must be greater than 0. <see cref="GuidanceScale"/>,
    /// the temperatures (0 picks greedily), <see cref="AudioChunkDuration"/> (0 turns chunking
    /// off), <see cref="PadDuration"/> and <see cref="FadeDuration"/> must be 0 or more.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    public virtual void Validate()
    {
        OptionChecks.Positive(NumStep, nameof(NumStep));
        OptionChecks.NonNegative(GuidanceScale, nameof(GuidanceScale));
        OptionChecks.Positive(TShift, nameof(TShift));
        OptionChecks.Finite(LayerPenaltyFactor, nameof(LayerPenaltyFactor));
        OptionChecks.NonNegative(PositionTemperature, nameof(PositionTemperature));
        OptionChecks.NonNegative(ClassTemperature, nameof(ClassTemperature));
        OptionChecks.NonNegative(AudioChunkDuration, nameof(AudioChunkDuration));
        OptionChecks.Positive(AudioChunkThreshold, nameof(AudioChunkThreshold));
        OptionChecks.NonNegative(PadDuration, nameof(PadDuration));
        OptionChecks.NonNegative(FadeDuration, nameof(FadeDuration));
    }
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
    /// Fixed output duration in seconds, greater than 0. Overrides <see cref="Speed"/>.
    /// </summary>
    public double? Duration { get; init; }

    /// <summary>
    /// Speech rate multiplier used to estimate the output length. Must be greater than 0.
    /// </summary>
    public double? Speed { get; init; }

    /// <summary>
    /// Checks the decoding settings (see <see cref="OmniVoiceGenerationConfig.Validate"/>) and
    /// that <see cref="Duration"/> and <see cref="Speed"/>, when set, are greater than 0.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        if (Duration is { } duration)
            OptionChecks.Positive(duration, nameof(Duration));
        if (Speed is { } speed)
            OptionChecks.Positive(speed, nameof(Speed));
    }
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
    /// <summary>
    /// Transcript of the reference audio.
    /// </summary>
    public required string RefText { get; init; }
    /// <summary>
    /// RMS level of the reference audio before normalization. Output is scaled down to it when it
    /// is below 0.1.
    /// </summary>
    public required float RefRms { get; init; }
}

/// <summary>
/// A batch request. Each optional list holds either one value for every text or one value per text.
/// </summary>
public sealed class OmniVoiceRequest
{
    /// <summary>
    /// Texts to synthesize. Each must contain characters other than whitespace.
    /// </summary>
    public required IReadOnlyList<string> Texts { get; init; }
    /// <summary>
    /// Language names or ids. A null entry lets the model infer the language.
    /// </summary>
    public IReadOnlyList<string?>? Languages { get; init; }
    /// <summary>
    /// Voice design instructions. A null entry uses none.
    /// </summary>
    public IReadOnlyList<string?>? Instructs { get; init; }
    /// <summary>
    /// Voices to clone, created with <see cref="OmniVoiceTts.CreateVoiceClonePrompt(string,
    /// string?, bool)"/>.
    /// </summary>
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

    /// <summary>
    /// Speech rate multipliers used to estimate the output lengths. Each must be greater than 0.
    /// </summary>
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