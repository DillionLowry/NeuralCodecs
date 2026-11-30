using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call OmniVoice settings: the voice and pacing of the utterance, and the iterative decoding
/// and post-processing. A null value uses the model default, shown in <see
/// cref="OmniVoiceTts.DefaultOptions"/>. With no <see cref="Voice"/> and no <see cref="Instruct"/>,
/// OmniVoice picks a voice automatically.
/// </summary>
public sealed record OmniVoiceGenerationOptions
{
    /// <summary>
    /// Language name or id, such as "English" or "en". Default: null, which lets the model infer it.
    /// An unrecognized value logs a warning and does the same, as upstream OmniVoice does.
    /// </summary>
    public string? Language { get; init; }

    /// <summary>Voice design instruction, such as "female, low pitch". Default: null.</summary>
    public string? Instruct { get; init; }

    /// <summary>
    /// Voice to clone. Create it with <see cref="OmniVoiceTts.CreateVoice(string, string?, bool)"/>.
    /// Default: null.
    /// </summary>
    public OmniVoiceClonePrompt? Voice { get; init; }

    /// <summary>
    /// Fixed output duration in seconds, greater than 0. Overrides <see cref="Speed"/>. Default: null.
    /// </summary>
    public double? Duration { get; init; }

    /// <summary>
    /// Speech rate multiplier used to estimate the output length, greater than 0. Default: 1.
    /// </summary>
    public double? Speed { get; init; }

    /// <summary>
    /// Number of iterative decoding steps. Each step unmasks part of the audio tokens. Default: 32.
    /// </summary>
    public int? NumStep { get; init; }

    /// <summary>
    /// Classifier-free guidance scale. The log probabilities are conditional + scale * (conditional
    /// - unconditional), so 0 uses the conditional pass alone. Default: 2.
    /// </summary>
    public float? GuidanceScale { get; init; }

    /// <summary>
    /// Time shift of the unmasking schedule. Values below 1 unmask fewer tokens in the early steps
    /// and more in the late ones. Default: 0.1.
    /// </summary>
    public double? TShift { get; init; }

    /// <summary>
    /// Score penalty per codebook index when choosing which tokens to unmask, so lower codebooks
    /// fill first. Default: 5.
    /// </summary>
    public float? LayerPenaltyFactor { get; init; }

    /// <summary>
    /// Temperature of the Gumbel noise used when choosing which positions to unmask. 0 picks the
    /// most confident positions. Default: 5.
    /// </summary>
    public float? PositionTemperature { get; init; }

    /// <summary>
    /// Sampling temperature of the token predicted at each position. 0 picks the most likely token.
    /// Default: 0.
    /// </summary>
    public float? ClassTemperature { get; init; }

    /// <summary>Adds the denoise style token to the prompt when a voice is cloned. Default: true.</summary>
    public bool? Denoise { get; init; }

    /// <summary>
    /// Preprocesses reference audio that a request gives as a path: removes silence, trims long
    /// audio that has no transcript, and adds end punctuation to the transcript. Default: true.
    /// </summary>
    public bool? PreprocessPrompt { get; init; }

    /// <summary>Removes long silences from the generated audio. Default: true.</summary>
    public bool? PostprocessOutput { get; init; }

    /// <summary>
    /// Target length in seconds of each chunk when long text is split. 0 turns chunking off.
    /// Default: 15.
    /// </summary>
    public double? AudioChunkDuration { get; init; }

    /// <summary>
    /// Estimated output length in seconds above which the text is split into chunks. Default: 30.
    /// </summary>
    public double? AudioChunkThreshold { get; init; }

    /// <summary>Seconds of silence added to each end of the output. Default: 0.1.</summary>
    public double? PadDuration { get; init; }

    /// <summary>Seconds of fade in and fade out applied to the output. Default: 0.1.</summary>
    public double? FadeDuration { get; init; }

    /// <summary>Seeds position and class sampling. Default: null, which uses a shared random source.</summary>
    public int? Seed { get; init; }

    /// <summary>The defaults of every OmniVoice model.</summary>
    internal static OmniVoiceGenerationOptions ModelDefaults { get; } = new()
    {
        NumStep = 32,
        GuidanceScale = 2.0f,
        TShift = 0.1,
        LayerPenaltyFactor = 5.0f,
        PositionTemperature = 5.0f,
        ClassTemperature = 0f,
        Denoise = true,
        PreprocessPrompt = true,
        PostprocessOutput = true,
        AudioChunkDuration = 15.0,
        AudioChunkThreshold = 30.0,
        PadDuration = 0.1,
        FadeDuration = 0.1
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal OmniVoiceGenerationOptions WithDefaults(OmniVoiceGenerationOptions defaults) => new()
    {
        Language = Language ?? defaults.Language,
        Instruct = Instruct ?? defaults.Instruct,
        Voice = Voice ?? defaults.Voice,
        Duration = Duration ?? defaults.Duration,
        Speed = Speed ?? defaults.Speed,
        NumStep = NumStep ?? defaults.NumStep,
        GuidanceScale = GuidanceScale ?? defaults.GuidanceScale,
        TShift = TShift ?? defaults.TShift,
        LayerPenaltyFactor = LayerPenaltyFactor ?? defaults.LayerPenaltyFactor,
        PositionTemperature = PositionTemperature ?? defaults.PositionTemperature,
        ClassTemperature = ClassTemperature ?? defaults.ClassTemperature,
        Denoise = Denoise ?? defaults.Denoise,
        PreprocessPrompt = PreprocessPrompt ?? defaults.PreprocessPrompt,
        PostprocessOutput = PostprocessOutput ?? defaults.PostprocessOutput,
        AudioChunkDuration = AudioChunkDuration ?? defaults.AudioChunkDuration,
        AudioChunkThreshold = AudioChunkThreshold ?? defaults.AudioChunkThreshold,
        PadDuration = PadDuration ?? defaults.PadDuration,
        FadeDuration = FadeDuration ?? defaults.FadeDuration,
        Seed = Seed ?? defaults.Seed
    };

    /// <summary>
    /// Checks the values that are set. <see cref="NumStep"/>, <see cref="TShift"/>, <see
    /// cref="AudioChunkThreshold"/>, <see cref="Duration"/> and <see cref="Speed"/> must be greater
    /// than 0. <see cref="GuidanceScale"/>, the temperatures (0 picks greedily), <see
    /// cref="AudioChunkDuration"/> (0 turns chunking off), <see cref="PadDuration"/> and <see
    /// cref="FadeDuration"/> must be 0 or more.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public void Validate()
    {
        if (Duration is { } duration)
            OptionChecks.Positive(duration, nameof(Duration));
        if (Speed is { } speed)
            OptionChecks.Positive(speed, nameof(Speed));
        if (NumStep is { } steps)
            OptionChecks.Positive(steps, nameof(NumStep));
        if (GuidanceScale is { } guidance)
            OptionChecks.NonNegative(guidance, nameof(GuidanceScale));
        if (TShift is { } shift)
            OptionChecks.Positive(shift, nameof(TShift));
        if (LayerPenaltyFactor is { } penalty)
            OptionChecks.Finite(penalty, nameof(LayerPenaltyFactor));
        if (PositionTemperature is { } position)
            OptionChecks.NonNegative(position, nameof(PositionTemperature));
        if (ClassTemperature is { } classTemperature)
            OptionChecks.NonNegative(classTemperature, nameof(ClassTemperature));
        if (AudioChunkDuration is { } chunk)
            OptionChecks.NonNegative(chunk, nameof(AudioChunkDuration));
        if (AudioChunkThreshold is { } threshold)
            OptionChecks.Positive(threshold, nameof(AudioChunkThreshold));
        if (PadDuration is { } pad)
            OptionChecks.NonNegative(pad, nameof(PadDuration));
        if (FadeDuration is { } fade)
            OptionChecks.NonNegative(fade, nameof(FadeDuration));
    }
}

/// <summary>
/// One item of <see cref="OmniVoiceTts.GenerateBatch"/>. A null value uses the batch options.
/// </summary>
public sealed record OmniVoiceRequest
{
    /// <summary>Creates a request for <paramref name="text"/>.</summary>
    public OmniVoiceRequest(string text) => Text = text;

    /// <summary>Text to speak. It must contain characters other than whitespace.</summary>
    public string Text { get; init; }

    /// <summary>Language name or id. Null uses the batch options, or lets the model infer it.</summary>
    public string? Language { get; init; }

    /// <summary>Voice design instruction. Null uses the batch options.</summary>
    public string? Instruct { get; init; }

    /// <summary>
    /// Voice to clone, created with <see cref="OmniVoiceTts.CreateVoice(string, string?, bool)"/>.
    /// Null uses <see cref="RefAudioPath"/>, then the batch options.
    /// </summary>
    public OmniVoiceClonePrompt? Voice { get; init; }

    /// <summary>
    /// Reference WAV path to clone, used when <see cref="Voice"/> is null. It is prepared with the
    /// batch's <see cref="OmniVoiceGenerationOptions.PreprocessPrompt"/>.
    /// </summary>
    public string? RefAudioPath { get; init; }

    /// <summary>
    /// Transcript of <see cref="RefAudioPath"/>. Null uses the transcriber passed to the model.
    /// </summary>
    public string? RefText { get; init; }

    /// <summary>Fixed output duration in seconds. Overrides <see cref="Speed"/>.</summary>
    public double? Duration { get; init; }

    /// <summary>Speech rate multiplier used to estimate the output length, greater than 0.</summary>
    public double? Speed { get; init; }
}
