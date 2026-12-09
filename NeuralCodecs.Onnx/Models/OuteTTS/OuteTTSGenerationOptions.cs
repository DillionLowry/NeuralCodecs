using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// How <see cref="OuteTTS.Generate"/> splits the text.
/// </summary>
public enum OuteTTSGenerationType
{
    /// <summary>The whole text in one pass, for shorter texts.</summary>
    Regular,

    /// <summary>One sentence group after another, for longer texts.</summary>
    Chunked,

    /// <summary>
    /// Sentence groups generated at the same time, up to <see cref="OuteTTSGenerationOptions.MaxBatchSize"/>.
    /// </summary>
    Batch
}

/// <summary>
/// Per-call OuteTTS settings. A null value uses the model default, shown in
/// <see cref="OuteTTS.DefaultOptions"/>: temperature 0.4, top-k 40, top-p 0.9, min-p 0.05 and a
/// repetition penalty of 1.1 over the last 64 tokens, as the OuteTTS model card recommends.
/// </summary>
public sealed record OuteTTSGenerationOptions : SamplingOptions
{
    /// <summary>
    /// Speaker profile for voice cloning. Default: null, which uses the model's own voice. An
    /// empty profile, such as <see cref="OuteTTSSpeakerProfile.None"/>, does the same.
    /// </summary>
    public OuteTTSSpeakerProfile? Speaker { get; init; }

    /// <summary>
    /// Most tokens generated after the prompt, about 150 per second of audio. The prompt and the
    /// generated tokens also stay within the 8192-token context the model was trained with.
    /// Default: 7000.
    /// </summary>
    public int? MaxNewTokens { get; init; }

    /// <summary>Fewest tokens generated after the prompt before an end token is allowed. Default: 0.</summary>
    /// <remarks>
    /// The C# sampler (see <see cref="RepetitionPenaltyRange"/>) blocks the end-of-sequence and
    /// audio end tokens until this many tokens exist. GenAI's search blocks only the export's
    /// end-of-sequence tokens, so the audio end token can still stop it earlier.
    /// </remarks>
    public int? MinNewTokens { get; init; }

    /// <summary>
    /// Min-p sampling: tokens less likely than <c>MinP</c> times the most likely token are
    /// dropped after top-k and top-p. Default: 0.05, as the OuteTTS model card recommends. Zero
    /// turns it off.
    /// </summary>
    /// <remarks>
    /// ONNX Runtime GenAI has no min-p, so a value above zero samples each token in C# (<see
    /// cref="RepetitionPenaltyRange"/> describes the cost).
    /// </remarks>
    public float? MinP { get; init; }

    /// <summary>
    /// Number of most recent tokens, prompt included, that the repetition penalty applies to.
    /// Default: 64. The OuteTTS model card calls this critical: penalizing the whole context
    /// degrades the audio. Zero or less penalizes the whole sequence.
    /// </summary>
    /// <remarks>
    /// ONNX Runtime GenAI applies its repetition penalty to the whole sequence. When this is
    /// above zero (and <see cref="SamplingOptions.RepetitionPenalty"/> is not 1), or <see
    /// cref="MinP"/> is above zero, OuteTTS samples each token in C# from the model logits
    /// instead of with GenAI's search. That copies the logits to the CPU every step and does not
    /// support <see cref="Beams"/>. Set both to zero to use GenAI's search and beam search.
    /// </remarks>
    public int? RepetitionPenaltyRange { get; init; }

    /// <summary>How the text is split. Default: <see cref="OuteTTSGenerationType.Regular"/>.</summary>
    public OuteTTSGenerationType? GenerationType { get; init; }

    /// <summary>
    /// Number of text chunks that <see cref="OuteTTSGenerationType.Batch"/> generates at the same
    /// time. Default: 4. Each running chunk holds its own KV cache, about 256 MB at 7000 tokens
    /// with the 1B fp16 export. On an RTX 3090, throughput rose from 190 tokens/s with one chunk
    /// to 219 with four, and did not rise further with 8 or 16.
    /// </summary>
    public int? MaxBatchSize { get; init; }

    /// <summary>
    /// Beam search settings. Default: null, which samples or picks the most likely token. Beam
    /// search needs <see cref="MinP"/> and <see cref="RepetitionPenaltyRange"/> set to 0.
    /// </summary>
    public BeamSearchOptions? Beams { get; init; }

    /// <summary>
    /// Whether to share the past and present KV cache buffers. Default: null, which uses the
    /// export's genai_config.json value. The GenAI model builder sets it to true for
    /// GroupQueryAttention exports and false for MultiHeadAttention exports, which fail with
    /// sharing on. On the official fp16 GQA export, sharing measured 229 vs 200 tok/s on an RTX
    /// 3090 at 7000 tokens.
    /// </summary>
    public bool? PastPresentShareBuffer { get; init; }

    /// <summary>
    /// Whether to process decoded audio as the outetts package does: decode in pieces of 2048
    /// codec frames (about 27 s), fade each piece in and out over 15 ms, then normalize the
    /// result to -18 LUFS with a -1 dBFS peak limit. False decodes all frames at once and returns
    /// the raw decoder output. Default: true.
    /// </summary>
    public bool? ApplyPostProcessing { get; init; }

    /// <summary>Creates options with every value unset.</summary>
    public OuteTTSGenerationOptions()
    {
    }

    private OuteTTSGenerationOptions(OuteTTSGenerationOptions options, OuteTTSGenerationOptions defaults)
        : base(options, defaults)
    {
        Speaker = options.Speaker ?? defaults.Speaker;
        MaxNewTokens = options.MaxNewTokens ?? defaults.MaxNewTokens;
        MinNewTokens = options.MinNewTokens ?? defaults.MinNewTokens;
        MinP = options.MinP ?? defaults.MinP;
        RepetitionPenaltyRange = options.RepetitionPenaltyRange ?? defaults.RepetitionPenaltyRange;
        GenerationType = options.GenerationType ?? defaults.GenerationType;
        MaxBatchSize = options.MaxBatchSize ?? defaults.MaxBatchSize;
        Beams = options.Beams ?? defaults.Beams;
        PastPresentShareBuffer = options.PastPresentShareBuffer ?? defaults.PastPresentShareBuffer;
        ApplyPostProcessing = options.ApplyPostProcessing ?? defaults.ApplyPostProcessing;
    }

    /// <summary>The defaults of every OuteTTS model.</summary>
    internal static OuteTTSGenerationOptions ModelDefaults { get; } = new()
    {
        Temperature = 0.4f,
        TopK = 40,
        TopP = 0.9f,
        RepetitionPenalty = 1.1f,
        DoSample = true,
        MaxNewTokens = 7000,
        MinNewTokens = 0,
        MinP = 0.05f,
        RepetitionPenaltyRange = 64,
        GenerationType = OuteTTSGenerationType.Regular,
        MaxBatchSize = 4,
        ApplyPostProcessing = true
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal OuteTTSGenerationOptions WithDefaults(OuteTTSGenerationOptions defaults) => new(this, defaults);

    /// <summary>
    /// Whether these merged options need the C# sampler: min-p or a windowed repetition penalty is set.
    /// </summary>
    internal bool NeedsSampler =>
        MinP > 0f || (RepetitionPenaltyRange > 0 && RepetitionPenalty != 1f);

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    /// <exception cref="ArgumentException">The speaker profile is invalid.</exception>
    public override void Validate()
    {
        base.Validate();
        OptionChecks.NewTokens(MaxNewTokens, MinNewTokens);
        if (MinP is { } minP)
            OptionChecks.InRange(minP, 0, 1, nameof(MinP));
        if (MaxBatchSize is { } batch)
            OptionChecks.Positive(batch, nameof(MaxBatchSize));
        if (GenerationType is { } type && !Enum.IsDefined(type))
            throw new ArgumentOutOfRangeException(nameof(GenerationType), type, "GenerationType is not a defined value.");
        Beams?.Validate(this);
        if (Beams is { NumBeams: > 1 } && NeedsSampler)
        {
            throw new ArgumentOutOfRangeException(nameof(Beams), Beams.NumBeams,
                $"{nameof(MinP)} and {nameof(RepetitionPenaltyRange)} need a single beam. Set both to 0 to use beam search.");
        }

        Speaker?.Validate();
    }

    /// <summary>Temperature 0.6, repetition penalty 1.15 and at most 4000 new tokens.</summary>
    public static OuteTTSGenerationOptions Fast => new()
    {
        Temperature = 0.6f,
        RepetitionPenalty = 1.15f,
        MaxNewTokens = 4000
    };

    /// <summary>Temperature 0.3, repetition penalty 1.05, top-p 0.95 and at most 6000 new tokens.</summary>
    public static OuteTTSGenerationOptions HighQuality => new()
    {
        Temperature = 0.3f,
        RepetitionPenalty = 1.05f,
        TopP = 0.95f,
        MaxNewTokens = 6000
    };

    /// <summary>
    /// Options for speaking with a cloned voice: the default sampling and at most 5000 new tokens.
    /// Set <see cref="Speaker"/> to the speaker profile.
    /// </summary>
    public static OuteTTSGenerationOptions VoiceCloning => new()
    {
        Temperature = 0.4f,
        RepetitionPenalty = 1.1f,
        MaxNewTokens = 5000
    };
}
