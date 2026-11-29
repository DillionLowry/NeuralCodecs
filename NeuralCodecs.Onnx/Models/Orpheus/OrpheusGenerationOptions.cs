using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call Orpheus settings. A null value uses the model default, shown in
/// <see cref="Orpheus.DefaultOptions"/>: temperature 0.6, top-k 50, top-p 0.9, repetition
/// penalty 1.15 and sampling on. Keep the repetition penalty at 1.1 or higher.
/// </summary>
public sealed record OrpheusGenerationOptions : SamplingOptions
{
    /// <summary>Voice name from <see cref="OrpheusVoices"/>, ignoring case. Default: "tara".</summary>
    public string? Voice { get; init; }

    /// <summary>Most tokens generated after the prompt, 7 per SNAC frame of about 85 ms. Default: 2048.</summary>
    public int? MaxNewTokens { get; init; }

    /// <summary>Fewest tokens generated after the prompt before an end token is allowed. Default: 0.</summary>
    public int? MinNewTokens { get; init; }

    /// <summary>
    /// Token that ends generation. Default: 128258, the end-of-speech token. 0 or less disables it,
    /// and generation then runs to an end token from genai_config.json or <see cref="MaxNewTokens"/>.
    /// </summary>
    public int? StopTokenId { get; init; }

    /// <summary>
    /// Whether to wrap the prompt in the Orpheus start and end-of-human special tokens. The
    /// fine-tuned checkpoints expect them. Default: true.
    /// </summary>
    public bool? UseSpecialTokens { get; init; }

    /// <summary>
    /// SNAC frames (7 tokens, about 85 ms) per chunk from <see cref="Orpheus.GenerateStreamAsync"/>.
    /// Default: 24, about 2 s.
    /// </summary>
    public int? StreamChunkFrames { get; init; }

    /// <summary>
    /// Beam search settings. Default: null, which samples or picks the most likely token. Streaming
    /// methods return output only after a beam search finishes.
    /// </summary>
    public BeamSearchOptions? Beams { get; init; }

    /// <summary>
    /// Whether to share the past and present KV cache buffers. Default: null, which uses the
    /// export's genai_config.json value (true for GroupQueryAttention exports). On an RTX 3090,
    /// sharing measured 97 vs 91 tok/s on the fp16 exports, and 181 vs 38 tok/s on the
    /// onnx-community q4f16 export.
    /// </summary>
    public bool? PastPresentShareBuffer { get; init; }

    /// <summary>Creates options with every value unset.</summary>
    public OrpheusGenerationOptions()
    {
    }

    private OrpheusGenerationOptions(OrpheusGenerationOptions options, OrpheusGenerationOptions defaults)
        : base(options, defaults)
    {
        Voice = options.Voice ?? defaults.Voice;
        MaxNewTokens = options.MaxNewTokens ?? defaults.MaxNewTokens;
        MinNewTokens = options.MinNewTokens ?? defaults.MinNewTokens;
        StopTokenId = options.StopTokenId ?? defaults.StopTokenId;
        UseSpecialTokens = options.UseSpecialTokens ?? defaults.UseSpecialTokens;
        StreamChunkFrames = options.StreamChunkFrames ?? defaults.StreamChunkFrames;
        Beams = options.Beams ?? defaults.Beams;
        PastPresentShareBuffer = options.PastPresentShareBuffer ?? defaults.PastPresentShareBuffer;
    }

    /// <summary>The defaults of every Orpheus model.</summary>
    internal static OrpheusGenerationOptions ModelDefaults { get; } = new()
    {
        Temperature = 0.6f,
        TopK = 50,
        TopP = 0.9f,
        RepetitionPenalty = 1.15f,
        DoSample = true,
        Voice = OrpheusVoices.Tara,
        MaxNewTokens = 2048,
        MinNewTokens = 0,
        StopTokenId = 128258,
        UseSpecialTokens = true,
        StreamChunkFrames = 24
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal OrpheusGenerationOptions WithDefaults(OrpheusGenerationOptions defaults) => new(this, defaults);

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        OptionChecks.NewTokens(MaxNewTokens, MinNewTokens);
        if (StreamChunkFrames is { } frames)
            OptionChecks.Positive(frames, nameof(StreamChunkFrames));
        Beams?.Validate(this);
        if (Voice is not null && !OrpheusVoices.IsValid(Voice))
            throw new ArgumentOutOfRangeException(nameof(Voice), Voice, $"Voice must be one of: {string.Join(", ", OrpheusVoices.All)}.");
    }

    /// <summary>Repetition penalty 1.2, temperature 1.0 and at most 1024 new tokens.</summary>
    public static OrpheusGenerationOptions Fast => new()
    {
        RepetitionPenalty = 1.2f,
        Temperature = 1.0f,
        MaxNewTokens = 1024
    };

    /// <summary>Repetition penalty 1.1, temperature 0.7, top-p 0.95 and at most 4096 new tokens.</summary>
    public static OrpheusGenerationOptions HighQuality => new()
    {
        RepetitionPenalty = 1.1f,
        Temperature = 0.7f,
        TopP = 0.95f,
        MaxNewTokens = 4096
    };
}
