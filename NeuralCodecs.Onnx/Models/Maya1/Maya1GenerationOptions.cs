using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call Maya1 settings. A null value uses the model default, shown in
/// <see cref="Maya1.DefaultOptions"/>: temperature 0.4, top-k 50, top-p 0.9, repetition penalty
/// 1.1 and sampling on.
/// </summary>
public sealed record Maya1GenerationOptions : SamplingOptions
{
    /// <summary>
    /// Description of the voice, such as "Deep male voice with British accent". It must not hold a
    /// double quote. See <see cref="Maya1VoiceDescriptions"/>. Default: "Young female voice with
    /// friendly tone".
    /// </summary>
    public string? Description { get; init; }

    /// <summary>
    /// Most tokens generated after the prompt. Default: 1000, about 12 seconds of audio (7 tokens
    /// per 2048-sample SNAC frame at 24 kHz).
    /// </summary>
    public int? MaxNewTokens { get; init; }

    /// <summary>Fewest tokens generated after the prompt before an end token is allowed. Default: 0.</summary>
    public int? MinNewTokens { get; init; }

    /// <summary>
    /// Whether to stop when the same 7 tokens (one SNAC frame) appear twice in a row, dropping the
    /// repeat. Any repeat ends generation, including one the speech needed. Default: false.
    /// </summary>
    public bool? DetectRepetitionLoops { get; init; }

    /// <summary>
    /// SNAC frames (7 tokens, about 85 ms) per chunk from <see cref="Maya1.GenerateStreamAsync"/>.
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
    /// export's genai_config.json value.
    /// </summary>
    public bool? PastPresentShareBuffer { get; init; }

    /// <summary>Creates options with every value unset.</summary>
    public Maya1GenerationOptions()
    {
    }

    private Maya1GenerationOptions(Maya1GenerationOptions options, Maya1GenerationOptions defaults)
        : base(options, defaults)
    {
        Description = options.Description ?? defaults.Description;
        MaxNewTokens = options.MaxNewTokens ?? defaults.MaxNewTokens;
        MinNewTokens = options.MinNewTokens ?? defaults.MinNewTokens;
        DetectRepetitionLoops = options.DetectRepetitionLoops ?? defaults.DetectRepetitionLoops;
        StreamChunkFrames = options.StreamChunkFrames ?? defaults.StreamChunkFrames;
        Beams = options.Beams ?? defaults.Beams;
        PastPresentShareBuffer = options.PastPresentShareBuffer ?? defaults.PastPresentShareBuffer;
    }

    /// <summary>The defaults of every Maya1 model.</summary>
    internal static Maya1GenerationOptions ModelDefaults { get; } = new()
    {
        Temperature = 0.4f,
        TopK = 50,
        TopP = 0.9f,
        RepetitionPenalty = 1.1f,
        DoSample = true,
        Description = Maya1VoiceDescriptions.FriendlyFemale,
        MaxNewTokens = 1000,
        MinNewTokens = 0,
        DetectRepetitionLoops = false,
        StreamChunkFrames = 24
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal Maya1GenerationOptions WithDefaults(Maya1GenerationOptions defaults) => new(this, defaults);

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    /// <exception cref="ArgumentException"><see cref="Description"/> is empty or holds a double quote.</exception>
    public override void Validate()
    {
        base.Validate();
        OptionChecks.NewTokens(MaxNewTokens, MinNewTokens);
        if (StreamChunkFrames is { } frames)
            OptionChecks.Positive(frames, nameof(StreamChunkFrames));
        Beams?.Validate(this);
        if (Description is not null)
            Maya1.CheckDescription(Description, nameof(Description));
    }

    /// <summary>Temperature 0.3, top-p 0.95, repetition penalty 1.15 and at most 2000 new tokens.</summary>
    public static Maya1GenerationOptions HighQuality => new()
    {
        Temperature = 0.3f,
        TopP = 0.95f,
        RepetitionPenalty = 1.15f,
        MaxNewTokens = 2000
    };

    /// <summary>Temperature 0.5, top-p 0.85, repetition penalty 1.1 and at most 800 new tokens.</summary>
    public static Maya1GenerationOptions Fast => new()
    {
        Temperature = 0.5f,
        TopP = 0.85f,
        RepetitionPenalty = 1.1f,
        MaxNewTokens = 800
    };
}
