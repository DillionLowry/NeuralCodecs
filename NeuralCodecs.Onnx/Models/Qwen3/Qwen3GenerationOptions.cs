using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call Qwen3-TTS settings. A null value uses the model default, shown in
/// <see cref="Qwen3TTS.DefaultOptions"/>: temperature 0.9, top-k 50, top-p 1, repetition
/// penalty 1.05 and sampling on, for the talker and the sub-talker alike.
/// </summary>
/// <remarks>
/// The voice comes from one of <see cref="Speaker"/> (CustomVoice models), <see cref="Instruct"/>
/// (VoiceDesign and CustomVoice models) or <see cref="Voice"/> (Base models). Options the loaded
/// model type cannot honor are rejected when generation starts.
/// </remarks>
public sealed record Qwen3GenerationOptions : SamplingOptions
{
    /// <summary>
    /// Reference voice to clone. Requires a Base model. Create one with <see
    /// cref="Qwen3TTS.CreateVoice"/>. Default: null.
    /// </summary>
    public Qwen3Voice? Voice { get; init; }

    /// <summary>
    /// "auto" or a language the model lists, such as "english" or "chinese", in any case. Dialect
    /// keys such as "beijing_dialect" are accepted. Other values are rejected. Default: "auto".
    /// </summary>
    public string? Language { get; init; }

    /// <summary>Built-in speaker name. Requires a CustomVoice model. Default: null.</summary>
    public string? Speaker { get; init; }

    /// <summary>
    /// Natural-language voice or style instruction. Requires a VoiceDesign or CustomVoice model.
    /// Default: null.
    /// </summary>
    public string? Instruct { get; init; }

    /// <summary>Most codec frames to generate, 80 ms each. Default: 1024.</summary>
    public int? MaxNewTokens { get; init; }

    /// <summary>
    /// Sampling of the sub-talker, which predicts the remaining code groups of each frame. Unset
    /// values use the defaults in <see cref="Qwen3TTS.DefaultOptions"/>.
    /// </summary>
    public Qwen3SubtalkerOptions? Subtalker { get; init; }

    /// <summary>
    /// Chunking of <see cref="Qwen3TTS.GenerateStreaming"/> and <see
    /// cref="Qwen3TTS.GenerateStreamAsync"/>. Unset values use the defaults in <see
    /// cref="Qwen3TTS.DefaultOptions"/>.
    /// </summary>
    public Qwen3StreamingSettings? Streaming { get; init; }

    /// <summary>Creates options with every value unset.</summary>
    public Qwen3GenerationOptions()
    {
    }

    private Qwen3GenerationOptions(Qwen3GenerationOptions options, Qwen3GenerationOptions defaults)
        : base(options, defaults)
    {
        Voice = options.Voice ?? defaults.Voice;
        Language = options.Language ?? defaults.Language;
        Speaker = options.Speaker ?? defaults.Speaker;
        Instruct = options.Instruct ?? defaults.Instruct;
        MaxNewTokens = options.MaxNewTokens ?? defaults.MaxNewTokens;
        Subtalker = Qwen3SubtalkerOptions.Merge(options.Subtalker, defaults.Subtalker);
        Streaming = Qwen3StreamingSettings.Merge(options.Streaming, defaults.Streaming);
    }

    /// <summary>The defaults of every Qwen3-TTS model.</summary>
    internal static Qwen3GenerationOptions ModelDefaults { get; } = new()
    {
        Temperature = 0.9f,
        TopK = 50,
        TopP = 1.0f,
        RepetitionPenalty = 1.05f,
        DoSample = true,
        Language = "auto",
        MaxNewTokens = 1024,
        Subtalker = new Qwen3SubtalkerOptions
        {
            DoSample = true,
            TopK = 50,
            TopP = 1.0f,
            Temperature = 0.9f
        },
        Streaming = new Qwen3StreamingSettings
        {
            ChunkSizeFrames = 10,
            OverlapFrames = 3,
            DecodeChunks = true
        }
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal Qwen3GenerationOptions WithDefaults(Qwen3GenerationOptions defaults) => new(this, defaults);

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        if (MaxNewTokens is { } max)
            OptionChecks.Positive(max, nameof(MaxNewTokens));
        Subtalker?.Validate();
        Streaming?.Validate();
    }
}

/// <summary>
/// Sub-talker sampling settings of <see cref="Qwen3GenerationOptions.Subtalker"/>. A null value
/// uses the model default.
/// </summary>
public sealed record Qwen3SubtalkerOptions
{
    /// <summary>Whether to sample. False picks the most likely code. Default: true.</summary>
    public bool? DoSample { get; init; }

    /// <summary>Top-k sampling. Default: 50.</summary>
    public int? TopK { get; init; }

    /// <summary>Top-p sampling. Default: 1.</summary>
    public float? TopP { get; init; }

    /// <summary>Sampling temperature. Default: 0.9.</summary>
    public float? Temperature { get; init; }

    internal static Qwen3SubtalkerOptions? Merge(Qwen3SubtalkerOptions? options, Qwen3SubtalkerOptions? defaults) =>
        options is null ? defaults
        : defaults is null ? options
        : new Qwen3SubtalkerOptions
        {
            DoSample = options.DoSample ?? defaults.DoSample,
            TopK = options.TopK ?? defaults.TopK,
            TopP = options.TopP ?? defaults.TopP,
            Temperature = options.Temperature ?? defaults.Temperature
        };

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public void Validate() => OptionChecks.Sampling(DoSample, Temperature, TopK, TopP, "Subtalker");
}

/// <summary>
/// Streaming settings of <see cref="Qwen3GenerationOptions.Streaming"/>. A null value uses the
/// model default.
/// </summary>
public sealed record Qwen3StreamingSettings
{
    /// <summary>
    /// Codec frames per chunk. Lower values reduce latency but add overhead. Each frame is
    /// 80 ms. Default: 10.
    /// </summary>
    public int? ChunkSizeFrames { get; init; }

    /// <summary>
    /// Frames of the previous chunk decoded again as context for each chunk. The overlapping audio
    /// is crossfaded, which removes clicks the codec decoder's receptive field causes at chunk
    /// boundaries. 0 turns it off. Must be less than <see cref="ChunkSizeFrames"/>. Default: 3.
    /// </summary>
    public int? OverlapFrames { get; init; }

    /// <summary>
    /// Whether <see cref="Qwen3TTS.GenerateStreaming"/> decodes each chunk to audio. False yields
    /// only the codes. <see cref="Qwen3TTS.GenerateStreamAsync"/> always decodes and rejects false.
    /// Default: true.
    /// </summary>
    public bool? DecodeChunks { get; init; }

    internal static Qwen3StreamingSettings? Merge(Qwen3StreamingSettings? options, Qwen3StreamingSettings? defaults) =>
        options is null ? defaults
        : defaults is null ? options
        : new Qwen3StreamingSettings
        {
            ChunkSizeFrames = options.ChunkSizeFrames ?? defaults.ChunkSizeFrames,
            OverlapFrames = options.OverlapFrames ?? defaults.OverlapFrames,
            DecodeChunks = options.DecodeChunks ?? defaults.DecodeChunks
        };

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public void Validate()
    {
        if (ChunkSizeFrames is { } chunk)
            OptionChecks.Positive(chunk, nameof(ChunkSizeFrames));
        if (OverlapFrames is { } overlap)
        {
            OptionChecks.NonNegative(overlap, nameof(OverlapFrames));
            if (ChunkSizeFrames is { } size && overlap >= size)
            {
                throw new ArgumentOutOfRangeException(nameof(OverlapFrames), overlap,
                    $"OverlapFrames must be 0 or more and less than ChunkSizeFrames ({size}).");
            }
        }
    }
}

/// <summary>
/// One item of <see cref="Qwen3TTS.GenerateBatch(IReadOnlyList{Qwen3Request}, int?, CancellationToken)"/>.
/// </summary>
/// <param name="Text">Text to speak.</param>
/// <param name="Options">Settings of this item. Null uses the model defaults.</param>
public sealed record Qwen3Request(string Text, Qwen3GenerationOptions? Options = null);
