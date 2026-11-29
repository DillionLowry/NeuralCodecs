using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call NeuTTS settings. A null value uses the model default, shown in
/// <see cref="NeuTTS.DefaultOptions"/>: temperature 1, top-k 50, top-p 0.8, repetition penalty
/// 1.1 and sampling on.
/// </summary>
public sealed record NeuTTSGenerationOptions : SamplingOptions
{
    /// <summary>
    /// Reference voice to speak with. NeuTTS has no built-in voice, so <see cref="NeuTTS.Generate"/>
    /// and <see cref="NeuTTS.GenerateStreamAsync"/> need one. Default: null.
    /// </summary>
    public NeuTTSVoice? Voice { get; init; }

    /// <summary>
    /// Most tokens generated after the prompt. The prompt holds the reference codes and both
    /// texts, usually several hundred tokens, and prompt plus generated tokens stay within the
    /// 2048-token context of the reference implementation. Default: 2048, which leaves the
    /// context as the only limit.
    /// </summary>
    public int? MaxNewTokens { get; init; }

    /// <summary>Fewest tokens generated after the prompt before an end token is allowed, capped at <see cref="MaxNewTokens"/>. Default: 50.</summary>
    public int? MinNewTokens { get; init; }

    /// <summary>
    /// Splits text whose prompt and estimated speech do not fit the generation limit into parts
    /// that are generated one at a time, so long text is not cut off. Used by the audio methods.
    /// The speech code methods always send one prompt. Default: true.
    /// </summary>
    public bool? SplitLongText { get; init; }

    /// <summary>
    /// Ends generation when one token repeats 20 times in a row (mode collapse), which is how FP16
    /// exports fail. Not public while no tested FP16 export works.
    /// </summary>
    internal bool? Fp16Mode { get; init; }

    /// <summary>
    /// Shares past and present KV buffers. Default: false. Sharing needs a GroupQueryAttention
    /// export. The recommended fp32 CUDA export uses MultiHeadAttention and fails with sharing
    /// on. On the official fp32 GQA export, sharing was 2x slower on CUDA, because ORT has no
    /// fp32 CUDA GQA kernel.
    /// </summary>
    public bool? PastPresentShareBuffer { get; init; }

    /// <summary>
    /// Checks that speech codes are in the valid FSQ range before decoding and reports one
    /// outside it with <see cref="InvalidOperationException"/>. Default: true. When false, the
    /// NeuCodec decoder still rejects such codes, with <see cref="ArgumentOutOfRangeException"/>.
    /// </summary>
    public bool? ValidateCodes { get; init; }

    /// <summary>
    /// Applies <see cref="OutputGain"/> and clips to [-1, 1], in one-shot and streaming generation
    /// alike. Default: true.
    /// </summary>
    public bool? ApplyPostProcessing { get; init; }

    /// <summary>Output gain used by post-processing, from 0 to 2. Default: 1.</summary>
    public float? OutputGain { get; init; }

    /// <summary>Creates options with every value unset.</summary>
    public NeuTTSGenerationOptions()
    {
    }

    private NeuTTSGenerationOptions(NeuTTSGenerationOptions options, NeuTTSGenerationOptions defaults)
        : base(options, defaults)
    {
        Voice = options.Voice ?? defaults.Voice;
        MaxNewTokens = options.MaxNewTokens ?? defaults.MaxNewTokens;
        MinNewTokens = options.MinNewTokens ?? defaults.MinNewTokens;
        SplitLongText = options.SplitLongText ?? defaults.SplitLongText;
        Fp16Mode = options.Fp16Mode ?? defaults.Fp16Mode;
        PastPresentShareBuffer = options.PastPresentShareBuffer ?? defaults.PastPresentShareBuffer;
        ValidateCodes = options.ValidateCodes ?? defaults.ValidateCodes;
        ApplyPostProcessing = options.ApplyPostProcessing ?? defaults.ApplyPostProcessing;
        OutputGain = options.OutputGain ?? defaults.OutputGain;
    }

    /// <summary>The defaults of every NeuTTS model.</summary>
    internal static NeuTTSGenerationOptions ModelDefaults { get; } = new()
    {
        Temperature = 1f,
        TopK = 50,
        TopP = 0.8f,
        RepetitionPenalty = 1.1f,
        DoSample = true,
        MaxNewTokens = NeuTTS.MaxContextTokens,
        MinNewTokens = 50,
        SplitLongText = true,
        Fp16Mode = false,
        PastPresentShareBuffer = false,
        ValidateCodes = true,
        ApplyPostProcessing = true,
        OutputGain = 1f
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal NeuTTSGenerationOptions WithDefaults(NeuTTSGenerationOptions defaults) => new(this, defaults);

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        if (MaxNewTokens is { } max)
            OptionChecks.Positive(max, nameof(MaxNewTokens));
        if (MinNewTokens is { } min)
            OptionChecks.NonNegative(min, nameof(MinNewTokens));
        if (OutputGain is { } gain)
            OptionChecks.InRange(gain, 0, 2, nameof(OutputGain));
    }
}
