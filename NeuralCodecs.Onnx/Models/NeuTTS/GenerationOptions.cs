using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

public partial class NeuTTS
{
    /// <summary>
    /// Configuration options for NeuTTS generation.
    /// </summary>
    public class GenerationOptions : SamplingOptions
    {
        /// <summary>
        /// Creates options with the defaults for this model: temperature 1, top-k 50, top-p 0.8 and
        /// repetition penalty 1.1.
        /// </summary>
        public GenerationOptions() : base(temperature: 1f, topK: 50, topP: 0.8f, repetitionPenalty: 1.1f)
        {
        }

        /// <summary>
        /// NeuCodec codes of the reference voice, used by <see cref="NeuTTS.Synthesize(string,
        /// GenerationOptions?, CancellationToken)"/> and <see
        /// cref="NeuTTS.SynthesizeStreamAsync(string, GenerationOptions?, CancellationToken)"/>.
        /// Load them with <see cref="NeuTTS.LoadReferenceCodes"/>.
        /// </summary>
        public long[]? ReferenceCodes { get; set; }

        /// <summary>
        /// Transcript of the reference audio that <see cref="ReferenceCodes"/> encode.
        /// </summary>
        public string? ReferenceText { get; set; }

        /// <summary>
        /// Maximum sequence length in tokens, prompt included (GenAI <c>max_length</c>). The prompt
        /// holds the reference codes and both texts, so it is usually several hundred tokens.
        /// Generation stops when the prompt plus the generated tokens reach it. Must be larger
        /// than the prompt. Default: 2048, the context length of the reference implementation.
        /// </summary>
        public int MaxLength { get; set; } = 2048;

        /// <summary>
        /// Splits text whose prompt and estimated speech exceed <see cref="MaxLength"/> into parts
        /// that are generated one at a time, so long text is not cut off. Used by the synthesis
        /// and audio streaming methods. The speech code methods always send one prompt.
        /// Default: true.
        /// </summary>
        public bool SplitLongText { get; set; } = true;

        /// <summary>
        /// Minimum number of new tokens to generate. Default: 50.
        /// </summary>
        public int MinNewTokens { get; set; } = 50;

        /// <summary>
        /// Minimum sequence length in tokens, prompt included (GenAI <c>min_length</c>). Must be
        /// between 0 and <see cref="MaxLength"/>. The prompt length plus <see cref="MinNewTokens"/>
        /// is used when larger. Default: 0.
        /// </summary>
        public int MinLength { get; set; } = 0;

        /// <summary>
        /// Ends generation when one token repeats 20 times in a row (mode collapse), which is how FP16
        /// exports fail. Not public while no tested FP16 export works.
        /// </summary>
        internal bool Fp16Mode { get; set; }

        /// <summary>
        /// Shares past and present KV buffers. Default: false. Sharing needs a GroupQueryAttention
        /// export. The recommended fp32 CUDA export uses MultiHeadAttention and fails with sharing
        /// on. On the official fp32 GQA export, sharing was 2x slower on CUDA, because ORT has no
        /// fp32 CUDA GQA kernel.
        /// </summary>
        public bool PastPresentShareBuffer { get; set; } = false;

        /// <summary>
        /// Checks that speech codes are in the valid FSQ range before decoding and reports one
        /// outside it with <see cref="InvalidOperationException"/>. Default: true. When false, the
        /// NeuCodec decoder still rejects such codes, with <see cref="ArgumentOutOfRangeException"/>.
        /// </summary>
        public bool ValidateCodes { get; set; } = true;

        /// <summary>
        /// Applies <see cref="OutputGain"/> and clips to [-1, 1], in one-shot and streaming
        /// synthesis alike. Default: true.
        /// </summary>
        public bool ApplyPostProcessing { get; set; } = true;

        /// <summary>
        /// Output gain used by post-processing (0.0 to 2.0). Default: 1.0.
        /// </summary>
        public float OutputGain { get; set; } = 1.0f;

        /// <summary>
        /// Checks the sampling settings, then the length and gain settings. The length settings
        /// are checked against the prompt again when generation starts.
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
        public override void Validate()
        {
            base.Validate();
            OptionChecks.Positive(MaxLength, nameof(MaxLength));
            OptionChecks.InRange(MinLength, 0, MaxLength, nameof(MinLength));
            OptionChecks.NonNegative(MinNewTokens, nameof(MinNewTokens));
            OptionChecks.InRange(OutputGain, 0, 2, nameof(OutputGain));
        }

        /// <summary>
        /// The default sampling and length settings.
        /// </summary>
        public static GenerationOptions Default => new();

    }
}