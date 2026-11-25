using NeuralCodecs.Onnx.Config;
namespace NeuralCodecs.Onnx.Models;

public partial class NeuTTS
{
    /// <summary>
    /// Configuration options for NeuTTS generation.
    /// </summary>
    public class GenerationOptions : SamplingOptions
    {
        public GenerationOptions() : base(temperature: 1f, topK: 50, topP: 0.8f, repetitionPenalty: 1.1f)
        {
        }

        /// <summary>
        /// NeuCodec codes of the reference voice, used by <see cref="NeuTTS.Synthesize(string, GenerationOptions?, CancellationToken)"/>
        /// and <see cref="NeuTTS.SynthesizeStreamAsync(string, GenerationOptions?, CancellationToken)"/>.
        /// Load them with <see cref="NeuTTS.LoadReferenceCodes"/>.
        /// </summary>
        public long[]? ReferenceCodes { get; set; }

        /// <summary>Transcript of the reference audio that <see cref="ReferenceCodes"/> encode.</summary>
        public string? ReferenceText { get; set; }

        /// <summary>
        /// Maximum number of tokens to generate. Default: 2048.
        /// </summary>
        public int MaxLength { get; set; } = 2048;

        /// <summary>
        /// Minimum number of new tokens to generate. Default: 50.
        /// </summary>
        public int MinNewTokens { get; set; } = 50;

        /// <summary>
        /// Whether to use cache during generation. Default: true.
        /// </summary>
        public bool UseCache { get; set; } = true;

        public int MinLength { get; set; } = 0;
        public bool Fp16Mode { get; set; } = false;

        /// <summary>
        /// Shares past and present KV buffers. Default: false. Sharing needs a GroupQueryAttention export.
        /// The recommended fp32 CUDA export uses MultiHeadAttention and fails with sharing on. On the official
        /// fp32 GQA export, sharing was 2x slower on CUDA, because ORT has no fp32 CUDA GQA kernel.
        /// </summary>
        public bool PastPresentShareBuffer { get; set; } = false;

        /// <summary>
        /// Checks that speech codes are in the valid FSQ range before decoding. Default: true.
        /// </summary>
        public bool ValidateCodes { get; set; } = true;

        /// <summary>
        /// Applies output gain and clipping. Null uses the method default: enabled for streaming
        /// and disabled for Synthesize.
        /// </summary>
        public bool? ApplyPostProcessing { get; set; }

        /// <summary>
        /// Output gain used by post-processing (0.0 to 2.0). Default: 1.0.
        /// </summary>
        public float OutputGain { get; set; } = 1.0f;

        /// <summary>
        /// Default options optimized for quality.
        /// </summary>
        public static GenerationOptions Default => new();
        public static GenerationOptions Fp16Default => new()
        {
            //DoSample = true,
            //Temperature = 0.7f,
            TopK = 50,
            TopP = 0.8f,
            RepetitionPenalty = 1.1f,
            Fp16Mode =true
        };
        /// <summary>
        /// Options for fast generation.
        /// </summary>
        public static GenerationOptions Fast => new()
        {
            MaxLength = 1024,
            MinNewTokens = 25,
            Temperature = 1.2f
        };

        /// <summary>
        /// Options for high-quality generation.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            MaxLength = 4096,
            Temperature = 0.8f,
            TopK = 100,
            MinNewTokens = 100
        };
    }
}