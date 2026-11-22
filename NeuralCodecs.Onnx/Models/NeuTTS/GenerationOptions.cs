namespace NeuralCodecs.Onnx.Models;

public partial class NeuTTS
{
    /// <summary>
    /// Configuration options for NeuTTS generation.
    /// </summary>
    public class GenerationOptions
    {
        /// <summary>
        /// Maximum number of tokens to generate. Default: 2048.
        /// </summary>
        public int MaxLength { get; set; } = 2048;

        /// <summary>
        /// Temperature for sampling (higher = more random). Default: 1.0.
        /// </summary>
        public float Temperature { get; set; } = 1f;

        /// <summary>
        /// Top-k sampling parameter. Default: 50.
        /// </summary>
        public int TopK { get; set; } = 50;

        /// <summary>
        /// Minimum number of new tokens to generate. Default: 50.
        /// </summary>
        public int MinNewTokens { get; set; } = 50;

        /// <summary>
        /// Whether to use sampling. Default: true.
        /// </summary>
        public bool DoSample { get; set; } = true;

        /// <summary>
        /// Whether to use cache during generation. Default: true.
        /// </summary>
        public bool UseCache { get; set; } = true;

        /// <summary>
        /// Nucleus sampling threshold. Default: 0.8, from the reference model's generation config.
        /// </summary>
        public float TopP { get; set; } = 0.8f;

        /// <summary>
        /// Repetition penalty. Default: 1.1, from the reference model's generation config.
        /// </summary>
        public float RepetitionPenalty { get; set; } = 1.1f;

        public int MinLength { get; set; } = 0;
        public bool Fp16Mode { get; set; } = false;

        /// <summary>
        /// Shares past and present KV buffers. Default: false, because sharing pre-allocates the
        /// cache for the export's full 32768-token context.
        /// </summary>
        public bool PastPresentShareBuffer { get; set; } = false;

        /// <summary>
        /// Optional seed for reproducible sampling.
        /// </summary>
        public int? RandomSeed { get; set; }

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