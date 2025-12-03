namespace NeuralCodecs.Onnx.Models;

public partial class NeuTTSModel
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

        public float TopP { get; set; } = 0.95f;
        public float RepetitionPenalty { get; set; } = 1.15f;
        public int MinLength { get; set; } = 0;
        public bool Fp16Mode { get; set; } = false;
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