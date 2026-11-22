using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Modules.OuteTTS;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the OuteTTS model. OuteTTS is a Llama-backbone text-to-speech model that
/// uses DAC for audio decoding. Based on OuteAI/Llama-OuteTTS-1.0-1B.
/// </summary>
public class OuteTTSConfig : IModelConfig
{
    /// <summary>
    /// Token ID for beginning-of-sequence marker.
    /// </summary>
    public const int BosTokenId = 133309;

    /// <summary>
    /// Token ID for end-of-sequence marker.
    /// </summary>
    public const int EosTokenId = 133310;

    /// <summary>
    /// Token ID for text input start marker.
    /// </summary>
    public const int TextStartTokenId = 133311;

    /// <summary>
    /// Token ID for text input end marker.
    /// </summary>
    public const int TextEndTokenId = 133312;

    /// <summary>
    /// Token ID for audio output start marker.
    /// </summary>
    public const int AudioStartTokenId = 133317;

    /// <summary>
    /// Token ID for audio output end marker.
    /// </summary>
    public const int AudioEndTokenId = 133318;

    /// <summary>
    /// Total vocabulary size including special tokens.
    /// </summary>
    public const int VocabSize = 134400;

    /// <summary>
    /// Maximum position embeddings (context length).
    /// </summary>
    public const int MaxPositionEmbeddings = 131072;

    /// <summary>
    /// Original max position embeddings before RoPE scaling.
    /// </summary>
    public const int OriginalMaxPositionEmbeddings = 8192;

    /// <summary>
    /// Gets or sets the device configuration for model execution.
    /// </summary>
    [JsonIgnore]
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <summary>
    /// Gets or sets the audio sample rate. OuteTTS outputs at 24kHz (DAC Speech).
    /// </summary>
    [JsonIgnore]
    public int SampleRate { get; set; } = 24000;

    /// <summary>
    /// Gets or sets the architecture name.
    /// </summary>
    [JsonIgnore]
    public string Architecture { get; set; } = "OuteTTS";

    /// <summary>
    /// Gets or sets the model version.
    /// </summary>
    [JsonIgnore]
    public string Version { get; set; } = "1.0.0";

    /// <summary>
    /// Gets or sets additional metadata.
    /// </summary>
    [JsonIgnore]
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>
    {
        { "model_type", "text-to-speech" },
        { "codec", "dac" },
        { "framework", "onnx-genai" },
        { "base_model", "Llama-3.2-1B" },
        { "codebooks", "2" }
    };

    /// <summary>
    /// Gets or sets the model path.
    /// </summary>
    [JsonIgnore]
    public string? ModelPath { get; set; }

    /// <summary>
    /// Available language options for OuteTTS (based on training data).
    /// </summary>
    public static class Languages
    {
        // High training data languages
        public const string English = "en";

        public const string Arabic = "ar";
        public const string Chinese = "zh";
        public const string Dutch = "nl";
        public const string French = "fr";
        public const string German = "de";
        public const string Italian = "it";
        public const string Japanese = "ja";
        public const string Korean = "ko";
        public const string Lithuanian = "lt";
        public const string Russian = "ru";
        public const string Spanish = "es";

        // Moderate training data languages
        public const string Portuguese = "pt";

        public const string Belarusian = "be";
        public const string Bengali = "bn";
        public const string Georgian = "ka";
        public const string Hungarian = "hu";
        public const string Latvian = "lv";
        public const string Persian = "fa";
        public const string Polish = "pl";
        public const string Swahili = "sw";
        public const string Tamil = "ta";
        public const string Ukrainian = "uk";

        public static readonly string[] HighQuality = {
            English, Arabic, Chinese, Dutch, French, German, Italian,
            Japanese, Korean, Lithuanian, Russian, Spanish
        };

        public static readonly string[] Moderate = {
            Portuguese, Belarusian, Bengali, Georgian, Hungarian,
            Latvian, Persian, Polish, Swahili, Tamil, Ukrainian
        };

        public static readonly string[] All = [.. HighQuality, .. Moderate];
    }

    /// <summary>
    /// Generation type for text-to-speech synthesis.
    /// </summary>
    public enum GenerationType
    {
        /// <summary>
        /// Standard generation for shorter texts (single pass).
        /// </summary>
        Regular,

        /// <summary>
        /// Splits text into chunks for better processing of longer texts (recommended for
        /// single-text generation).
        /// </summary>
        Chunked,

        /// <summary>
        /// Optimized batch generation for processing multiple text chunks simultaneously. Requires
        /// async batch-capable backends. Uses parallel processing.
        /// </summary>
        Batch,

        /// <summary>
        /// Experimental guided generation by words.
        /// </summary>
        GuidedWords,

        /// <summary>
        /// Streaming generation (not yet implemented).
        /// </summary>
        Stream
    }

    /// <summary>
    /// Configuration options for OuteTTS generation. Based on the recommended sampling
    /// configuration from the model documentation.
    /// </summary>
    public class GenerationOptions
    {
        /// <summary>
        /// Language code for speech synthesis. Default: "en" (English).
        /// </summary>
        public string Language { get; set; } = Languages.English;

        /// <summary>
        /// Speaker profile for voice cloning. Can be default speaker ID or custom speaker profile.
        /// </summary>
        public SpeakerProfile? Speaker { get; set; } = SpeakerProfile.None;

        /// <summary>
        /// Maximum number of tokens to generate. Default: 8192 (OuteTTS max context). Recommended
        /// to stay under 7000 tokens for best results.
        /// </summary>
        public int MaxLength { get; set; } = 7000;

        /// <summary>
        /// Repetition penalty applied to recent 64-token window (critical for OuteTTS).
        /// Default: 1.1 (recommended by OuteTTS documentation).
        /// </summary>
        public float RepetitionPenalty { get; set; } = 1.1f;

        /// <summary>
        /// Temperature for sampling. Default: 0.4 (recommended by OuteTTS documentation). Higher
        /// values increase expressiveness but may reduce accuracy.
        /// </summary>
        public float Temperature { get; set; } = 0.4f;

        /// <summary>
        /// Top-p (nucleus) sampling parameter. Default: 0.9.
        /// </summary>
        public float TopP { get; set; } = 0.9f;

        /// <summary>
        /// Top-k sampling parameter. Default: 40 (recommended by OuteTTS documentation).
        /// </summary>
        public int TopK { get; set; } = 40;

        /// <summary>
        /// Min-p sampling parameter. Default: 0.05 (recommended by OuteTTS documentation).
        /// </summary>
        public float MinP { get; set; } = 0.05f;

        /// <summary>
        /// Repetition penalty range (critical for OuteTTS). Default: 64 tokens. OuteTTS requires
        /// penalization applied to recent 64-token window, not entire context.
        /// </summary>
        public int RepetitionPenaltyRange { get; set; } = 64;

        /// <summary>
        /// Generation type determining how text is processed.
        /// </summary>
        public GenerationType GenerationType { get; set; } = GenerationType.Regular;

        /// <summary>
        /// Maximum batch size for parallel processing (used in Batch generation type).
        /// Default: 16 (matches Python implementation).
        /// </summary>
        public int MaxBatchSize { get; set; } = 16;

        /// <summary>
        /// DAC decoding chunk size for processing audio in batches.
        /// Default: 2048 (matches Python implementation). Larger values use more memory but may be faster.
        /// </summary>
        public int DacDecodingChunk { get; set; } = 2048;

        /// <summary>
        /// Whether to enable voice cloning mode for custom speakers.
        /// </summary>
        public bool VoiceCloningMode { get; set; } = false;

        /// <summary>
        /// Path to reference audio for voice cloning (minimum 10 seconds recommended).
        /// </summary>
        public string? ReferenceAudioPath { get; set; }

        /// <summary>
        /// Diversity penalty for diverse beam search. Default: 0.0.
        /// </summary>
        public float DiversityPenalty { get; set; } = 0.0f;

        /// <summary>
        /// Whether to use sampling instead of greedy decoding. Default: true.
        /// </summary>
        public bool DoSample { get; set; } = true;

        /// <summary>
        /// Whether to stop generation early when all beams finish. Default: true.
        /// </summary>
        public bool EarlyStopping { get; set; } = true;

        /// <summary>
        /// Length penalty applied to the sequence length. Default: 1.0 (no penalty).
        /// </summary>
        public float LengthPenalty { get; set; } = 1.0f;

        /// <summary>
        /// Minimum number of tokens to generate. Default: 0.
        /// </summary>
        public int MinLength { get; set; } = 0;

        /// <summary>
        /// Number of beams for beam search. Default: 1 (greedy).
        /// </summary>
        public int NumBeams { get; set; } = 1;

        /// <summary>
        /// Number of independent sequence candidates to return. Default: 1.
        /// </summary>
        public int NumReturnSequences { get; set; } = 1;

        /// <summary>
        /// Whether to share buffer between past and present KV cache. Default: true (memory optimization).
        /// </summary>
        // A shared buffer is pre-sized to MaxLength, which makes every decode step far slower.
        public bool PastPresentShareBuffer { get; set; } = false;

        /// <summary>
        /// Optional seed for reproducible sampling. Null uses non-deterministic sampling.
        /// </summary>
        public int? RandomSeed { get; set; }

        /// <summary>
        /// Default options optimized for quality (based on OuteTTS documentation).
        /// </summary>
        public static GenerationOptions Default => new();

        /// <summary>
        /// Options for fast speech generation with slightly lower quality.
        /// </summary>
        public static GenerationOptions Fast => new()
        {
            Temperature = 0.6f,
            RepetitionPenalty = 1.15f,
            MaxLength = 4000
        };

        /// <summary>
        /// Options for high-quality, expressive speech with longer context.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            Temperature = 0.3f,
            RepetitionPenalty = 1.05f,
            TopP = 0.95f,
            MaxLength = 6000
        };

        /// <summary>
        /// Options optimized for voice cloning applications.
        /// </summary>
        public static GenerationOptions VoiceCloning => new()
        {
            Temperature = 0.4f,
            RepetitionPenalty = 1.1f,
            VoiceCloningMode = true,
            MaxLength = 5000
        };
    }
}