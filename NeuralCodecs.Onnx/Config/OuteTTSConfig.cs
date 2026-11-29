using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Models;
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
    /// Not read by the model, which defaults to CUDA. Choose the device with
    /// <see cref="OnnxRuntimeOptions.Device"/>.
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
        /// <summary>English (en).</summary>
        public const string English = "en";

        /// <summary>Arabic (ar).</summary>
        public const string Arabic = "ar";
        /// <summary>Chinese (zh).</summary>
        public const string Chinese = "zh";
        /// <summary>Dutch (nl).</summary>
        public const string Dutch = "nl";
        /// <summary>French (fr).</summary>
        public const string French = "fr";
        /// <summary>German (de).</summary>
        public const string German = "de";
        /// <summary>Italian (it).</summary>
        public const string Italian = "it";
        /// <summary>Japanese (ja).</summary>
        public const string Japanese = "ja";
        /// <summary>Korean (ko).</summary>
        public const string Korean = "ko";
        /// <summary>Lithuanian (lt).</summary>
        public const string Lithuanian = "lt";
        /// <summary>Russian (ru).</summary>
        public const string Russian = "ru";
        /// <summary>Spanish (es).</summary>
        public const string Spanish = "es";

        /// <summary>Portuguese (pt).</summary>
        public const string Portuguese = "pt";

        /// <summary>Belarusian (be).</summary>
        public const string Belarusian = "be";
        /// <summary>Bengali (bn).</summary>
        public const string Bengali = "bn";
        /// <summary>Georgian (ka).</summary>
        public const string Georgian = "ka";
        /// <summary>Hungarian (hu).</summary>
        public const string Hungarian = "hu";
        /// <summary>Latvian (lv).</summary>
        public const string Latvian = "lv";
        /// <summary>Persian (fa).</summary>
        public const string Persian = "fa";
        /// <summary>Polish (pl).</summary>
        public const string Polish = "pl";
        /// <summary>Swahili (sw).</summary>
        public const string Swahili = "sw";
        /// <summary>Tamil (ta).</summary>
        public const string Tamil = "ta";
        /// <summary>Ukrainian (uk).</summary>
        public const string Ukrainian = "uk";

        /// <summary>
        /// Languages with the most training data, which the OuteTTS model card lists as high
        /// quality.
        /// </summary>
        public static IReadOnlyList<string> HighQuality { get; } = Array.AsReadOnly<string>([
            English, Arabic, Chinese, Dutch, French, German, Italian,
            Japanese, Korean, Lithuanian, Russian, Spanish
        ]);

        /// <summary>
        /// Languages with less training data, which the OuteTTS model card lists as moderate
        /// quality.
        /// </summary>
        public static IReadOnlyList<string> Moderate { get; } = Array.AsReadOnly<string>([
            Portuguese, Belarusian, Bengali, Georgian, Hungarian,
            Latvian, Persian, Polish, Swahili, Tamil, Ukrainian
        ]);

        /// <summary>
        /// Every language in <see cref="HighQuality"/> and <see cref="Moderate"/>.
        /// </summary>
        public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>([.. HighQuality, .. Moderate]);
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
        Batch
    }

    /// <summary>
    /// Configuration options for OuteTTS generation. Based on the recommended sampling
    /// configuration from the model documentation.
    /// </summary>
    public class GenerationOptions : SamplingOptions
    {
        /// <summary>
        /// Creates options with the defaults for this model: temperature 0.4, top-k 40, top-p 0.9
        /// and repetition penalty 1.1. The repetition penalty applies to the most recent <see
        /// cref="RepetitionPenaltyRange"/> tokens.
        /// </summary>
        public GenerationOptions() : base(temperature: 0.4f, topK: 40, topP: 0.9f, repetitionPenalty: 1.1f)
        {
        }

        /// <summary>
        /// Language code of the text. It does not change the output: OuteTTS 1.0 prompts have no
        /// language field, and the model takes the language from the text. Default: "en".
        /// </summary>
        public string Language { get; set; } = Languages.English;

        /// <summary>
        /// Speaker profile for voice cloning, used when a generation method gets no speaker
        /// argument. A null or empty profile, such as <see cref="SpeakerProfile.None"/> (the
        /// default), uses the model's own voice.
        /// </summary>
        public SpeakerProfile? Speaker { get; set; } = SpeakerProfile.None;

        /// <summary>
        /// Maximum sequence length in tokens, prompt included (GenAI <c>max_length</c>).
        /// Generation stops when the prompt plus the generated tokens reach it. Must be larger
        /// than the prompt. Default: 7000. OuteTTS was trained with an 8192-token context, and
        /// the model card recommends staying under 7000 tokens.
        /// </summary>
        public int MaxLength { get; set; } = 7000;

        /// <summary>
        /// Min-p sampling: tokens less likely than <c>MinP</c> times the most likely token are
        /// dropped after top-k and top-p. Default: 0.05, as the OuteTTS model card recommends. Zero
        /// turns it off.
        /// </summary>
        /// <remarks>
        /// ONNX Runtime GenAI has no min-p, so a value above zero samples each token in C# ( <see
        /// cref="RepetitionPenaltyRange"/> describes the cost).
        /// </remarks>
        public float MinP { get; set; } = 0.05f;

        /// <summary>
        /// Number of most recent tokens, prompt included, that the repetition penalty applies to.
        /// Default: 64. The OuteTTS model card calls this critical: penalizing the whole context
        /// degrades the audio. Zero or less penalizes the whole sequence.
        /// </summary>
        /// <remarks>
        /// ONNX Runtime GenAI applies its repetition penalty to the whole sequence. When this is
        /// above zero (and <see cref="SamplingOptions.RepetitionPenalty"/> is not 1), or <see
        /// cref="MinP"/> is above zero, OuteTTS samples each token in C# from the model logits
        /// instead of with GenAI's search. That copies the logits to the CPU every step and
        /// supports only <see cref="NumBeams"/> = 1. Set both to zero to use GenAI's search and
        /// beam search.
        /// </remarks>
        public int RepetitionPenaltyRange { get; set; } = 64;

        /// <summary>
        /// Generation type determining how text is processed.
        /// </summary>
        public GenerationType GenerationType { get; set; } = GenerationType.Regular;

        /// <summary>
        /// Number of text chunks that <see cref="GenerationType.Batch"/> generates at the same time.
        /// Default: 4. Each running chunk holds its own KV cache, about 256 MB at a <see
        /// cref="MaxLength"/> of 7000 with the 1B fp16 export. On an RTX 3090, throughput rose from
        /// 190 tokens/s with one chunk to 219 with four, and did not rise further with 8 or 16.
        /// </summary>
        public int MaxBatchSize { get; set; } = 4;

        /// <summary>
        /// Whether to stop generation early when all beams finish. Default: true.
        /// </summary>
        public bool EarlyStopping { get; set; } = true;

        /// <summary>
        /// Length penalty applied to the sequence length. Default: 1.0 (no penalty).
        /// </summary>
        public float LengthPenalty { get; set; } = 1.0f;

        /// <summary>
        /// Minimum sequence length in tokens, prompt included (GenAI <c>min_length</c>). Must be
        /// between 0 and <see cref="MaxLength"/>. Default: 0.
        /// </summary>
        public int MinLength { get; set; } = 0;

        /// <summary>
        /// Number of beams for beam search. Default: 1 (greedy).
        /// </summary>
        public int NumBeams { get; set; } = 1;

        /// <summary>
        /// Number of beam search candidates that <see cref="OuteTTS.GenerateTokenSequences"/>
        /// returns, at most <see cref="NumBeams"/>. Methods that return one result require 1.
        /// Default: 1.
        /// </summary>
        public int NumReturnSequences { get; set; } = 1;

        /// <summary>
        /// Checks the sampling settings, then the length and beam settings. The length settings
        /// are checked against the prompt again when generation starts.
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
        public override void Validate()
        {
            base.Validate();
            OptionChecks.Positive(MaxLength, nameof(MaxLength));
            OptionChecks.InRange(MinLength, 0, MaxLength, nameof(MinLength));
            OptionChecks.Positive(NumBeams, nameof(NumBeams));
            OptionChecks.InRange(NumReturnSequences, 1, NumBeams, nameof(NumReturnSequences));
            OptionChecks.InRange(MinP, 0, 1, nameof(MinP));
            OptionChecks.Positive(MaxBatchSize, nameof(MaxBatchSize));
            if (!Enum.IsDefined(GenerationType))
                throw new ArgumentOutOfRangeException(nameof(GenerationType), GenerationType, "GenerationType is not a defined value.");
        }

        /// <summary>
        /// Whether to share the past and present KV cache buffers. Default: null, which uses the
        /// export's genai_config.json value. The GenAI model builder sets it to true for
        /// GroupQueryAttention exports and false for MultiHeadAttention exports, which fail with
        /// sharing on. On the official fp16 GQA export, sharing measured 229 vs 200 tok/s on an RTX
        /// 3090 at MaxLength 7000.
        /// </summary>
        public bool? PastPresentShareBuffer { get; set; }

        /// <summary>
        /// Creates a shallow copy of these options. The speaker profile is shared, not copied.
        /// </summary>
        public GenerationOptions Clone() => (GenerationOptions)MemberwiseClone();

        /// <summary>
        /// Uses the recommended default sampling and length settings.
        /// </summary>
        public static GenerationOptions Default => new();

        /// <summary>
        /// Uses temperature 0.6 and a 4000-token maximum length.
        /// </summary>
        public static GenerationOptions Fast => new()
        {
            Temperature = 0.6f,
            RepetitionPenalty = 1.15f,
            MaxLength = 4000
        };

        /// <summary>
        /// Uses temperature 0.3, repetition penalty 1.05, top-p 0.95, and a 6000-token maximum length.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            Temperature = 0.3f,
            RepetitionPenalty = 1.05f,
            TopP = 0.95f,
            MaxLength = 6000
        };

        /// <summary>
        /// Options for speaking with a cloned voice. Set <see cref="Speaker"/> to the speaker profile.
        /// </summary>
        public static GenerationOptions VoiceCloning => new()
        {
            Temperature = 0.4f,
            RepetitionPenalty = 1.1f,
            MaxLength = 5000
        };
    }
}