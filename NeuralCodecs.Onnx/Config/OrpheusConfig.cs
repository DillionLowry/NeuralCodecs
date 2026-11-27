using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the Orpheus TTS model. Orpheus is a text-to-speech model that uses SNAC
/// for audio decoding.
/// </summary>
public class OrpheusConfig : IModelConfig
{
    /// <summary>
    /// Gets or sets the device configuration for model execution.
    /// </summary>
    [JsonIgnore]
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <summary>
    /// Gets or sets the audio sample rate. Orpheus outputs at 24kHz (SNAC).
    /// </summary>
    [JsonIgnore]
    public int SampleRate { get; set; } = 24000;

    /// <summary>
    /// Gets or sets the architecture name.
    /// </summary>
    [JsonIgnore]
    public string Architecture { get; set; } = "Orpheus";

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
        { "codec", "snac" },
        { "framework", "onnx-genai" }
    };

    /// <summary>
    /// Gets or sets the model path.
    /// </summary>
    [JsonIgnore]
    public string? ModelPath { get; set; }

    /// <summary>
    /// Available voice options for Orpheus TTS.
    /// </summary>
    public static class Voices
    {
        public const string Tara = "tara";
        public const string Leah = "leah";
        public const string Jess = "jess";
        public const string Leo = "leo";
        public const string Dan = "dan";
        public const string Mia = "mia";
        public const string Zac = "zac";
        public const string Zoe = "zoe";

        public static readonly string[] All = [Tara, Leah, Jess, Leo, Dan, Mia, Zac, Zoe];
    }

    /// <summary>
    /// Emotive tags that can be inserted into text for expressive speech.
    /// </summary>
    public static class EmotiveTags
    {
        public const string Laugh = "<laugh>";
        public const string Chuckle = "<chuckle>";
        public const string Sigh = "<sigh>";
        public const string Cough = "<cough>";
        public const string Sniffle = "<sniffle>";
        public const string Groan = "<groan>";
        public const string Yawn = "<yawn>";
        public const string Gasp = "<gasp>";

        public static readonly string[] All = [Laugh, Chuckle, Sigh, Cough, Sniffle, Groan, Yawn, Gasp];
    }

    /// <summary>
    /// Configuration options for Orpheus TTS generation.
    /// </summary>
    public class GenerationOptions : SamplingOptions
    {
        // Use a repetition penalty of 1.1 or higher.
        public GenerationOptions() : base(temperature: 0.6f, topK: 50, topP: 0.9f, repetitionPenalty: 1.15f)
        {
        }

        /// <summary>
        /// Voice to use for speech synthesis. Default: "tara".
        /// </summary>
        public string Voice { get; set; } = Voices.Tara;

        /// <summary>
        /// Maximum sequence length in tokens, prompt included (GenAI <c>max_length</c>).
        /// Generation stops when the prompt plus the generated tokens reach it. Must be larger
        /// than the prompt and no larger than the export's context length. Default: 2048.
        /// </summary>
        public int MaxLength { get; set; } = 2048;

        /// <summary>
        /// Stop token ID to end generation. Default: 128258 (Orpheus standard). Set to null to
        /// disable stop tokens.
        /// </summary>
        public int? StopTokenId { get; set; } = 128258;

        /// <summary>
        /// Whether to wrap the prompt in the Orpheus start and end-of-human special tokens. The
        /// fine-tuned checkpoints expect them. Default: true.
        /// </summary>
        public bool UseSpecialTokens { get; set; } = true;

        public bool EarlyStopping { get; set; } = true;
        public float LengthPenalty { get; set; } = 1.0f;
        /// <summary>
        /// Minimum sequence length in tokens, prompt included (GenAI <c>min_length</c>). Must be
        /// between 0 and <see cref="MaxLength"/>. Default: 0.
        /// </summary>
        public int MinLength { get; set; } = 0;
        public int NumBeams { get; set; } = 1;
        public int NumReturnSequences { get; set; } = 1;

        /// <summary>
        /// Whether to share the past and present KV cache buffers. Default: null, which uses the
        /// export's genai_config.json value (true for GroupQueryAttention exports). On an RTX 3090,
        /// sharing measured 97 vs 91 tok/s on the fp16 exports, and 181 vs 38 tok/s on the
        /// onnx-community q4f16 export.
        /// </summary>
        public bool? PastPresentShareBuffer { get; set; }

        /// <summary>
        /// Uses the default sampling and length settings.
        /// </summary>
        public static GenerationOptions Default => new();

        /// <summary>
        /// Options for fast speech generation.
        /// </summary>
        public static GenerationOptions Fast => new()
        {
            RepetitionPenalty = 1.2f,
            Temperature = 1.0f,
            MaxLength = 1024
        };

        /// <summary>
        /// Uses a 4096-token maximum length and repetition penalty 1.1.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            RepetitionPenalty = 1.1f,
            Temperature = 0.7f,
            TopP = 0.95f,
            MaxLength = 4096
        };
    }
}