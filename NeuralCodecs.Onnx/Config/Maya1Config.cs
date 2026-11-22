using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the Maya1 TTS model.
/// Maya1 is a text-to-speech model that uses SNAC for audio decoding.
/// </summary>
public class Maya1Config : IModelConfig
{
    /// <summary>
    /// Gets or sets the device configuration for model execution.
    /// </summary>
    [JsonIgnore]
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <summary>
    /// Gets or sets the audio sample rate. Maya1 outputs at 24kHz (SNAC).
    /// </summary>
    [JsonIgnore]
    public int SampleRate { get; set; } = 24000;

    /// <summary>
    /// Gets or sets the architecture name.
    /// </summary>
    [JsonIgnore]
    public string Architecture { get; set; } = "Maya1";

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
    /// Maya1 special token IDs.
    /// </summary>
    public static class SpecialTokens
    {
        /// <summary>
        /// Beginning of sequence token.
        /// </summary>
        public const int BOS = 128000;

        /// <summary>
        /// Start of header token.
        /// </summary>
        public const int SOH = 128259;

        /// <summary>
        /// End of header token.
        /// </summary>
        public const int EOH = 128260;

        /// <summary>
        /// Start of audio token.
        /// </summary>
        public const int SOA = 128261;

        /// <summary>
        /// Start of SNAC sequence token.
        /// </summary>
        public const int CodeStart = 128257;

        /// <summary>
        /// End of SNAC sequence token.
        /// </summary>
        public const int CodeEnd = 128258;

        /// <summary>
        /// End of text token.
        /// </summary>
        public const int TextEOT = 128009;
    }

    /// <summary>
    /// Configuration options for Maya1 TTS generation.
    /// </summary>
    public class GenerationOptions
    {
        /// <summary>
        /// Voice description to guide synthesis. Default: "Young female voice with friendly tone".
        /// Examples:
        /// - "Young female voice with friendly tone"
        /// - "Deep male voice with British accent"
        /// - "Calm female voice with neutral tone"
        /// - "Energetic male voice with American accent"
        /// </summary>
        public string Description { get; set; } = "Young female voice with friendly tone";

        /// <summary>
        /// Maximum number of tokens to generate. Default: 1000 (~40 seconds of audio).
        /// </summary>
        public int MaxLength { get; set; } = 1000;

        /// <summary>
        /// Temperature for sampling (higher = more random). Default: 0.4.
        /// Lower values make generation more deterministic and stable.
        /// </summary>
        public float Temperature { get; set; } = 0.4f;

        /// <summary>
        /// Top-p (nucleus) sampling parameter. Default: 0.9.
        /// </summary>
        public float TopP { get; set; } = 0.9f;

        /// <summary>
        /// Top-k sampling parameter. Default: 50.
        /// </summary>
        public int TopK { get; set; } = 50;

        /// <summary>
        /// Repetition penalty to prevent repetitive output. Default: 1.1.
        /// </summary>
        public float RepetitionPenalty { get; set; } = 1.1f;

        /// <summary>
        /// Minimum number of tokens to generate. Default: 0.
        /// </summary>
        public int MinLength { get; set; } = 0;

        /// <summary>
        /// Whether to use sampling. Default: true.
        /// </summary>
        public bool DoSample { get; set; } = true;

        /// <summary>
        /// Whether to use early stopping. Default: false.
        /// </summary>
        public bool EarlyStopping { get; set; } = false;

        /// <summary>
        /// Length penalty for beam search. Default: 1.0.
        /// </summary>
        public float LengthPenalty { get; set; } = 1.0f;

        /// <summary>
        /// Number of beams for beam search. Default: 1 (greedy).
        /// </summary>
        public int NumBeams { get; set; } = 1;

        /// <summary>
        /// Number of sequences to return. Default: 1.
        /// </summary>
        public int NumReturnSequences { get; set; } = 1;

        /// <summary>
        /// Whether to enable past/present KV cache buffer sharing. Default: true.
        /// </summary>
        public bool PastPresentShareBuffer { get; set; } = true;

        /// <summary>
        /// Optional seed for reproducible sampling. Null uses non-deterministic sampling.
        /// </summary>
        public int? RandomSeed { get; set; }

        /// <summary>
        /// Whether to enable repetition loop detection. Default: true.
        /// Stops generation if the same 7-token frame repeats.
        /// </summary>
        public bool DetectRepetitionLoops { get; set; } = false;

        /// <summary>
        /// Whether to output verbose logging during generation. Default: false.
        /// </summary>
        public bool Verbose { get; set; } = false;

        /// <summary>
        /// Default options optimized for balanced quality and speed.
        /// </summary>
        public static GenerationOptions Default => new();

        /// <summary>
        /// Options for high-quality, deterministic speech.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            Temperature = 0.3f,
            TopP = 0.95f,
            RepetitionPenalty = 1.15f,
            MaxLength = 2000
        };

        /// <summary>
        /// Options for fast, expressive speech.
        /// </summary>
        public static GenerationOptions Fast => new()
        {
            Temperature = 0.5f,
            TopP = 0.85f,
            RepetitionPenalty = 1.1f,
            MaxLength = 800
        };
    }

    /// <summary>
    /// Common voice description examples for Maya1.
    /// </summary>
    public static class VoiceDescriptions
    {
        public const string FriendlyFemale = "Young female voice with friendly tone";
        public const string BritishMale = "Deep male voice with British accent";
        public const string NeutralFemale = "Calm female voice with neutral tone";
        public const string EnergeticMale = "Energetic male voice with American accent";
        public const string WarmFemale = "Soft female voice with warm timbre";
        public const string ProfessionalMale = "Professional male voice with clear pronunciation";

        public static readonly string[] All = 
        {
            FriendlyFemale,
            BritishMale,
            NeutralFemale,
            EnergeticMale,
            WarmFemale,
            ProfessionalMale
        };
    }
}
