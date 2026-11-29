using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the Maya1 TTS model. Maya1 is a text-to-speech model that uses SNAC for
/// audio decoding.
/// </summary>
public class Maya1Config : IModelConfig
{
    /// <summary>
    /// Not read by the model, which defaults to CUDA. Choose the device with
    /// <see cref="OnnxRuntimeOptions.Device"/>.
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
    public class GenerationOptions : SamplingOptions
    {
        /// <summary>
        /// Creates options with the defaults for this model: temperature 0.4, top-k 50, top-p 0.9
        /// and repetition penalty 1.1.
        /// </summary>
        public GenerationOptions() : base(temperature: 0.4f, topK: 50, topP: 0.9f, repetitionPenalty: 1.1f)
        {
        }

        /// <summary>
        /// Voice description to guide synthesis. Default: "Young female voice with friendly tone". Examples:
        /// - "Young female voice with friendly tone"
        /// - "Deep male voice with British accent"
        /// - "Calm female voice with neutral tone"
        /// - "Energetic male voice with American accent"
        /// </summary>
        public string Description { get; set; } = "Young female voice with friendly tone";

        /// <summary>
        /// Maximum sequence length in tokens, prompt included (GenAI <c>max_length</c>).
        /// Generation stops when the prompt plus the generated tokens reach it. Must be larger
        /// than the prompt. Default: 1000. A short prompt uses 20 to 40 tokens, which leaves about
        /// 11 seconds of audio (7 tokens per 2048-sample SNAC frame at 24 kHz).
        /// </summary>
        public int MaxLength { get; set; } = 1000;

        /// <summary>
        /// Minimum sequence length in tokens, prompt included (GenAI <c>min_length</c>). Must be
        /// between 0 and <see cref="MaxLength"/>. Default: 0.
        /// </summary>
        public int MinLength { get; set; } = 0;

        /// <summary>
        /// Whether to use early stopping. Default: false.
        /// </summary>
        public bool EarlyStopping { get; set; } = false;

        /// <summary>
        /// Length penalty for beam search. Default: 1.0.
        /// </summary>
        public float LengthPenalty { get; set; } = 1.0f;

        /// <summary>
        /// Number of beams. Above 1 uses beam search, which does not sample, so
        /// <see cref="SamplingOptions.DoSample"/> must be false. Streaming methods then return
        /// output only after the search finishes. Default: 1.
        /// </summary>
        public int NumBeams { get; set; } = 1;

        /// <summary>
        /// Number of sequences <c>GenerateTokenSequences</c> returns, at most
        /// <see cref="NumBeams"/>. Methods that return one result require 1. Default: 1.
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
            if (NumBeams > 1 && DoSample && TopK != 1)
                throw new ArgumentOutOfRangeException(nameof(NumBeams), NumBeams,
                    "Beam search does not sample. Set DoSample to false to use more than one beam.");
        }

        /// <summary>
        /// Whether to share the past and present KV cache buffers. Default: null, which uses the
        /// export's genai_config.json value.
        /// </summary>
        public bool? PastPresentShareBuffer { get; set; }

        /// <summary>
        /// Whether to enable repetition loop detection. Default: false. Stops generation when the
        /// same 7 tokens (one SNAC frame) appear twice in a row and drops the repeat. Any repeat
        /// ends generation, including one the speech needed.
        /// </summary>
        public bool DetectRepetitionLoops { get; set; } = false;

        /// <summary>
        /// Uses the default sampling and length settings.
        /// </summary>
        public static GenerationOptions Default => new();

        /// <summary>
        /// Uses lower temperature and a longer maximum length.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            Temperature = 0.3f,
            TopP = 0.95f,
            RepetitionPenalty = 1.15f,
            MaxLength = 2000
        };

        /// <summary>
        /// Uses a shorter maximum length and faster sampling settings.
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
        /// <summary>"Young female voice with friendly tone".</summary>
        public const string FriendlyFemale = "Young female voice with friendly tone";
        /// <summary>"Deep male voice with British accent".</summary>
        public const string BritishMale = "Deep male voice with British accent";
        /// <summary>"Calm female voice with neutral tone".</summary>
        public const string NeutralFemale = "Calm female voice with neutral tone";
        /// <summary>"Energetic male voice with American accent".</summary>
        public const string EnergeticMale = "Energetic male voice with American accent";
        /// <summary>"Soft female voice with warm timbre".</summary>
        public const string WarmFemale = "Soft female voice with warm timbre";
        /// <summary>"Professional male voice with clear pronunciation".</summary>
        public const string ProfessionalMale = "Professional male voice with clear pronunciation";

        /// <summary>
        /// Every example description.
        /// </summary>
        public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>(
        [
            FriendlyFemale,
            BritishMale,
            NeutralFemale,
            EnergeticMale,
            WarmFemale,
            ProfessionalMale
        ]);
    }
}