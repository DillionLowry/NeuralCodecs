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
    /// Not read by the model, which defaults to CUDA. Choose the device with
    /// <see cref="OnnxRuntimeOptions.Device"/>.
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
        /// <summary>The "tara" voice.</summary>
        public const string Tara = "tara";
        /// <summary>The "leah" voice.</summary>
        public const string Leah = "leah";
        /// <summary>The "jess" voice.</summary>
        public const string Jess = "jess";
        /// <summary>The "leo" voice.</summary>
        public const string Leo = "leo";
        /// <summary>The "dan" voice.</summary>
        public const string Dan = "dan";
        /// <summary>The "mia" voice.</summary>
        public const string Mia = "mia";
        /// <summary>The "zac" voice.</summary>
        public const string Zac = "zac";
        /// <summary>The "zoe" voice.</summary>
        public const string Zoe = "zoe";

        /// <summary>
        /// Every voice name, in the order of the model card.
        /// </summary>
        public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>([Tara, Leah, Jess, Leo, Dan, Mia, Zac, Zoe]);
    }

    /// <summary>
    /// Emotive tags that can be inserted into text for expressive speech.
    /// </summary>
    public static class EmotiveTags
    {
        /// <summary>The &lt;laugh&gt; tag.</summary>
        public const string Laugh = "<laugh>";
        /// <summary>The &lt;chuckle&gt; tag.</summary>
        public const string Chuckle = "<chuckle>";
        /// <summary>The &lt;sigh&gt; tag.</summary>
        public const string Sigh = "<sigh>";
        /// <summary>The &lt;cough&gt; tag.</summary>
        public const string Cough = "<cough>";
        /// <summary>The &lt;sniffle&gt; tag.</summary>
        public const string Sniffle = "<sniffle>";
        /// <summary>The &lt;groan&gt; tag.</summary>
        public const string Groan = "<groan>";
        /// <summary>The &lt;yawn&gt; tag.</summary>
        public const string Yawn = "<yawn>";
        /// <summary>The &lt;gasp&gt; tag.</summary>
        public const string Gasp = "<gasp>";

        /// <summary>
        /// Every emotive tag.
        /// </summary>
        public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>([Laugh, Chuckle, Sigh, Cough, Sniffle, Groan, Yawn, Gasp]);
    }

    /// <summary>
    /// Configuration options for Orpheus TTS generation.
    /// </summary>
    public class GenerationOptions : SamplingOptions
    {
        /// <summary>
        /// Creates options with the defaults for this model: temperature 0.6, top-k 50, top-p 0.9
        /// and repetition penalty 1.15. Use a repetition penalty of 1.1 or higher.
        /// </summary>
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

        /// <summary>
        /// Whether beam search stops when every beam has finished. Default: true.
        /// </summary>
        public bool EarlyStopping { get; set; } = true;
        /// <summary>
        /// Length penalty for beam search. Default: 1.0 (no penalty).
        /// </summary>
        public float LengthPenalty { get; set; } = 1.0f;
        /// <summary>
        /// Minimum sequence length in tokens, prompt included (GenAI <c>min_length</c>). Must be
        /// between 0 and <see cref="MaxLength"/>. Default: 0.
        /// </summary>
        public int MinLength { get; set; } = 0;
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
            if (Voice is null || !Voices.All.Contains(Voice.ToLowerInvariant()))
                throw new ArgumentOutOfRangeException(nameof(Voice), Voice, $"Voice must be one of: {string.Join(", ", Voices.All)}.");
        }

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