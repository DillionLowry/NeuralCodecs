using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the Supertonic TTS model. Supertonic is a latent diffusion-based
/// text-to-speech model that uses iterative denoising and a vocoder for speech synthesis.
/// </summary>
public class SupertonicConfig : IModelConfig
{
    /// <summary>
    /// Not read by the model, which defaults to CPU. Choose the device with
    /// <see cref="OnnxRuntimeOptions.Device"/>.
    /// </summary>
    [JsonIgnore]
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <summary>
    /// Gets or sets the audio sample rate (loaded from tts.json config).
    /// </summary>
    [JsonIgnore]
    public int SampleRate { get; set; } = 24000;

    /// <summary>
    /// Gets or sets the base chunk size for latent processing.
    /// </summary>
    [JsonIgnore]
    public int BaseChunkSize { get; set; } = 256;

    /// <summary>
    /// Gets or sets the chunk compression factor for latent processing.
    /// </summary>
    [JsonIgnore]
    public int ChunkCompressFactor { get; set; } = 4;

    /// <summary>
    /// Gets or sets the latent dimension.
    /// </summary>
    [JsonIgnore]
    public int LatentDim { get; set; } = 64;

    /// <summary>
    /// Gets or sets the architecture name.
    /// </summary>
    [JsonIgnore]
    public string Architecture { get; set; } = "Supertonic";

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
        { "inference_type", "latent-diffusion" },
        { "framework", "onnx-runtime" }
    };

    /// <summary>
    /// Gets or sets the model path.
    /// </summary>
    [JsonIgnore]
    public string? ModelPath { get; set; } = "Supertone/supertonic";

    /// <summary>
    /// Configuration options for Supertonic TTS generation.
    /// </summary>
    public class GenerationOptions
    {
        /// <summary>
        /// Path to the voice style JSON file. Required for synthesis. Voice styles define the
        /// speaker characteristics (TTL and DP embeddings).
        /// </summary>
        public string? VoiceStylePath { get; set; }

        /// <summary>
        /// A loaded voice style. Takes precedence over <see cref="VoiceStylePath"/> and avoids
        /// reloading the JSON on every call.
        /// </summary>
        public VoiceStyle? VoiceStyle { get; set; }

        /// <summary>
        /// Number of denoising steps. Higher values = better quality but slower.
        /// Default: 5. Recommended range: 3-10.
        /// </summary>
        public int TotalSteps { get; set; } = 5;

        /// <summary>
        /// Speech speed factor. Default: 1.05. Lower values = slower speech, higher values = faster
        /// speech. Recommended range: 0.9-1.5.
        /// </summary>
        public float Speed { get; set; } = 1.05f;

        /// <summary>
        /// Duration of silence between text chunks (in seconds). Default: 0.3. Used when
        /// synthesizing long texts that are automatically chunked.
        /// </summary>
        public float SilenceDuration { get; set; } = 0.3f;

        /// <summary>
        /// Maximum text chunk length in characters. Default: 300. Long texts are automatically
        /// split into smaller chunks.
        /// </summary>
        public int MaxChunkLength { get; set; } = 300;

        /// <summary>
        /// Optional seed for reproducible sampling. Null uses non-deterministic sampling.
        /// </summary>
        public int? Seed { get; set; }

        /// <summary>
        /// Checks the settings: <see cref="TotalSteps"/>, <see cref="Speed"/> and
        /// <see cref="MaxChunkLength"/> must be greater than 0, and <see cref="SilenceDuration"/>
        /// 0 or more. Supertonic calls this before every synthesis.
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
        public void Validate()
        {
            OptionChecks.Positive(TotalSteps, nameof(TotalSteps));
            OptionChecks.Positive(Speed, nameof(Speed));
            OptionChecks.NonNegative(SilenceDuration, nameof(SilenceDuration));
            OptionChecks.Positive(MaxChunkLength, nameof(MaxChunkLength));
        }

        /// <summary>
        /// Uses the default generation settings.
        /// </summary>
        public static GenerationOptions Default => new();

        /// <summary>
        /// Uses 10 denoising steps.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            TotalSteps = 10,
            Speed = 1.0f,
            SilenceDuration = 0.35f
        };

        /// <summary>
        /// Options for fast speech synthesis.
        /// </summary>
        public static GenerationOptions Fast => new()
        {
            TotalSteps = 3,
            Speed = 1.1f,
            SilenceDuration = 0.25f
        };
    }

    /// <summary>
    /// Voice style data containing TTL and DP embeddings for a speaker.
    /// </summary>
    public class VoiceStyle
    {
        /// <summary>
        /// TTL (Text-to-Latent) style embedding data.
        /// </summary>
        public float[] Ttl { get; set; } = [];

        /// <summary>
        /// Shape of the TTL embedding [batch, dim1, dim2].
        /// </summary>
        public long[] TtlShape { get; set; } = [];

        /// <summary>
        /// Duration Predictor style embedding data.
        /// </summary>
        public float[] Dp { get; set; } = [];

        /// <summary>
        /// Shape of the DP embedding [batch, dim1, dim2].
        /// </summary>
        public long[] DpShape { get; set; } = [];

        /// <summary>
        /// Creates a new voice style with the specified embeddings.
        /// </summary>
        public VoiceStyle(float[] ttl, long[] ttlShape, float[] dp, long[] dpShape)
        {
            Ttl = ttl;
            TtlShape = ttlShape;
            Dp = dp;
            DpShape = dpShape;
        }

        /// <summary>
        /// Default constructor for deserialization.
        /// </summary>
        public VoiceStyle()
        { }

        /// <summary>
        /// Checks that both shapes are [batch, dim1, dim2] with positive sizes, that each array
        /// holds exactly that many values, and that both have the same batch size. Supertonic calls
        /// this before every synthesis and also checks dim1 and dim2 against the loaded model.
        /// </summary>
        /// <exception cref="ArgumentException">The style is not usable.</exception>
        public void Validate()
        {
            CheckTensor(Ttl, TtlShape, nameof(Ttl));
            CheckTensor(Dp, DpShape, nameof(Dp));
            if (TtlShape[0] != DpShape[0])
                throw new ArgumentException($"TtlShape has batch size {TtlShape[0]}, but DpShape has {DpShape[0]}.");
        }

        private static void CheckTensor(float[] data, long[] shape, string name)
        {
            if (data is null || shape is null)
                throw new ArgumentException($"{name} and {name}Shape must be set.");
            if (shape.Length != 3 || shape.Any(size => size <= 0 || size > int.MaxValue))
                throw new ArgumentException($"{name}Shape [{string.Join(", ", shape)}] must be [batch, dim1, dim2] with positive sizes.");

            // Divided rather than multiplied, so that large sizes cannot overflow.
            if (data.Length % shape[2] != 0 || data.Length / shape[2] % shape[1] != 0 || data.Length / shape[2] / shape[1] != shape[0])
                throw new ArgumentException($"{name} has {data.Length} values, which does not match {name}Shape [{string.Join(", ", shape)}].");
        }
    }
}