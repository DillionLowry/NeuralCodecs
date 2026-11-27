using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the Chatterbox TTS model. Supports both Standard (Llama-based) and Turbo
/// (GPT2-based) versions. Based on the onnx-community/chatterbox-onnx implementation.
/// </summary>
public class ChatterboxConfig : IModelConfig
{
    #region Static Model Configurations

    /// <summary>
    /// Standard Chatterbox configuration (Llama-based, 30 layers).
    /// </summary>
    public static ChatterboxConfig Standard => new()
    {
        MVersion = ModelVersion.Standard,
        ModelPath = "onnx-community/chatterbox-ONNX",
        Architecture = "Chatterbox",

        TextModelType = "llama",
        VocabSize = 8194,
        NumHiddenLayers = 30,
        NumAttentionHeads = 16,
        NumKeyValueHeads = 16,
        HeadDim = 64,
        HiddenSize = 1024,
        IntermediateSize = 4096,
        MaxPositionEmbeddings = 131072,
        TextPositionEmbeddings = 2050,
        SpeechPositionEmbeddings = 4100,
        HiddenAct = "silu",
        RmsNormEps = 1e-05f,
        RopeTheta = 500000.0f,
        AttentionBias = false,
        AttentionDropout = 0.0f,
        MlpBias = false,

        BosTokenId = 1,
        EosTokenId = 2,
        StartSpeechToken = 6561,
        StopSpeechToken = 6562,
        SilenceToken = 4299,

        RopeScalingFactor = 8.0f,
        RopeHighFreqFactor = 4.0f,
        RopeLowFreqFactor = 1.0f,
        RopeOriginalMaxPositionEmbeddings = 8192,
        RopeType = "llama3",

        UseMeanflow = false,
        TieWordEmbeddings = false,
        UseCache = true,
        InitializerRange = 0.02f,
        PretrainingTp = 1
    };

    /// <summary>
    /// Turbo Chatterbox configuration (GPT2-based, 24 layers, meanflow mode). Uses single-step
    /// inference with distilled model.
    /// </summary>
    public static ChatterboxConfig Turbo => new()
    {
        MVersion = ModelVersion.Turbo,
        ModelPath = "onnx-community/chatterbox-turbo-ONNX",
        Architecture = "Chatterbox-Turbo",

        TextModelType = "gpt2",
        VocabSize = 6563,
        NumHiddenLayers = 24,
        NumAttentionHeads = 16,
        NumKeyValueHeads = 16,
        HeadDim = 64,
        HiddenSize = 1024,      // n_embd
        IntermediateSize = 4096, // n_inner (null in config, defaults to 4*n_embd)
        MaxPositionEmbeddings = 8196, // n_positions
        HiddenAct = "gelu_new",
        LayerNormEps = 1e-05f,
        AttentionDropout = 0.1f, // attn_pdrop
        EmbeddingDropout = 0.1f, // embd_pdrop
        ResidualDropout = 0.1f,  // resid_pdrop

        BosTokenId = 50256,
        EosTokenId = 50256,
        StartSpeechToken = 6561,
        StopSpeechToken = 6562,
        SilenceToken = 4299,

        UseMeanflow = true,
        ScaleAttnWeights = true,
        ScaleAttnByInverseLayerIdx = false,
        ReorderAndUpcastAttn = false,
        UseCache = true,
        InitializerRange = 0.02f
    };

    #endregion Static Model Configurations

    #region Core Properties

    /// <inheritdoc/>
    public DeviceConfiguration Device { get; set; } = new DeviceConfiguration();
    /// <inheritdoc/>
    public int SampleRate { get; set; } = 24000; // S3GEN_SR
    /// <inheritdoc/>
    public string Architecture { get; set; } = "Chatterbox";
    /// <inheritdoc/>
    public string Version { get; set; } = "1.0";
    /// <inheritdoc/>
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>();
    /// <inheritdoc/>
    public string? ModelPath { get; set; } = "onnx-community/chatterbox-ONNX";
    /// <summary>
    /// Model variant these settings describe.
    /// </summary>
    public ModelVersion MVersion { get; set; } = ModelVersion.Standard;

    #endregion Core Properties

    #region Model Architecture Properties

    /// <summary>
    /// Text model type: "llama" for Standard, "gpt2" for Turbo.
    /// </summary>
    public string TextModelType { get; set; } = "llama";

    /// <summary>
    /// Vocabulary size. Standard: 8194, Turbo: 6563.
    /// </summary>
    public int VocabSize { get; set; } = 8194;

    /// <summary>
    /// Number of transformer layers. Standard: 30, Turbo: 24.
    /// </summary>
    public int NumHiddenLayers { get; set; } = 30;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    public int NumAttentionHeads { get; set; } = 16;

    /// <summary>
    /// Number of key-value heads (for grouped-query attention).
    /// </summary>
    public int NumKeyValueHeads { get; set; } = 16;

    /// <summary>
    /// Dimension of each attention head.
    /// </summary>
    public int HeadDim { get; set; } = 64;

    /// <summary>
    /// Hidden size of the model.
    /// </summary>
    public int HiddenSize { get; set; } = 1024;

    /// <summary>
    /// Intermediate size for feed-forward layers.
    /// </summary>
    public int IntermediateSize { get; set; } = 4096;

    /// <summary>
    /// Maximum sequence length of the language model, voice conditioning and prompt included.
    /// </summary>
    public int MaxPositionEmbeddings { get; set; } = 131072;

    /// <summary>
    /// Rows of the learned text position table in Standard's embed_tokens export (2050, upstream
    /// max_text_tokens + 2). The prompt's text positions must stay below it. 0 when the export
    /// has no such table (Turbo).
    /// </summary>
    public int TextPositionEmbeddings { get; set; }

    /// <summary>
    /// Rows of the learned speech position table in Standard's embed_tokens export (4100, upstream
    /// max_speech_tokens + 4). Generated token i is embedded at position i, so
    /// <see cref="GenerationOptions.MaxNewTokens"/> cannot exceed it. 0 when the export has no
    /// such table (Turbo).
    /// </summary>
    public int SpeechPositionEmbeddings { get; set; }

    /// <summary>
    /// Activation function. Standard: "silu", Turbo: "gelu_new".
    /// </summary>
    public string HiddenAct { get; set; } = "silu";

    #endregion Model Architecture Properties

    #region Token IDs

    /// <summary>
    /// Beginning of sequence token ID.
    /// </summary>
    public int BosTokenId { get; set; } = 1;

    /// <summary>
    /// End of sequence token ID.
    /// </summary>
    public int EosTokenId { get; set; } = 2;

    /// <summary>
    /// Token ID that marks the start of speech tokens.
    /// </summary>
    public long StartSpeechToken { get; set; } = 6561;

    /// <summary>
    /// Token ID that marks the end of speech tokens.
    /// </summary>
    public long StopSpeechToken { get; set; } = 6562;

    /// <summary>
    /// Token ID representing silence.
    /// </summary>
    public long SilenceToken { get; set; } = 4299;

    #endregion Token IDs

    #region Normalization and Regularization

    /// <summary>
    /// RMS normalization epsilon (Llama-style).
    /// </summary>
    public float RmsNormEps { get; set; } = 1e-05f;

    /// <summary>
    /// Layer normalization epsilon (GPT2-style).
    /// </summary>
    public float LayerNormEps { get; set; } = 1e-05f;

    /// <summary>
    /// Attention dropout rate.
    /// </summary>
    public float AttentionDropout { get; set; } = 0.0f;

    /// <summary>
    /// Embedding dropout rate (GPT2).
    /// </summary>
    public float EmbeddingDropout { get; set; } = 0.0f;

    /// <summary>
    /// Residual connection dropout rate (GPT2).
    /// </summary>
    public float ResidualDropout { get; set; } = 0.0f;

    /// <summary>
    /// Whether attention uses bias.
    /// </summary>
    public bool AttentionBias { get; set; } = false;

    /// <summary>
    /// Whether MLP uses bias.
    /// </summary>
    public bool MlpBias { get; set; } = false;

    #endregion Normalization and Regularization

    #region RoPE Configuration (Llama)

    /// <summary>
    /// Base theta for rotary position embeddings.
    /// </summary>
    public float RopeTheta { get; set; } = 500000.0f;

    /// <summary>
    /// RoPE scaling factor.
    /// </summary>
    public float RopeScalingFactor { get; set; } = 8.0f;

    /// <summary>
    /// High frequency scaling factor for RoPE.
    /// </summary>
    public float RopeHighFreqFactor { get; set; } = 4.0f;

    /// <summary>
    /// Low frequency scaling factor for RoPE.
    /// </summary>
    public float RopeLowFreqFactor { get; set; } = 1.0f;

    /// <summary>
    /// Original max position embeddings for RoPE scaling.
    /// </summary>
    public int RopeOriginalMaxPositionEmbeddings { get; set; } = 8192;

    /// <summary>
    /// RoPE type identifier.
    /// </summary>
    public string RopeType { get; set; } = "llama3";

    #endregion RoPE Configuration (Llama)

    #region GPT2-Specific Properties

    /// <summary>
    /// Whether to scale attention weights by 1/sqrt(head_dim).
    /// </summary>
    public bool ScaleAttnWeights { get; set; } = true;

    /// <summary>
    /// Whether to scale attention by inverse layer index.
    /// </summary>
    public bool ScaleAttnByInverseLayerIdx { get; set; } = false;

    /// <summary>
    /// Whether to reorder and upcast attention.
    /// </summary>
    public bool ReorderAndUpcastAttn { get; set; } = false;

    #endregion GPT2-Specific Properties

    #region Model Behavior

    /// <summary>
    /// Whether this is a meanflow model (Turbo uses single-step inference).
    /// </summary>
    public bool UseMeanflow { get; set; } = false;

    /// <summary>
    /// Whether to tie word embeddings with output layer.
    /// </summary>
    public bool TieWordEmbeddings { get; set; } = false;

    /// <summary>
    /// Whether to use KV cache during generation.
    /// </summary>
    public bool UseCache { get; set; } = true;

    /// <summary>
    /// Initializer range for weights.
    /// </summary>
    public float InitializerRange { get; set; } = 0.02f;

    /// <summary>
    /// Pretraining tensor parallelism degree.
    /// </summary>
    public int PretrainingTp { get; set; } = 1;

    #endregion Model Behavior

    #region Helper Properties

    /// <summary>
    /// Whether this is the Turbo version of the model.
    /// </summary>
    public bool IsTurbo => MVersion == ModelVersion.Turbo;

    /// <summary>
    /// Whether this is the Standard version of the model.
    /// </summary>
    public bool IsStandard => MVersion == ModelVersion.Standard;

    #endregion Helper Properties

    #region Factory Methods

    /// <summary>
    /// Loads configuration from a model directory, auto-detecting Standard vs Turbo. A directory
    /// without config.json uses the Standard config.
    /// </summary>
    /// <exception cref="ConfigurationException">config.json exists but could not be parsed.</exception>
    public static ChatterboxConfig LoadFromDirectory(string modelDirectory)
    {
        var configPath = Path.Combine(modelDirectory, "config.json");

        if (!File.Exists(configPath))
        {
            return Standard.Clone();
        }

        try
        {
            var json = File.ReadAllText(configPath);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            ChatterboxConfig config;

            if (root.TryGetProperty("text_config", out var textConfig))
            {
                var modelType = textConfig.TryGetProperty("model_type", out var mt)
                    ? mt.GetString()
                    : null;

                var vocabSize = textConfig.TryGetProperty("vocab_size", out var vs)
                    ? vs.GetInt32()
                    : 8194;

                if (modelType == "gpt2" || vocabSize == 6563)
                {
                    config = Turbo.Clone();
                    ApplyGpt2Config(config, textConfig);
                }
                else
                {
                    config = Standard.Clone();
                    ApplyLlamaConfig(config, textConfig);
                }
            }
            else
            {
                config = Standard.Clone();
            }

            return config;
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or FormatException or IOException)
        {
            // Throw instead of substituting settings that would be wrong for the model.
            throw new ConfigurationException($"Could not parse Chatterbox config.json at {configPath}: {ex.Message}", ex);
        }
    }

    private static void ApplyLlamaConfig(ChatterboxConfig config, JsonElement textConfig)
    {
        if (textConfig.TryGetProperty("vocab_size", out var vs))
            config.VocabSize = vs.GetInt32();
        if (textConfig.TryGetProperty("num_hidden_layers", out var nhl))
            config.NumHiddenLayers = nhl.GetInt32();
        if (textConfig.TryGetProperty("num_attention_heads", out var nah))
            config.NumAttentionHeads = nah.GetInt32();
        if (textConfig.TryGetProperty("num_key_value_heads", out var nkvh))
            config.NumKeyValueHeads = nkvh.GetInt32();
        if (textConfig.TryGetProperty("head_dim", out var hd))
            config.HeadDim = hd.GetInt32();
        if (textConfig.TryGetProperty("hidden_size", out var hs))
            config.HiddenSize = hs.GetInt32();
        if (textConfig.TryGetProperty("intermediate_size", out var ints))
            config.IntermediateSize = ints.GetInt32();
        if (textConfig.TryGetProperty("max_position_embeddings", out var mpe))
            config.MaxPositionEmbeddings = mpe.GetInt32();
        if (textConfig.TryGetProperty("hidden_act", out var ha))
            config.HiddenAct = ha.GetString() ?? "silu";
        if (textConfig.TryGetProperty("rms_norm_eps", out var rne))
            config.RmsNormEps = rne.GetSingle();
        if (textConfig.TryGetProperty("rope_theta", out var rt))
            config.RopeTheta = rt.GetSingle();
        if (textConfig.TryGetProperty("bos_token_id", out var bos))
            config.BosTokenId = bos.GetInt32();
        if (textConfig.TryGetProperty("eos_token_id", out var eos))
            config.EosTokenId = eos.GetInt32();

        if (textConfig.TryGetProperty("rope_scaling", out var ropeScaling))
        {
            if (ropeScaling.TryGetProperty("factor", out var f))
                config.RopeScalingFactor = f.GetSingle();
            if (ropeScaling.TryGetProperty("high_freq_factor", out var hff))
                config.RopeHighFreqFactor = hff.GetSingle();
            if (ropeScaling.TryGetProperty("low_freq_factor", out var lff))
                config.RopeLowFreqFactor = lff.GetSingle();
            if (ropeScaling.TryGetProperty("original_max_position_embeddings", out var ompe))
                config.RopeOriginalMaxPositionEmbeddings = ompe.GetInt32();
            if (ropeScaling.TryGetProperty("rope_type", out var rtype))
                config.RopeType = rtype.GetString() ?? "llama3";
        }
    }

    private static void ApplyGpt2Config(ChatterboxConfig config, JsonElement textConfig)
    {
        if (textConfig.TryGetProperty("vocab_size", out var vs))
            config.VocabSize = vs.GetInt32();
        if (textConfig.TryGetProperty("n_layer", out var nl))
            config.NumHiddenLayers = nl.GetInt32();
        if (textConfig.TryGetProperty("n_head", out var nh))
        {
            config.NumAttentionHeads = nh.GetInt32();
            config.NumKeyValueHeads = nh.GetInt32();
        }
        if (textConfig.TryGetProperty("n_embd", out var ne))
            config.HiddenSize = ne.GetInt32();
        if (textConfig.TryGetProperty("n_positions", out var np))
            config.MaxPositionEmbeddings = np.GetInt32();
        if (textConfig.TryGetProperty("activation_function", out var af))
            config.HiddenAct = af.GetString() ?? "gelu_new";
        if (textConfig.TryGetProperty("layer_norm_epsilon", out var lne))
            config.LayerNormEps = lne.GetSingle();
        if (textConfig.TryGetProperty("attn_pdrop", out var ap))
            config.AttentionDropout = ap.GetSingle();
        if (textConfig.TryGetProperty("embd_pdrop", out var ep))
            config.EmbeddingDropout = ep.GetSingle();
        if (textConfig.TryGetProperty("resid_pdrop", out var rp))
            config.ResidualDropout = rp.GetSingle();
        if (textConfig.TryGetProperty("bos_token_id", out var bos))
            config.BosTokenId = bos.GetInt32();
        if (textConfig.TryGetProperty("eos_token_id", out var eos))
            config.EosTokenId = eos.GetInt32();
        if (textConfig.TryGetProperty("scale_attn_weights", out var saw))
            config.ScaleAttnWeights = saw.GetBoolean();
        if (textConfig.TryGetProperty("scale_attn_by_inverse_layer_idx", out var sabil))
            config.ScaleAttnByInverseLayerIdx = sabil.GetBoolean();
        if (textConfig.TryGetProperty("reorder_and_upcast_attn", out var raua))
            config.ReorderAndUpcastAttn = raua.GetBoolean();

        if (config.NumAttentionHeads > 0)
            config.HeadDim = config.HiddenSize / config.NumAttentionHeads;

        if (textConfig.TryGetProperty("n_inner", out var ni) && ni.ValueKind != JsonValueKind.Null)
            config.IntermediateSize = ni.GetInt32();
        else
            config.IntermediateSize = config.HiddenSize * 4;
    }

    /// <summary>
    /// Creates a deep copy of this configuration. <see cref="Device"/> is an immutable record, so
    /// the copy shares it.
    /// </summary>
    public ChatterboxConfig Clone()
    {
        return new ChatterboxConfig
        {
            Device = Device,
            SampleRate = SampleRate,
            Architecture = Architecture,
            Version = Version,
            Metadata = new Dictionary<string, string>(Metadata),
            ModelPath = ModelPath,
            MVersion = MVersion,

            TextModelType = TextModelType,
            VocabSize = VocabSize,
            NumHiddenLayers = NumHiddenLayers,
            NumAttentionHeads = NumAttentionHeads,
            NumKeyValueHeads = NumKeyValueHeads,
            HeadDim = HeadDim,
            HiddenSize = HiddenSize,
            IntermediateSize = IntermediateSize,
            MaxPositionEmbeddings = MaxPositionEmbeddings,
            TextPositionEmbeddings = TextPositionEmbeddings,
            SpeechPositionEmbeddings = SpeechPositionEmbeddings,
            HiddenAct = HiddenAct,

            BosTokenId = BosTokenId,
            EosTokenId = EosTokenId,
            StartSpeechToken = StartSpeechToken,
            StopSpeechToken = StopSpeechToken,
            SilenceToken = SilenceToken,

            RmsNormEps = RmsNormEps,
            LayerNormEps = LayerNormEps,
            AttentionDropout = AttentionDropout,
            EmbeddingDropout = EmbeddingDropout,
            ResidualDropout = ResidualDropout,
            AttentionBias = AttentionBias,
            MlpBias = MlpBias,

            RopeTheta = RopeTheta,
            RopeScalingFactor = RopeScalingFactor,
            RopeHighFreqFactor = RopeHighFreqFactor,
            RopeLowFreqFactor = RopeLowFreqFactor,
            RopeOriginalMaxPositionEmbeddings = RopeOriginalMaxPositionEmbeddings,
            RopeType = RopeType,

            ScaleAttnWeights = ScaleAttnWeights,
            ScaleAttnByInverseLayerIdx = ScaleAttnByInverseLayerIdx,
            ReorderAndUpcastAttn = ReorderAndUpcastAttn,

            UseMeanflow = UseMeanflow,
            TieWordEmbeddings = TieWordEmbeddings,
            UseCache = UseCache,
            InitializerRange = InitializerRange,
            PretrainingTp = PretrainingTp
        };
    }

    #endregion Factory Methods

    #region Nested Types

    /// <summary>
    /// Chatterbox model variant.
    /// </summary>
    public enum ModelVersion
    {
        /// <summary>The original Chatterbox model.</summary>
        Standard,
        /// <summary>Chatterbox Turbo, which uses a GPT-2 tokenizer.</summary>
        Turbo
    }

    /// <summary>
    /// Configuration options for Chatterbox TTS generation.
    /// </summary>
    public class GenerationOptions : SamplingOptions
    {
        /// <summary>
        /// Creates options with the defaults for this model: temperature 0.8, top-k 50, top-p 0.9
        /// and repetition penalty 1.2.
        /// </summary>
        public GenerationOptions() : base(temperature: 0.8f, topK: 50, topP: 0.9f, repetitionPenalty: 1.2f)
        {
        }

        /// <summary>
        /// Maximum number of new tokens to generate. Default: 2048. Standard allows at most 4100
        /// (its speech position table). In both models the voice conditioning, the prompt and
        /// MaxNewTokens must fit the language model's positions, or generation is rejected with
        /// <see cref="ArgumentException"/> before it starts.
        /// </summary>
        public int MaxNewTokens { get; set; } = 2048;

        /// <summary>
        /// Emotion exaggeration for the cloned voice, 0 or more. Default: 0.5 (neutral). Higher
        /// values make the voice more expressive but less stable. Used by Standard only.
        /// </summary>
        public float Exaggeration { get; set; } = 0.5f;

        /// <summary>
        /// Minimum number of speech tokens to generate: the stop token is suppressed until this
        /// many tokens exist. Default: 0.
        /// </summary>
        public int MinLength { get; set; } = 0;

        /// <summary>
        /// Min-p sampling: tokens less likely than <c>MinP</c> times the most likely token are
        /// dropped after temperature, top-k and top-p. Applies when <see cref="SamplingOptions.DoSample"/>
        /// is true. Zero turns it off. Default: 0.0.
        /// </summary>
        public float MinP { get; set; } = 0.0f;

        /// <summary>
        /// Whether to scale the reference voice to <see cref="TargetLoudnessLufs"/> before encoding
        /// it, as the Python Chatterbox Turbo pipeline does with pyloudnorm. Default: false, which
        /// feeds the reference audio unchanged.
        /// </summary>
        public bool NormalizeLoudness { get; set; } = false;

        /// <summary>
        /// Integrated loudness, in LUFS, that <see cref="NormalizeLoudness"/> scales the reference
        /// voice to.
        /// Default: -27, the Python Chatterbox Turbo target.
        /// </summary>
        public double TargetLoudnessLufs { get; set; } = -27.0;

        /// <summary>
        /// Number of CFM timesteps. Standard: 10, Turbo: 2.
        /// </summary>
        public int NumCfmTimesteps { get; set; } = 10;

        /// <summary>
        /// Path to target voice file for voice cloning. If null, uses default voice.
        /// </summary>
        public string? TargetVoicePath { get; set; }

        /// <summary>
        /// Validates the generation options without a model's limits.
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
        public override void Validate() => Validate(null);

        /// <summary>
        /// Validates the generation options against model constraints. Chatterbox calls this
        /// before every generation.
        /// </summary>
        /// <param name="config">
        /// The model's configuration. Its <see cref="SpeechPositionEmbeddings"/>, or
        /// <see cref="MaxPositionEmbeddings"/> when that is 0, limits <see cref="MaxNewTokens"/>.
        /// Null uses 131072.
        /// </param>
        /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
        public void Validate(ChatterboxConfig? config)
        {
            base.Validate();

            var maxPositions = config is null ? 131072
                : config.SpeechPositionEmbeddings > 0 ? Math.Min(config.SpeechPositionEmbeddings, config.MaxPositionEmbeddings)
                : config.MaxPositionEmbeddings;
            OptionChecks.Positive(MaxNewTokens, nameof(MaxNewTokens));
            if (MaxNewTokens > maxPositions)
                throw new ArgumentOutOfRangeException(nameof(MaxNewTokens), MaxNewTokens, $"MaxNewTokens ({MaxNewTokens}) exceeds the model limit ({maxPositions}).");

            OptionChecks.NonNegative(Exaggeration, nameof(Exaggeration));
            OptionChecks.InRange(MinP, 0, 1, nameof(MinP));
            if (MinLength < 0 || MinLength > MaxNewTokens)
                throw new ArgumentOutOfRangeException(nameof(MinLength), MinLength, $"MinLength must be between 0 and MaxNewTokens ({MaxNewTokens}).");
            OptionChecks.Positive(NumCfmTimesteps, nameof(NumCfmTimesteps));
            OptionChecks.Finite(TargetLoudnessLufs, nameof(TargetLoudnessLufs));
        }

        /// <summary>
        /// Default settings for Standard: greedy decoding, as in the reference ONNX script, with
        /// the constructor's other defaults. Standard uses it when no options are given.
        /// </summary>
        public static GenerationOptions Default => new() { DoSample = false };

        /// <summary>
        /// Options for fast speech generation.
        /// </summary>
        public static GenerationOptions Fast => new()
        {
            Temperature = 1.0f,
            Exaggeration = 0.3f
        };

        /// <summary>
        /// Uses lower temperature, higher top-p, and greater exaggeration.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            Temperature = 0.6f,
            Exaggeration = 0.7f,
            TopP = 0.95f
        };

        /// <summary>
        /// Options for conservative voice cloning (less exaggeration, more stable).
        /// </summary>
        public static GenerationOptions Conservative => new()
        {
            Temperature = 0.7f,
            Exaggeration = 0.2f,
            RepetitionPenalty = 1.1f
        };

        /// <summary>
        /// Options optimized for Turbo model (fewer CFM timesteps).
        /// </summary>
        public static GenerationOptions TurboDefault => new()
        {
            NumCfmTimesteps = 2,
            Temperature = 0.8f,
            TopP = 0.95f,
            TopK = 1000,
            RepetitionPenalty = 1.2f
        };
    }

    #endregion Nested Types
}