using NeuralCodecs.Core.Configuration;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the Chatterbox TTS model.
/// Supports both Standard (Llama-based) and Turbo (GPT2-based) versions.
/// Based on the onnx-community/chatterbox-onnx implementation.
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
        
        // Text model config (Llama)
        TextModelType = "llama",
        VocabSize = 8194,
        NumHiddenLayers = 30,
        NumAttentionHeads = 16,
        NumKeyValueHeads = 16,
        HeadDim = 64,
        HiddenSize = 1024,
        IntermediateSize = 4096,
        MaxPositionEmbeddings = 131072,
        HiddenAct = "silu",
        RmsNormEps = 1e-05f,
        RopeTheta = 500000.0f,
        AttentionBias = false,
        AttentionDropout = 0.0f,
        MlpBias = false,
        
        // Token IDs
        BosTokenId = 1,
        EosTokenId = 2,
        StartSpeechToken = 6561,
        StopSpeechToken = 6562,
        SilenceToken = 4299,
        
        // RoPE scaling
        RopeScalingFactor = 8.0f,
        RopeHighFreqFactor = 4.0f,
        RopeLowFreqFactor = 1.0f,
        RopeOriginalMaxPositionEmbeddings = 8192,
        RopeType = "llama3",
        
        // Model behavior
        UseMeanflow = false,
        TieWordEmbeddings = false,
        UseCache = true,
        InitializerRange = 0.02f,
        PretrainingTp = 1
    };

    /// <summary>
    /// Turbo Chatterbox configuration (GPT2-based, 24 layers, meanflow mode).
    /// Uses single-step inference with distilled model.
    /// </summary>
    public static ChatterboxConfig Turbo => new()
    {
        MVersion = ModelVersion.Turbo,
        ModelPath = "onnx-community/chatterbox-turbo-ONNX",
        Architecture = "Chatterbox-Turbo",
        
        // Text model config (GPT2)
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
        
        // Token IDs (GPT2-style)
        BosTokenId = 50256,
        EosTokenId = 50256,
        StartSpeechToken = 6561,
        StopSpeechToken = 6562,
        SilenceToken = 4299,
        
        // Model behavior
        UseMeanflow = true,
        ScaleAttnWeights = true,
        ScaleAttnByInverseLayerIdx = false,
        ReorderAndUpcastAttn = false,
        UseCache = true,
        InitializerRange = 0.02f
    };

    #endregion

    #region Core Properties

    public DeviceConfiguration Device { get; set; } = new DeviceConfiguration();
    public int SampleRate { get; set; } = 24000; // S3GEN_SR
    public string Architecture { get; set; } = "Chatterbox";
    public string Version { get; set; } = "1.0";
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>();
    public string? ModelPath { get; set; } = "onnx-community/chatterbox-ONNX";
    public ModelVersion MVersion { get; set; } = ModelVersion.Standard;

    #endregion

    #region Model Architecture Properties

    /// <summary>Text model type: "llama" for Standard, "gpt2" for Turbo.</summary>
    public string TextModelType { get; set; } = "llama";

    /// <summary>Vocabulary size. Standard: 8194, Turbo: 6563.</summary>
    public int VocabSize { get; set; } = 8194;

    /// <summary>Number of transformer layers. Standard: 30, Turbo: 24.</summary>
    public int NumHiddenLayers { get; set; } = 30;

    /// <summary>Number of attention heads.</summary>
    public int NumAttentionHeads { get; set; } = 16;

    /// <summary>Number of key-value heads (for grouped-query attention).</summary>
    public int NumKeyValueHeads { get; set; } = 16;

    /// <summary>Dimension of each attention head.</summary>
    public int HeadDim { get; set; } = 64;

    /// <summary>Hidden size of the model.</summary>
    public int HiddenSize { get; set; } = 1024;

    /// <summary>Intermediate size for feed-forward layers.</summary>
    public int IntermediateSize { get; set; } = 4096;

    /// <summary>Maximum sequence length.</summary>
    public int MaxPositionEmbeddings { get; set; } = 131072;

    /// <summary>Activation function. Standard: "silu", Turbo: "gelu_new".</summary>
    public string HiddenAct { get; set; } = "silu";

    #endregion

    #region Token IDs

    /// <summary>Beginning of sequence token ID.</summary>
    public int BosTokenId { get; set; } = 1;

    /// <summary>End of sequence token ID.</summary>
    public int EosTokenId { get; set; } = 2;

    /// <summary>Token ID that marks the start of speech tokens.</summary>
    public long StartSpeechToken { get; set; } = 6561;

    /// <summary>Token ID that marks the end of speech tokens.</summary>
    public long StopSpeechToken { get; set; } = 6562;

    /// <summary>Token ID representing silence.</summary>
    public long SilenceToken { get; set; } = 4299;

    #endregion

    #region Normalization and Regularization

    /// <summary>RMS normalization epsilon (Llama-style).</summary>
    public float RmsNormEps { get; set; } = 1e-05f;

    /// <summary>Layer normalization epsilon (GPT2-style).</summary>
    public float LayerNormEps { get; set; } = 1e-05f;

    /// <summary>Attention dropout rate.</summary>
    public float AttentionDropout { get; set; } = 0.0f;

    /// <summary>Embedding dropout rate (GPT2).</summary>
    public float EmbeddingDropout { get; set; } = 0.0f;

    /// <summary>Residual connection dropout rate (GPT2).</summary>
    public float ResidualDropout { get; set; } = 0.0f;

    /// <summary>Whether attention uses bias.</summary>
    public bool AttentionBias { get; set; } = false;

    /// <summary>Whether MLP uses bias.</summary>
    public bool MlpBias { get; set; } = false;

    #endregion

    #region RoPE Configuration (Llama)

    /// <summary>Base theta for rotary position embeddings.</summary>
    public float RopeTheta { get; set; } = 500000.0f;

    /// <summary>RoPE scaling factor.</summary>
    public float RopeScalingFactor { get; set; } = 8.0f;

    /// <summary>High frequency scaling factor for RoPE.</summary>
    public float RopeHighFreqFactor { get; set; } = 4.0f;

    /// <summary>Low frequency scaling factor for RoPE.</summary>
    public float RopeLowFreqFactor { get; set; } = 1.0f;

    /// <summary>Original max position embeddings for RoPE scaling.</summary>
    public int RopeOriginalMaxPositionEmbeddings { get; set; } = 8192;

    /// <summary>RoPE type identifier.</summary>
    public string RopeType { get; set; } = "llama3";

    #endregion

    #region GPT2-Specific Properties

    /// <summary>Whether to scale attention weights by 1/sqrt(head_dim).</summary>
    public bool ScaleAttnWeights { get; set; } = true;

    /// <summary>Whether to scale attention by inverse layer index.</summary>
    public bool ScaleAttnByInverseLayerIdx { get; set; } = false;

    /// <summary>Whether to reorder and upcast attention.</summary>
    public bool ReorderAndUpcastAttn { get; set; } = false;

    #endregion

    #region Model Behavior

    /// <summary>Whether this is a meanflow model (Turbo uses single-step inference).</summary>
    public bool UseMeanflow { get; set; } = false;

    /// <summary>Whether to tie word embeddings with output layer.</summary>
    public bool TieWordEmbeddings { get; set; } = false;

    /// <summary>Whether to use KV cache during generation.</summary>
    public bool UseCache { get; set; } = true;

    /// <summary>Initializer range for weights.</summary>
    public float InitializerRange { get; set; } = 0.02f;

    /// <summary>Pretraining tensor parallelism degree.</summary>
    public int PretrainingTp { get; set; } = 1;

    #endregion

    #region Helper Properties

    /// <summary>Whether this is the Turbo version of the model.</summary>
    public bool IsTurbo => MVersion == ModelVersion.Turbo;

    /// <summary>Whether this is the Standard version of the model.</summary>
    public bool IsStandard => MVersion == ModelVersion.Standard;

    #endregion

    #region Factory Methods

    /// <summary>
    /// Loads configuration from a model directory, auto-detecting Standard vs Turbo.
    /// </summary>
    public static ChatterboxConfig LoadFromDirectory(string modelDirectory)
    {
        var configPath = Path.Combine(modelDirectory, "config.json");

        if (!File.Exists(configPath))
        {
            // Return standard config if no config file found
            return Standard.Clone();
        }

        try
        {
            var json = File.ReadAllText(configPath);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            // Start with the appropriate base config based on detection
            ChatterboxConfig config;

            if (root.TryGetProperty("text_config", out var textConfig))
            {
                // Detect model type from text_config
                var modelType = textConfig.TryGetProperty("model_type", out var mt) 
                    ? mt.GetString() 
                    : null;

                var vocabSize = textConfig.TryGetProperty("vocab_size", out var vs) 
                    ? vs.GetInt32() 
                    : 8194;

                // GPT2-based = Turbo, Llama-based = Standard
                // Also detect by vocab size: 6563 = Turbo, 8194 = Standard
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
        catch (Exception ex)
        {
            Console.WriteLine($"Warning: Could not parse config.json: {ex.Message}");
            return Standard.Clone();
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
            config.NumKeyValueHeads = nh.GetInt32(); // GPT2 uses same for both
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

        // Calculate head dim from hidden size and num heads
        if (config.NumAttentionHeads > 0)
            config.HeadDim = config.HiddenSize / config.NumAttentionHeads;

        // Set intermediate size (n_inner, defaults to 4 * n_embd if null)
        if (textConfig.TryGetProperty("n_inner", out var ni) && ni.ValueKind != JsonValueKind.Null)
            config.IntermediateSize = ni.GetInt32();
        else
            config.IntermediateSize = config.HiddenSize * 4;
    }

    /// <summary>
    /// Creates a deep copy of this configuration.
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

    #endregion

    #region Nested Types

    public enum ModelVersion
    {
        Standard,
        Turbo
    }

    /// <summary>
    /// Configuration options for Chatterbox TTS generation.
    /// </summary>
    public class GenerationOptions
    {
        /// <summary>
        /// Maximum number of new tokens to generate. Default: 256.
        /// </summary>
        public int MaxNewTokens { get; set; } = 2048;

        /// <summary>
        /// Exaggeration factor for voice cloning (0.0 to 1.0). Default: 0.5.
        /// Higher values make the cloned voice more expressive but potentially less stable.
        /// </summary>
        public float Exaggeration { get; set; } = 0.5f;

        /// <summary>
        /// Repetition penalty to prevent repetitive generation. Default: 1.2.
        /// </summary>
        public float RepetitionPenalty { get; set; } = 1.2f;

        /// <summary>
        /// Temperature for sampling (higher = more random). Default: 0.8.
        /// </summary>
        public float Temperature { get; set; } = 0.8f;

        /// <summary>
        /// Top-p (nucleus) sampling parameter. Default: 0.9.
        /// </summary>
        public float TopP { get; set; } = 0.9f;

        /// <summary>
        /// Top-k sampling parameter. Default: 50.
        /// </summary>
        public int TopK { get; set; } = 50;

        /// <summary>
        /// Whether to use sampling during generation. Default: true.
        /// </summary>
        public bool DoSample { get; set; } = true;

        /// <summary>
        /// Whether to enable early stopping. Default: true.
        /// </summary>
        public bool EarlyStopping { get; set; } = true;

        /// <summary>
        /// Length penalty for beam search. Default: 1.0.
        /// </summary>
        public float LengthPenalty { get; set; } = 1.0f;

        /// <summary>
        /// Minimum length of generation. Default: 0.
        /// </summary>
        public int MinLength { get; set; } = 0;

        /// <summary>
        /// Number of beams for beam search. Default: 1 (greedy).
        /// </summary>
        public int NumBeams { get; set; } = 1;

        /// <summary>
        /// Number of sequences to return. Default: 1.
        /// </summary>
        public int NumReturnSequences { get; set; } = 1;

        /// <summary>
        /// Minimum probability threshold for sampling. Default: 0.0.
        /// </summary>
        public float MinP { get; set; } = 0.0f;

        /// <summary>
        /// Whether to normalize loudness of output audio. Default: true.
        /// </summary>
        public bool NormalizeLoudness { get; set; } = true;

        /// <summary>
        /// Number of CFM timesteps. Standard: 10, Turbo: 2.
        /// </summary>
        public int NumCfmTimesteps { get; set; } = 10;

        /// <summary>
        /// Whether to share buffer for past/present key values. Default: true.
        /// </summary>
        public bool PastPresentShareBuffer { get; set; } = true;

        /// <summary>
        /// Optional seed for reproducible sampling. Null uses non-deterministic sampling.
        /// </summary>
        public int? RandomSeed { get; set; }

        /// <summary>
        /// Whether to apply watermark to the generated audio. Default: false.
        /// </summary>
        public bool ApplyWatermark { get; set; } = false;

        /// <summary>
        /// Path to target voice file for voice cloning. If null, uses default voice.
        /// </summary>
        public string? TargetVoicePath { get; set; }

        /// <summary>
        /// Output directory for temporary files. Default: "converted".
        /// </summary>
        public string OutputDirectory { get; set; } = "converted";

        /// <summary>
        /// Validates the generation options against model constraints.
        /// </summary>
        public void Validate(ChatterboxConfig? config = null)
        {
            var maxPositions = config?.MaxPositionEmbeddings ?? 131072;

            if (MaxNewTokens <= 0)
                throw new ArgumentException($"MaxNewTokens must be positive, but is {MaxNewTokens}");

            if (MaxNewTokens > maxPositions)
                throw new ArgumentException($"MaxNewTokens ({MaxNewTokens}) exceeds model limit ({maxPositions})");

            if (Temperature <= 0)
                throw new ArgumentException($"Temperature must be positive, but is {Temperature}");

            if (TopP <= 0 || TopP > 1)
                throw new ArgumentException($"TopP must be between 0 and 1, but is {TopP}");

            if (TopK <= 0)
                throw new ArgumentException($"TopK must be positive, but is {TopK}");

            if (Exaggeration < 0 || Exaggeration > 1)
                throw new ArgumentException($"Exaggeration must be between 0 and 1, but is {Exaggeration}");

            if (RepetitionPenalty <= 0)
                throw new ArgumentException($"RepetitionPenalty must be positive, but is {RepetitionPenalty}");
        }

        /// <summary>
        /// Default options optimized for balanced quality and speed.
        /// </summary>
        public static GenerationOptions Default => new();

        /// <summary>
        /// Options for fast speech generation.
        /// </summary>
        public static GenerationOptions Fast => new()
        {
            Temperature = 1.0f,
            Exaggeration = 0.3f
        };

        /// <summary>
        /// Options for high-quality, expressive speech.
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
        public static GenerationOptions Turbo => new()
        {
            NumCfmTimesteps = 2,
            Temperature = 0.8f,
            TopP = 0.95f,
            TopK = 1000,
            RepetitionPenalty = 1.2f
        };
    }

    /// <summary>
    /// RoPE scaling configuration
    /// </summary>
    public class RopeScalingConfig
    {
        public float Factor { get; set; } = 8.0f;
        public float HighFreqFactor { get; set; } = 4.0f;
        public float LowFreqFactor { get; set; } = 1.0f;
        public int OriginalMaxPositionEmbeddings { get; set; } = 8192;
        public string RopeType { get; set; } = "llama3";
    }

    /// <summary>
    /// Repetition penalty processor configuration
    /// </summary>
    public class RepetitionPenaltyConfig
    {
        /// <summary>
        /// Penalty value for repetition (must be > 0). Default: 1.2.
        /// </summary>
        public float Penalty { get; set; } = 1.2f;

        /// <summary>
        /// Validates the penalty value.
        /// </summary>
        public void Validate()
        {
            if (Penalty <= 0)
                throw new ArgumentException($"Penalty must be a strictly positive float, but is {Penalty}");
        }
    }

    #endregion
}