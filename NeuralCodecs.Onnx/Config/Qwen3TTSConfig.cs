using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for Qwen3-TTS model. Qwen3-TTS is an autoregressive text-to-speech model
/// using a 12Hz audio tokenizer with 16 codebook layers and transformer-based talker for code generation.
/// </summary>
public class Qwen3TTSConfig : IModelConfig
{
    #region IModelConfig Implementation

    /// <inheritdoc/>
    [JsonIgnore]
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <inheritdoc/>
    [JsonIgnore]
    public string Architecture { get; set; } = "Qwen3TTS";

    /// <inheritdoc/>
    [JsonIgnore]
    public string Version { get; set; } = "1.0.0";

    /// <inheritdoc/>
    [JsonIgnore]
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>
    {
        { "model_type", "text-to-speech" },
        { "inference_type", "autoregressive" },
        { "framework", "onnx-runtime" }
    };

    /// <inheritdoc/>
    [JsonIgnore]
    public string? ModelPath { get; set; }

    /// <inheritdoc/>
    [JsonIgnore]
    public int SampleRate { get; set; } = 24000;

    #endregion IModelConfig Implementation

    #region Model Configuration

    /// <summary>
    /// Model type identifier (e.g., "qwen3_tts").
    /// </summary>
    [JsonPropertyName("model_type")]
    public string ModelType { get; set; } = "qwen3_tts";

    /// <summary>
    /// Tokenizer type (e.g., "qwen3_tts_tokenizer_12hz").
    /// </summary>
    [JsonPropertyName("tokenizer_type")]
    public string TokenizerType { get; set; } = "qwen3_tts_tokenizer_12hz";

    /// <summary>
    /// Model size variant (e.g., "0b6", "1b7").
    /// </summary>
    [JsonPropertyName("tts_model_size")]
    public string TtsModelSize { get; set; } = "0b6";

    /// <summary>
    /// Model type variant (e.g., "base").
    /// </summary>
    [JsonPropertyName("tts_model_type")]
    public string TtsModelType { get; set; } = "base";

    #endregion Model Configuration

    #region Text Tokenizer Special Tokens

    /// <summary>
    /// Token ID for "assistant" role token.
    /// </summary>
    [JsonPropertyName("assistant_token_id")]
    public int AssistantTokenId { get; set; } = 77091;

    /// <summary>
    /// Token ID for &lt;|im_start|&gt; marker.
    /// </summary>
    [JsonPropertyName("im_start_token_id")]
    public int ImStartTokenId { get; set; } = 151644;

    /// <summary>
    /// Token ID for &lt;|im_end|&gt; marker.
    /// </summary>
    [JsonPropertyName("im_end_token_id")]
    public int ImEndTokenId { get; set; } = 151645;

    /// <summary>
    /// Token ID for TTS beginning-of-sequence marker.
    /// </summary>
    [JsonPropertyName("tts_bos_token_id")]
    public int TtsBosTokenId { get; set; } = 151672;

    /// <summary>
    /// Token ID for TTS end-of-sequence marker.
    /// </summary>
    [JsonPropertyName("tts_eos_token_id")]
    public int TtsEosTokenId { get; set; } = 151673;

    /// <summary>
    /// Token ID for TTS padding.
    /// </summary>
    [JsonPropertyName("tts_pad_token_id")]
    public int TtsPadTokenId { get; set; } = 151671;

    #endregion Text Tokenizer Special Tokens

    #region Nested Configurations

    /// <summary>
    /// Speaker encoder configuration.
    /// </summary>
    [JsonPropertyName("speaker_encoder_config")]
    public SpeakerEncoderConfig SpeakerEncoder { get; set; } = new();

    /// <summary>
    /// Talker (decoder) configuration.
    /// </summary>
    [JsonPropertyName("talker_config")]
    public TalkerConfig Talker { get; set; } = new();

    #endregion Nested Configurations

    #region Computed Properties

    /// <summary>
    /// Whether this is the 0.6B model variant.
    /// </summary>
    [JsonIgnore]
    public bool Is06BModel => TtsModelSize == "0b6";

    /// <summary>
    /// Gets the ONNX directory suffix based on model size.
    /// </summary>
    [JsonIgnore]
    public string OnnxDirSuffix => Is06BModel ? "onnx_kv_06b" : "onnx_kv";

    #endregion Computed Properties
}

/// <summary>
/// Speaker encoder configuration for extracting speaker embeddings.
/// </summary>
public class SpeakerEncoderConfig
{
    /// <summary>
    /// Embedding dimension (1024 for 0.6B, 2048 for 1.7B).
    /// </summary>
    [JsonPropertyName("enc_dim")]
    public int EncoderDimension { get; set; } = 2048;

    /// <summary>
    /// Audio sample rate for speaker encoder (24000 Hz).
    /// </summary>
    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; } = 24000;

    /// <summary>
    /// FFT size for mel spectrogram.
    /// </summary>
    [JsonIgnore]
    public int NFft { get; set; } = 1024;

    /// <summary>
    /// Hop length for mel spectrogram.
    /// </summary>
    [JsonIgnore]
    public int HopSize { get; set; } = 256;

    /// <summary>
    /// Window size for mel spectrogram.
    /// </summary>
    [JsonIgnore]
    public int WinSize { get; set; } = 1024;

    /// <summary>
    /// Number of mel filterbank channels.
    /// </summary>
    [JsonIgnore]
    public int NumMels { get; set; } = 128;

    /// <summary>
    /// Minimum frequency for mel spectrogram.
    /// </summary>
    [JsonIgnore]
    public float FMin { get; set; } = 0.0f;

    /// <summary>
    /// Maximum frequency for mel spectrogram.
    /// </summary>
    [JsonIgnore]
    public float FMax { get; set; } = 12000.0f;
}

/// <summary>
/// Talker (transformer decoder) configuration.
/// </summary>
public class TalkerConfig
{
    #region Model Architecture

    /// <summary>
    /// Hidden dimension of the talker model.
    /// </summary>
    [JsonPropertyName("hidden_size")]
    public int HiddenSize { get; set; } = 2048;

    /// <summary>
    /// Number of transformer layers.
    /// </summary>
    [JsonPropertyName("num_hidden_layers")]
    public int NumHiddenLayers { get; set; } = 28;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    [JsonPropertyName("num_attention_heads")]
    public int NumAttentionHeads { get; set; } = 16;

    /// <summary>
    /// Number of key-value heads (for GQA).
    /// </summary>
    [JsonPropertyName("num_key_value_heads")]
    public int NumKeyValueHeads { get; set; } = 8;

    /// <summary>
    /// Number of codec codebook groups (16 for 12Hz tokenizer).
    /// </summary>
    [JsonPropertyName("num_code_groups")]
    public int NumCodeGroups { get; set; } = 16;

    /// <summary>
    /// Codec vocabulary size.
    /// </summary>
    [JsonPropertyName("vocab_size")]
    public int VocabSize { get; set; } = 3072;

    /// <summary>
    /// Text vocabulary size.
    /// </summary>
    [JsonPropertyName("text_vocab_size")]
    public int TextVocabSize { get; set; } = 151936;

    /// <summary>
    /// Intermediate (FFN) size.
    /// </summary>
    [JsonPropertyName("intermediate_size")]
    public int IntermediateSize { get; set; } = 6144;

    /// <summary>
    /// Dimension per attention head.
    /// </summary>
    [JsonPropertyName("head_dim")]
    public int HeadDim { get; set; } = 128;

    /// <summary>
    /// Text hidden size for projection.
    /// </summary>
    [JsonPropertyName("text_hidden_size")]
    public int TextHiddenSize { get; set; } = 2048;

    #endregion Model Architecture

    #region Codec Token IDs

    /// <summary>
    /// Codec beginning-of-sequence token ID.
    /// </summary>
    [JsonPropertyName("codec_bos_id")]
    public int CodecBosId { get; set; } = 2149;

    /// <summary>
    /// Codec end-of-sequence token ID.
    /// </summary>
    [JsonPropertyName("codec_eos_token_id")]
    public int CodecEosTokenId { get; set; } = 2150;

    /// <summary>
    /// Codec padding token ID.
    /// </summary>
    [JsonPropertyName("codec_pad_id")]
    public int CodecPadId { get; set; } = 2148;

    /// <summary>
    /// Codec "think" token ID (for language specification).
    /// </summary>
    [JsonPropertyName("codec_think_id")]
    public int CodecThinkId { get; set; } = 2154;

    /// <summary>
    /// Codec "no think" token ID.
    /// </summary>
    [JsonPropertyName("codec_nothink_id")]
    public int CodecNothinkId { get; set; } = 2155;

    /// <summary>
    /// Codec think block beginning token ID.
    /// </summary>
    [JsonPropertyName("codec_think_bos_id")]
    public int CodecThinkBosId { get; set; } = 2156;

    /// <summary>
    /// Codec think block ending token ID.
    /// </summary>
    [JsonPropertyName("codec_think_eos_id")]
    public int CodecThinkEosId { get; set; } = 2157;

    #endregion Codec Token IDs

    #region Language IDs

    /// <summary>
    /// Language ID mappings for codec tokens.
    /// </summary>
    [JsonPropertyName("codec_language_id")]
    public Dictionary<string, int> CodecLanguageId { get; set; } = new()
    {
        ["chinese"] = 2055,
        ["english"] = 2050,
        ["german"] = 2053,
        ["italian"] = 2070,
        ["portuguese"] = 2071,
        ["spanish"] = 2054,
        ["japanese"] = 2058,
        ["korean"] = 2064,
        ["french"] = 2061,
        ["russian"] = 2069
    };

    #endregion Language IDs

    #region RoPE Configuration

    /// <summary>
    /// RoPE theta base value.
    /// </summary>
    [JsonPropertyName("rope_theta")]
    public float RopeTheta { get; set; } = 1000000.0f;

    /// <summary>
    /// Maximum position embeddings.
    /// </summary>
    [JsonPropertyName("max_position_embeddings")]
    public int MaxPositionEmbeddings { get; set; } = 32768;

    #endregion RoPE Configuration
}

/// <summary>
/// Generation options for Qwen3-TTS synthesis.
/// </summary>
public class Qwen3TTSGenerationOptions
{
    /// <summary>
    /// Maximum number of new tokens to generate.
    /// </summary>
    public int MaxNewTokens { get; set; } = 2048;

    /// <summary>
    /// Whether to use sampling (true) or greedy decoding (false).
    /// </summary>
    public bool DoSample { get; set; } = true;

    /// <summary>
    /// Top-K sampling parameter.
    /// </summary>
    public int TopK { get; set; } = 50;

    /// <summary>
    /// Top-P (nucleus) sampling parameter.
    /// </summary>
    public float TopP { get; set; } = 1.0f;

    /// <summary>
    /// Temperature for sampling (higher = more random).
    /// </summary>
    public float Temperature { get; set; } = 0.9f;

    /// <summary>
    /// Repetition penalty to reduce repeated tokens.
    /// </summary>
    public float RepetitionPenalty { get; set; } = 1.05f;

    /// <summary>
    /// Whether to use sampling for sub-talker (code predictor).
    /// </summary>
    public bool SubtalkerDoSample { get; set; } = true;

    /// <summary>
    /// Top-K for sub-talker sampling.
    /// </summary>
    public int SubtalkerTopK { get; set; } = 50;

    /// <summary>
    /// Top-P for sub-talker sampling.
    /// </summary>
    public float SubtalkerTopP { get; set; } = 1.0f;

    /// <summary>
    /// Temperature for sub-talker sampling.
    /// </summary>
    public float SubtalkerTemperature { get; set; } = 0.9f;

    /// <summary>
    /// Target language for synthesis (e.g., "english", "chinese", "auto").
    /// </summary>
    public string Language { get; set; } = "auto";

    /// <summary>
    /// Random seed for reproducibility (null for random).
    /// </summary>
    public int? Seed { get; set; }

    /// <summary>
    /// Whether to output verbose logging during generation.
    /// </summary>
    public bool Verbose { get; set; } = false;

    /// <summary>
    /// Non-streaming mode generates the full sequence before any output. When enabled, text and
    /// codec embeddings are aligned differently for better quality at the cost of not supporting
    /// streaming output.
    /// </summary>
    public bool NonStreamingMode { get; set; } = false;

    /// <summary>
    /// Default generation options.
    /// </summary>
    public static Qwen3TTSGenerationOptions Default => new();

    /// <summary>
    /// High-quality generation options (lower temperature, more deterministic).
    /// </summary>
    public static Qwen3TTSGenerationOptions HighQuality => new()
    {
        Temperature = 0.7f,
        SubtalkerTemperature = 0.7f,
        RepetitionPenalty = 1.1f
    };

    /// <summary>
    /// Fast generation options (greedy decoding).
    /// </summary>
    public static Qwen3TTSGenerationOptions Fast => new()
    {
        DoSample = false,
        SubtalkerDoSample = false,
        MaxNewTokens = 1024
    };
}

/// <summary>
/// Voice cloning mode for Qwen3-TTS.
/// </summary>
public enum VoiceCloneMode
{
    /// <summary>
    /// X-Vector only mode: uses only speaker embedding. Faster but less accurate voice cloning.
    /// </summary>
    XVectorOnly,

    /// <summary>
    /// In-Context Learning mode: uses speaker embedding AND reference audio codes. Higher quality
    /// voice cloning but requires reference text transcript.
    /// </summary>
    InContextLearning
}

/// <summary>
/// Voice clone prompt data for voice cloning.
/// </summary>
public class VoiceClonePrompt
{
    /// <summary>
    /// Reference audio codes from the 12Hz tokenizer [T, 16]. Required for ICL mode.
    /// </summary>
    public long[,]? RefCodes { get; set; }

    /// <summary>
    /// Speaker embedding extracted from reference audio.
    /// </summary>
    public float[]? SpeakerEmbedding { get; set; }

    /// <summary>
    /// Voice cloning mode.
    /// </summary>
    public VoiceCloneMode Mode { get; set; } = VoiceCloneMode.InContextLearning;

    /// <summary>
    /// Reference text transcript (required for ICL mode).
    /// </summary>
    public string? ReferenceText { get; set; }

    /// <summary>
    /// Whether X-Vector only mode is enabled.
    /// </summary>
    public bool IsXVectorOnly => Mode == VoiceCloneMode.XVectorOnly;

    /// <summary>
    /// Whether ICL mode is enabled.
    /// </summary>
    public bool IsIclMode => Mode == VoiceCloneMode.InContextLearning;
}