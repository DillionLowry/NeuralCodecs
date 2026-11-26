using NeuralCodecs.Core.Configuration;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration for Qwen3-TTS, read from the model's config.json. Qwen3-TTS is an autoregressive
/// text-to-speech model with a 12 Hz audio tokenizer (16 codebooks) and a transformer talker.
/// </summary>
/// <remarks>Use <see cref="Load"/> to read config.json from a model directory.</remarks>
public class Qwen3TTSConfig : IModelConfig
{
    private static readonly JsonSerializerOptions s_jsonOptions = new()
    {
        PropertyNameCaseInsensitive = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        NumberHandling = JsonNumberHandling.AllowReadingFromString,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true
    };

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

    #region config.json

    /// <summary>
    /// ONNX directory the model was loaded from. Set by <see cref="Models.Qwen3.Qwen3TTS"/>.
    /// </summary>
    [JsonIgnore]
    public string? OnnxDir { get; set; }

    [JsonPropertyName("architectures")]
    public string[]? Architectures { get; set; }

    [JsonPropertyName("model_type")]
    public string ModelType { get; set; } = "qwen3_tts";

    [JsonPropertyName("tokenizer_type")]
    public string TokenizerType { get; set; } = "qwen3_tts_tokenizer_12hz";

    /// <summary>
    /// Model size variant (e.g., "0b6", "1b7").
    /// </summary>
    [JsonPropertyName("tts_model_size")]
    public string TtsModelSize { get; set; } = "0b6";

    [JsonPropertyName("tts_model_type")]
    public string TtsModelType { get; set; } = "base";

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

    [JsonPropertyName("transformers_version")]
    public string? TransformersVersion { get; set; }

    /// <summary>
    /// Speaker encoder configuration. Null for CustomVoice and VoiceDesign models, which have no
    /// speaker encoder.
    /// </summary>
    [JsonPropertyName("speaker_encoder_config")]
    public SpeakerEncoderConfig? SpeakerEncoder { get; set; }

    /// <summary>
    /// Talker (decoder) configuration.
    /// </summary>
    [JsonPropertyName("talker_config")]
    public TalkerConfig Talker { get; set; } = new();

    [JsonIgnore]
    public static Qwen3TTSConfig Default0b6 => new()
    {
        SpeakerEncoder = SpeakerEncoderConfig.SpeakerEncoder0b6,
        Talker = TalkerConfig.Talker0b6
    };

    [JsonIgnore]
    public static Qwen3TTSConfig Default1b7 => new()
    {
        SpeakerEncoder = SpeakerEncoderConfig.SpeakerEncoder1b7,
        Talker = TalkerConfig.Talker1b7
    };

    #endregion config.json

    #region Computed Properties

    /// <summary>
    /// Whether this is the 0.6B model variant.
    /// </summary>
    [JsonIgnore]
    public bool Is06BModel => TtsModelSize == "0b6";

    /// <summary>
    /// Gets the directory name of the original ONNX export for this model size.
    /// </summary>
    [JsonIgnore]
    public string OnnxDirSuffix => Is06BModel ? "onnx_kv_06b" : "onnx_kv";

    #endregion Computed Properties

    /// <summary>
    /// Reads config.json from a model directory.
    /// </summary>
    /// <param name="modelDirectory">Directory containing config.json.</param>
    /// <returns>The configuration, with <see cref="ModelPath"/> set to <paramref name="modelDirectory"/>.</returns>
    /// <exception cref="FileNotFoundException">config.json does not exist.</exception>
    /// <exception cref="InvalidOperationException">config.json could not be read.</exception>
    public static Qwen3TTSConfig Load(string modelDirectory)
    {
        var configPath = Path.Combine(modelDirectory, "config.json");
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"config.json not found: {configPath}", configPath);

        var config = JsonSerializer.Deserialize<Qwen3TTSConfig>(File.ReadAllText(configPath), s_jsonOptions)
            ?? throw new InvalidOperationException($"Failed to deserialize {configPath}");
        config.ModelPath = modelDirectory;
        return config;
    }

    /// <summary>
    /// Configuration for the Talker (decoder) model. Specifies codec tokens, language mappings,
    /// speaker IDs, and model architecture parameters.
    /// </summary>
    public class TalkerConfig
    {
        [JsonPropertyName("attention_bias")]
        public bool AttentionBias { get; set; } = false;

        [JsonPropertyName("attention_dropout")]
        public int AttentionDropout { get; set; } = 0;

        [JsonPropertyName("codec_bos_id")]
        public int CodecBosId { get; set; } = 2149;

        [JsonPropertyName("codec_eos_token_id")]
        public int CodecEosTokenId { get; set; } = 2150;

        [JsonPropertyName("codec_think_id")]
        public int CodecThinkId { get; set; } = 2154;

        [JsonPropertyName("codec_nothink_id")]
        public int CodecNothinkId { get; set; } = 2155;

        [JsonPropertyName("codec_pad_id")]
        public int CodecPadId { get; set; } = 2148;

        [JsonPropertyName("codec_think_bos_id")]
        public int CodecThinkBosId { get; set; } = 2156;

        [JsonPropertyName("codec_think_eos_id")]
        public int CodecThinkEosId { get; set; } = 2157;

        [JsonPropertyName("codec_language_id")]
        [JsonConverter(typeof(LowercaseKeyDictionaryConverter))]
        public Dictionary<string, int>? CodecLanguageId { get; set; } = new()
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

        [JsonPropertyName("spk_id")]
        [JsonConverter(typeof(LowercaseKeyDictionaryConverter))]
        public Dictionary<string, int>? SpkId { get; set; }

        [JsonPropertyName("spk_is_dialect")]
        [JsonConverter(typeof(LowercaseKeyObjectDictionaryConverter))]
        public Dictionary<string, object>? SpkIsDialect { get; set; }

        [JsonPropertyName("head_dim")]
        public int HeadDim { get; set; } = 128;

        [JsonPropertyName("hidden_act")]
        public string HiddenAct { get; set; } = "silu";

        /// <summary>
        /// Text hidden size for projection. 1024 for 0.6B model, 2048 for 1.7B model.
        /// </summary>
        [JsonPropertyName("hidden_size")]
        public int HiddenSize { get; set; } = 1024;

        [JsonPropertyName("initializer_range")]
        public float InitializerRange { get; set; } = 0.02f;

        /// <summary>
        /// Intermediate (FFN) size. 3072 for 0.6B model, 6144 for 1.7B model.
        /// </summary>
        [JsonPropertyName("intermediate_size")]
        public int IntermediateSize { get; set; } = 3072;

        [JsonPropertyName("max_position_embeddings")]
        public int MaxPositionEmbeddings { get; set; } = 32768;

        [JsonPropertyName("num_attention_heads")]
        public int NumAttentionHeads { get; set; } = 16;

        [JsonPropertyName("num_code_groups")]
        public int NumCodeGroups { get; set; } = 16;

        [JsonPropertyName("num_hidden_layers")]
        public int NumHiddenLayers { get; set; } = 28;

        [JsonPropertyName("num_key_value_heads")]
        public int NumKeyValueHeads { get; set; } = 8;

        [JsonPropertyName("position_id_per_seconds")]
        public int PositionIdPerSeconds { get; set; } = 13;

        [JsonPropertyName("rms_norm_eps")]
        public float RmsNormEps { get; set; } = 1e-06f;

        [JsonPropertyName("rope_scaling")]
        public RopeScalingConfig? RopeScaling { get; set; }

        [JsonPropertyName("rope_theta")]
        public int RopeTheta { get; set; } = 1000000;

        [JsonPropertyName("sliding_window")]
        public int? SlidingWindow { get; set; }

        [JsonPropertyName("text_hidden_size")]
        public int TextHiddenSize { get; set; } = 2048;

        [JsonPropertyName("text_vocab_size")]
        public int TextVocabSize { get; set; } = 151936;

        [JsonPropertyName("use_cache")]
        public bool UseCache { get; set; } = true;

        [JsonPropertyName("use_sliding_window")]
        public bool UseSlidingWindow { get; set; } = false;

        [JsonPropertyName("vocab_size")]
        public int VocabSize { get; set; } = 3072;

        [JsonPropertyName("code_predictor_config")]
        public CodePredictorConfig? CodePredictor { get; set; }

        [JsonIgnore]
        public static TalkerConfig Talker0b6 => new() { HiddenSize = 1024, IntermediateSize = 3072 };

        [JsonIgnore]
        public static TalkerConfig Talker1b7 => new() { HiddenSize = 2048, IntermediateSize = 6144 };
    }

    public class RopeScalingConfig
    {
        [JsonPropertyName("interleaved")]
        public bool Interleaved { get; set; } = true;

        [JsonPropertyName("mrope_section")]
        public int[]? MropeSection { get; set; }

        [JsonPropertyName("rope_type")]
        public string RopeType { get; set; } = "default";

        [JsonPropertyName("type")]
        public string Type { get; set; } = "default";
    }

    public class CodePredictorConfig
    {
        [JsonPropertyName("model_type")]
        public string ModelType { get; set; } = "qwen3_tts_talker_code_predictor";

        [JsonPropertyName("attention_bias")]
        public bool AttentionBias { get; set; } = false;

        [JsonPropertyName("attention_dropout")]
        public int AttentionDropout { get; set; } = 0;

        [JsonPropertyName("head_dim")]
        public int HeadDim { get; set; } = 128;

        [JsonPropertyName("hidden_act")]
        public string HiddenAct { get; set; } = "silu";

        [JsonPropertyName("hidden_size")]
        public int HiddenSize { get; set; } = 1024;

        [JsonPropertyName("initializer_range")]
        public float InitializerRange { get; set; } = 0.02f;

        [JsonPropertyName("intermediate_size")]
        public int IntermediateSize { get; set; } = 3072;

        [JsonPropertyName("layer_types")]
        public string[]? LayerTypes { get; set; }

        [JsonPropertyName("max_position_embeddings")]
        public int MaxPositionEmbeddings { get; set; } = 65536;

        [JsonPropertyName("max_window_layers")]
        public int MaxWindowLayers { get; set; } = 28;

        [JsonPropertyName("num_attention_heads")]
        public int NumAttentionHeads { get; set; } = 16;

        [JsonPropertyName("num_code_groups")]
        public int NumCodeGroups { get; set; } = 16;

        [JsonPropertyName("num_hidden_layers")]
        public int NumHiddenLayers { get; set; } = 5;

        [JsonPropertyName("num_key_value_heads")]
        public int NumKeyValueHeads { get; set; } = 8;

        [JsonPropertyName("rms_norm_eps")]
        public float RmsNormEps { get; set; } = 1e-06f;

        [JsonPropertyName("rope_scaling")]
        public object? RopeScaling { get; set; }

        [JsonPropertyName("rope_theta")]
        public int RopeTheta { get; set; } = 1000000;

        [JsonPropertyName("sliding_window")]
        public int? SlidingWindow { get; set; }

        [JsonPropertyName("use_cache")]
        public bool UseCache { get; set; } = true;

        [JsonPropertyName("use_sliding_window")]
        public bool UseSlidingWindow { get; set; } = false;

        [JsonPropertyName("vocab_size")]
        public int VocabSize { get; set; } = 2048;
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
        public int EncoderDimension { get; set; } = 1024;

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

        public static SpeakerEncoderConfig SpeakerEncoder0b6 => new();
        public static SpeakerEncoderConfig SpeakerEncoder1b7 => new() { EncoderDimension = 2048 };
    }
}

/// <summary>
/// Converts dictionary keys to lowercase during deserialization.
/// </summary>
internal class LowercaseKeyDictionaryConverter : JsonConverter<Dictionary<string, int>>
{
    public override Dictionary<string, int>? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null)
            return null;

        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected start of object");

        var dictionary = new Dictionary<string, int>();

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndObject)
                return dictionary;

            if (reader.TokenType != JsonTokenType.PropertyName)
                throw new JsonException("Expected property name");

            var key = reader.GetString()?.ToLowerInvariant() ?? string.Empty;

            reader.Read();
            var value = reader.GetInt32();

            dictionary[key] = value;
        }

        throw new JsonException("Unexpected end of JSON");
    }

    public override void Write(Utf8JsonWriter writer, Dictionary<string, int> value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        foreach (var kvp in value)
        {
            writer.WriteNumber(kvp.Key, kvp.Value);
        }
        writer.WriteEndObject();
    }
}

/// <summary>
/// Converts dictionary keys to lowercase and handles various value types during deserialization.
/// </summary>
internal class LowercaseKeyObjectDictionaryConverter : JsonConverter<Dictionary<string, object>>
{
    public override Dictionary<string, object>? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null)
            return null;

        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected start of object");

        var dictionary = new Dictionary<string, object>();

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndObject)
                return dictionary;

            if (reader.TokenType != JsonTokenType.PropertyName)
                throw new JsonException("Expected property name");

            var key = reader.GetString()?.ToLowerInvariant() ?? string.Empty;

            reader.Read();
            object value = reader.TokenType switch
            {
                JsonTokenType.String => reader.GetString() ?? string.Empty,
                JsonTokenType.Number => reader.TryGetInt32(out var i) ? i : reader.GetDouble(),
                JsonTokenType.True => true,
                JsonTokenType.False => false,
                JsonTokenType.Null => null!,
                _ => throw new JsonException($"Unsupported value type: {reader.TokenType}")
            };

            dictionary[key] = value;
        }

        throw new JsonException("Unexpected end of JSON");
    }

    public override void Write(Utf8JsonWriter writer, Dictionary<string, object> value, JsonSerializerOptions options)
    {
        writer.WriteStartObject();
        foreach (var kvp in value)
        {
            writer.WritePropertyName(kvp.Key);
            JsonSerializer.Serialize(writer, kvp.Value, options);
        }
        writer.WriteEndObject();
    }
}