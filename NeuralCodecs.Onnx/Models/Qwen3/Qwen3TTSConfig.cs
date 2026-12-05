using System.Text.Json;
using System.Text.Json.Serialization;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Configuration for Qwen3-TTS: the model settings (token ids, codec tokens, languages, speakers,
/// layer sizes) and the settings of its ONNX graphs. Qwen3-TTS is an autoregressive
/// text-to-speech model with a 12 Hz audio tokenizer (16 codebooks) and a transformer talker.
/// </summary>
/// <remarks>
/// The config.json of a graph folder, written by python_tools/Qwen3/export_qwen3.py, holds both.
/// Its graph settings are read into <see cref="Onnx"/>. The config.json of a PyTorch checkpoint
/// holds only the model settings. Use <see cref="Load(string)"/> for one folder, or
/// <see cref="Load(string, string)"/> to take the model settings from another folder.
/// </remarks>
public class Qwen3TTSConfig
{
    /// <summary>File name of the config in a graph folder and in a PyTorch checkpoint.</summary>
    public const string ConfigFileName = "config.json";

    private static readonly JsonSerializerOptions s_jsonOptions = new()
    {
        PropertyNameCaseInsensitive = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        NumberHandling = JsonNumberHandling.AllowReadingFromString,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true
    };

    /// <summary>
    /// Directory config.json was read from. Set by <see cref="Load(string)"/>.
    /// </summary>
    [JsonIgnore]
    public string? ModelPath { get; set; }

    /// <summary>
    /// Directory of the ONNX graphs, whose config.json <see cref="Onnx"/> was read from. Set when
    /// <see cref="Onnx"/> is.
    /// </summary>
    [JsonIgnore]
    public string? OnnxPath { get; set; }

    /// <summary>
    /// Settings of the ONNX graphs: their files, the talker's KV capacity and the largest batch.
    /// Null when the config.json read was a PyTorch checkpoint's.
    /// </summary>
    [JsonIgnore]
    public OnnxConfig? Onnx { get; set; }

    #region config.json

    /// <summary>
    /// Model class names from config.json. Informational.
    /// </summary>
    [JsonPropertyName("architectures")]
    public string[]? Architectures { get; set; }

    /// <summary>
    /// Model type from config.json. Informational.
    /// </summary>
    [JsonPropertyName("model_type")]
    public string ModelType { get; set; } = "qwen3_tts";

    /// <summary>
    /// Audio tokenizer type from config.json. Informational.
    /// </summary>
    [JsonPropertyName("tokenizer_type")]
    public string TokenizerType { get; set; } = "qwen3_tts_tokenizer_12hz";

    /// <summary>
    /// Model size variant (e.g., "0b6", "1b7").
    /// </summary>
    [JsonPropertyName("tts_model_size")]
    public string TtsModelSize { get; set; } = "0b6";

    /// <summary>
    /// Checkpoint variant: "base" (voice cloning), "custom_voice" (built-in speakers) or
    /// "voice_design" (voice from an instruction). Generation rejects options the variant does not
    /// support.
    /// </summary>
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

    /// <summary>
    /// Transformers version that wrote config.json. Informational.
    /// </summary>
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

    /// <summary>
    /// Settings of the 0.6B model, for use without a config.json.
    /// </summary>
    [JsonIgnore]
    public static Qwen3TTSConfig Default0b6 => new()
    {
        SpeakerEncoder = SpeakerEncoderConfig.SpeakerEncoder0b6,
        Talker = TalkerConfig.Talker0b6
    };

    /// <summary>
    /// Settings of the 1.7B model, for use without a config.json.
    /// </summary>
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

    #endregion Computed Properties

    /// <summary>
    /// Reads the config.json of a graph folder or of a PyTorch checkpoint.
    /// </summary>
    /// <param name="modelDirectory">Directory containing config.json.</param>
    /// <returns>
    /// The configuration, with <see cref="ModelPath"/> set to <paramref name="modelDirectory"/>, and
    /// <see cref="Onnx"/> and <see cref="OnnxPath"/> set when it is a graph folder.
    /// </returns>
    /// <exception cref="FileNotFoundException">config.json does not exist.</exception>
    /// <exception cref="InvalidOperationException">config.json could not be read.</exception>
    /// <exception cref="ConfigurationException">The graph settings are invalid.</exception>
    public static Qwen3TTSConfig Load(string modelDirectory)
    {
        var config = ReadConfigJson(modelDirectory);
        if (HasOnnxConfig(modelDirectory))
            config.ReadOnnxConfig(modelDirectory);
        return config;
    }

    /// <summary>
    /// Reads the model settings from the config.json of <paramref name="modelDirectory"/> and the
    /// graph settings from the config.json of <paramref name="onnxDirectory"/>, and checks that the
    /// graphs were made from the model the first describes.
    /// </summary>
    /// <param name="modelDirectory">Directory containing config.json, such as a PyTorch checkpoint.</param>
    /// <param name="onnxDirectory">Graph folder, with the ONNX graphs and their config.json.</param>
    /// <exception cref="FileNotFoundException">
    /// A config.json does not exist, or the one in <paramref name="onnxDirectory"/> has no graph settings.
    /// </exception>
    /// <exception cref="InvalidOperationException">config.json could not be read.</exception>
    /// <exception cref="ConfigurationException">
    /// The graph settings are invalid or describe graphs of another model type or size.
    /// </exception>
    public static Qwen3TTSConfig Load(string modelDirectory, string onnxDirectory)
    {
        var config = ReadConfigJson(modelDirectory);
        if (!HasOnnxConfig(onnxDirectory))
        {
            var path = Path.Combine(onnxDirectory, ConfigFileName);
            throw new FileNotFoundException(
                $"{path} does not exist or has no ONNX graph settings. Export the model with " +
                "python_tools/Qwen3/export_qwen3.py, or update older exports with python_tools/Qwen3/migrate_config.py.",
                path);
        }
        config.ReadOnnxConfig(onnxDirectory);
        return config;
    }

    /// <summary>
    /// Returns whether <paramref name="directory"/> is a graph folder: its config.json exists and
    /// has a "format" entry, which the config.json of a PyTorch checkpoint lacks. A config.json
    /// that is not valid JSON does not count.
    /// </summary>
    public static bool HasOnnxConfig(string directory)
    {
        var path = Path.Combine(directory, ConfigFileName);
        if (!File.Exists(path))
            return false;
        try
        {
            using var stream = File.OpenRead(path);
            using var document = JsonDocument.Parse(stream, new JsonDocumentOptions
            {
                CommentHandling = JsonCommentHandling.Skip,
                AllowTrailingCommas = true
            });
            return document.RootElement.ValueKind == JsonValueKind.Object
                && document.RootElement.TryGetProperty("format", out _);
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static Qwen3TTSConfig ReadConfigJson(string modelDirectory)
    {
        var configPath = Path.Combine(modelDirectory, ConfigFileName);
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"config.json not found: {configPath}", configPath);

        var config = JsonSerializer.Deserialize<Qwen3TTSConfig>(File.ReadAllText(configPath), s_jsonOptions)
            ?? throw new InvalidOperationException($"Failed to deserialize {configPath}");
        config.ModelPath = modelDirectory;
        return config;
    }

    /// <summary>
    /// Reads and checks the graph settings in the config.json of <paramref name="onnxDirectory"/>
    /// and sets <see cref="Onnx"/> and <see cref="OnnxPath"/>.
    /// </summary>
    private void ReadOnnxConfig(string onnxDirectory)
    {
        var path = Path.Combine(onnxDirectory, ConfigFileName);
        OnnxConfig onnx;
        try
        {
            onnx = ModelConfigFile.Read<OnnxConfig>(path);
            onnx.Validate();
        }
        catch (ConfigurationException ex)
        {
            throw new ConfigurationException($"Invalid {path}: {ex.Message}", ex);
        }

        // Graphs of one model type or size do not match the token ids and sizes of another.
        if (onnx.Source is { } source
            && ((source.TtsModelType is { } type && type != TtsModelType)
                || (source.TtsModelSize is { } size && size != TtsModelSize)))
        {
            throw new ConfigurationException(
                $"The graphs in {onnxDirectory} were made from a {source.TtsModelSize} {source.TtsModelType} model, " +
                $"but {Path.Combine(ModelPath ?? onnxDirectory, ConfigFileName)} describes a {TtsModelSize} {TtsModelType} model.",
                nameof(OnnxSourceConfig.TtsModelType), source.TtsModelType);
        }

        Onnx = onnx;
        OnnxPath = onnxDirectory;
    }

    /// <summary>
    /// Returns the path of a graph that <see cref="Onnx"/> lists and whose file exists, or null.
    /// </summary>
    /// <param name="name">Graph name, such as <see cref="OnnxConfig.Talker"/>.</param>
    internal string? GraphPath(string name)
    {
        if (Onnx is null || OnnxPath is null || Onnx.Graph(name) is not { Filename: { } filename })
            return null;
        var path = Path.Combine(OnnxPath, filename);
        return File.Exists(path) ? path : null;
    }

    /// <summary>Returns the path of a graph the model needs.</summary>
    /// <param name="name">Graph name, such as <see cref="OnnxConfig.Talker"/>.</param>
    /// <exception cref="LoadException">
    /// No graph settings were read, they do not list the graph, or the file is missing.
    /// </exception>
    internal string RequireGraph(string name) =>
        GraphPath(name) ?? throw new LoadException(
            OnnxPath is null
                ? $"No ONNX graph settings were read, so the {name} graph cannot be found."
                : $"The {name} graph is not listed in {Path.Combine(OnnxPath, ConfigFileName)}, or its file is missing.",
            "Qwen3TTS", OnnxPath);

    /// <summary>
    /// Configuration for the Talker (decoder) model. Specifies codec tokens, language mappings,
    /// speaker IDs, and model architecture parameters.
    /// </summary>
    public class TalkerConfig
    {
        /// <summary>
        /// Whether the attention projections have a bias. Informational for the ONNX graphs.
        /// </summary>
        [JsonPropertyName("attention_bias")]
        public bool AttentionBias { get; set; } = false;

        /// <summary>
        /// Attention dropout used in training. Informational.
        /// </summary>
        [JsonPropertyName("attention_dropout")]
        public float AttentionDropout { get; set; }

        /// <summary>
        /// Codec token that starts the audio codes, after the codec prefix.
        /// </summary>
        [JsonPropertyName("codec_bos_id")]
        public int CodecBosId { get; set; } = 2149;

        /// <summary>
        /// Codec token that ends generation.
        /// </summary>
        [JsonPropertyName("codec_eos_token_id")]
        public int CodecEosTokenId { get; set; } = 2150;

        /// <summary>
        /// First codec prefix token when a language is set.
        /// </summary>
        [JsonPropertyName("codec_think_id")]
        public int CodecThinkId { get; set; } = 2154;

        /// <summary>
        /// First codec prefix token when the language is "auto".
        /// </summary>
        [JsonPropertyName("codec_nothink_id")]
        public int CodecNothinkId { get; set; } = 2155;

        /// <summary>
        /// Codec padding token. It also precedes <see cref="CodecBosId"/> in the prompt.
        /// </summary>
        [JsonPropertyName("codec_pad_id")]
        public int CodecPadId { get; set; } = 2148;

        /// <summary>
        /// Codec token that opens the language section of the codec prefix.
        /// </summary>
        [JsonPropertyName("codec_think_bos_id")]
        public int CodecThinkBosId { get; set; } = 2156;

        /// <summary>
        /// Codec token that closes the language section of the codec prefix.
        /// </summary>
        [JsonPropertyName("codec_think_eos_id")]
        public int CodecThinkEosId { get; set; } = 2157;

        /// <summary>
        /// Codec token for each language name, with lowercase keys. Dialect names are also keys.
        /// </summary>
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

        /// <summary>
        /// Codec token for each built-in speaker of a CustomVoice model, with lowercase keys. Null
        /// for other variants.
        /// </summary>
        [JsonPropertyName("spk_id")]
        [JsonConverter(typeof(LowercaseKeyDictionaryConverter))]
        public Dictionary<string, int>? SpkId { get; set; }

        /// <summary>
        /// For each built-in speaker, false or the dialect key in <see cref="CodecLanguageId"/>
        /// that replaces the language when it is Chinese or auto.
        /// </summary>
        [JsonPropertyName("spk_is_dialect")]
        [JsonConverter(typeof(LowercaseKeyObjectDictionaryConverter))]
        public Dictionary<string, object>? SpkIsDialect { get; set; }

        /// <summary>
        /// Attention head dimension.
        /// </summary>
        [JsonPropertyName("head_dim")]
        public int HeadDim { get; set; } = 128;

        /// <summary>
        /// Activation function name. Informational.
        /// </summary>
        [JsonPropertyName("hidden_act")]
        public string HiddenAct { get; set; } = "silu";

        /// <summary>
        /// Text hidden size for projection. 1024 for 0.6B model, 2048 for 1.7B model.
        /// </summary>
        [JsonPropertyName("hidden_size")]
        public int HiddenSize { get; set; } = 1024;

        /// <summary>
        /// Weight initializer range used in training. Informational.
        /// </summary>
        [JsonPropertyName("initializer_range")]
        public float InitializerRange { get; set; } = 0.02f;

        /// <summary>
        /// Intermediate (FFN) size. 3072 for 0.6B model, 6144 for 1.7B model.
        /// </summary>
        [JsonPropertyName("intermediate_size")]
        public int IntermediateSize { get; set; } = 3072;

        /// <summary>
        /// Maximum number of positions the talker supports.
        /// </summary>
        [JsonPropertyName("max_position_embeddings")]
        public int MaxPositionEmbeddings { get; set; } = 32768;

        /// <summary>
        /// Number of attention heads.
        /// </summary>
        [JsonPropertyName("num_attention_heads")]
        public int NumAttentionHeads { get; set; } = 16;

        /// <summary>
        /// Number of codebooks per audio frame.
        /// </summary>
        [JsonPropertyName("num_code_groups")]
        public int NumCodeGroups { get; set; } = 16;

        /// <summary>
        /// Number of transformer layers.
        /// </summary>
        [JsonPropertyName("num_hidden_layers")]
        public int NumHiddenLayers { get; set; } = 28;

        /// <summary>
        /// Number of key and value heads (grouped query attention).
        /// </summary>
        [JsonPropertyName("num_key_value_heads")]
        public int NumKeyValueHeads { get; set; } = 8;

        /// <summary>
        /// Position IDs per second of audio. Informational.
        /// </summary>
        [JsonPropertyName("position_id_per_seconds")]
        public int PositionIdPerSeconds { get; set; } = 13;

        /// <summary>
        /// Epsilon of the RMS norm layers.
        /// </summary>
        [JsonPropertyName("rms_norm_eps")]
        public float RmsNormEps { get; set; } = 1e-06f;

        /// <summary>
        /// Rotary embedding scaling settings.
        /// </summary>
        [JsonPropertyName("rope_scaling")]
        public RopeScalingConfig? RopeScaling { get; set; }

        /// <summary>
        /// Rotary embedding base frequency.
        /// </summary>
        [JsonPropertyName("rope_theta")]
        public int RopeTheta { get; set; } = 1000000;

        /// <summary>
        /// Sliding attention window size, or null when the model uses full attention.
        /// </summary>
        [JsonPropertyName("sliding_window")]
        public int? SlidingWindow { get; set; }

        /// <summary>
        /// Hidden size of the text embedding before projection.
        /// </summary>
        [JsonPropertyName("text_hidden_size")]
        public int TextHiddenSize { get; set; } = 2048;

        /// <summary>
        /// Size of the text vocabulary.
        /// </summary>
        [JsonPropertyName("text_vocab_size")]
        public int TextVocabSize { get; set; } = 151936;

        /// <summary>
        /// Whether the model uses a KV cache. Informational.
        /// </summary>
        [JsonPropertyName("use_cache")]
        public bool UseCache { get; set; } = true;

        /// <summary>
        /// Whether sliding window attention is on.
        /// </summary>
        [JsonPropertyName("use_sliding_window")]
        public bool UseSlidingWindow { get; set; } = false;

        /// <summary>
        /// Size of the codec vocabulary, including the special codec tokens.
        /// </summary>
        [JsonPropertyName("vocab_size")]
        public int VocabSize { get; set; } = 3072;

        /// <summary>
        /// Settings of the code predictor that generates codebooks 1 to 15 for each frame.
        /// </summary>
        [JsonPropertyName("code_predictor_config")]
        public CodePredictorConfig? CodePredictor { get; set; }

        /// <summary>
        /// Talker defaults for the 0.6B model.
        /// </summary>
        [JsonIgnore]
        public static TalkerConfig Talker0b6 => new() { HiddenSize = 1024, IntermediateSize = 3072 };

        /// <summary>
        /// Talker defaults for the 1.7B model.
        /// </summary>
        [JsonIgnore]
        public static TalkerConfig Talker1b7 => new() { HiddenSize = 2048, IntermediateSize = 6144 };
    }

    /// <summary>
    /// Rotary embedding scaling settings from config.json.
    /// </summary>
    public class RopeScalingConfig
    {
        /// <summary>
        /// Whether the multimodal rotary sections are interleaved.
        /// </summary>
        [JsonPropertyName("interleaved")]
        public bool Interleaved { get; set; } = true;

        /// <summary>
        /// Rotary dimensions assigned to each multimodal position axis.
        /// </summary>
        [JsonPropertyName("mrope_section")]
        public int[]? MropeSection { get; set; }

        /// <summary>
        /// Rotary embedding type.
        /// </summary>
        [JsonPropertyName("rope_type")]
        public string RopeType { get; set; } = "default";

        /// <summary>
        /// Rotary embedding type (older key).
        /// </summary>
        [JsonPropertyName("type")]
        public string Type { get; set; } = "default";
    }

    /// <summary>
    /// Settings of the code predictor, the small transformer that predicts the remaining codebooks
    /// of each frame from the first.
    /// </summary>
    public class CodePredictorConfig
    {
        /// <summary>
        /// Model type from config.json. Informational.
        /// </summary>
        [JsonPropertyName("model_type")]
        public string ModelType { get; set; } = "qwen3_tts_talker_code_predictor";

        /// <summary>
        /// Whether the attention projections have a bias. Informational for the ONNX graphs.
        /// </summary>
        [JsonPropertyName("attention_bias")]
        public bool AttentionBias { get; set; } = false;

        /// <summary>
        /// Attention dropout used in training. Informational.
        /// </summary>
        [JsonPropertyName("attention_dropout")]
        public float AttentionDropout { get; set; }

        /// <summary>
        /// Attention head dimension.
        /// </summary>
        [JsonPropertyName("head_dim")]
        public int HeadDim { get; set; } = 128;

        /// <summary>
        /// Activation function name. Informational.
        /// </summary>
        [JsonPropertyName("hidden_act")]
        public string HiddenAct { get; set; } = "silu";

        /// <summary>
        /// Hidden size of the code predictor.
        /// </summary>
        [JsonPropertyName("hidden_size")]
        public int HiddenSize { get; set; } = 1024;

        /// <summary>
        /// Weight initializer range used in training. Informational.
        /// </summary>
        [JsonPropertyName("initializer_range")]
        public float InitializerRange { get; set; } = 0.02f;

        /// <summary>
        /// Intermediate (FFN) size of the code predictor.
        /// </summary>
        [JsonPropertyName("intermediate_size")]
        public int IntermediateSize { get; set; } = 3072;

        /// <summary>
        /// Attention type of each layer. Informational.
        /// </summary>
        [JsonPropertyName("layer_types")]
        public string[]? LayerTypes { get; set; }

        /// <summary>
        /// Maximum number of positions the code predictor supports.
        /// </summary>
        [JsonPropertyName("max_position_embeddings")]
        public int MaxPositionEmbeddings { get; set; } = 65536;

        /// <summary>
        /// Number of layers that use sliding window attention when it is on. Informational.
        /// </summary>
        [JsonPropertyName("max_window_layers")]
        public int MaxWindowLayers { get; set; } = 28;

        /// <summary>
        /// Number of attention heads.
        /// </summary>
        [JsonPropertyName("num_attention_heads")]
        public int NumAttentionHeads { get; set; } = 16;

        /// <summary>
        /// Number of codebooks per audio frame.
        /// </summary>
        [JsonPropertyName("num_code_groups")]
        public int NumCodeGroups { get; set; } = 16;

        /// <summary>
        /// Number of transformer layers.
        /// </summary>
        [JsonPropertyName("num_hidden_layers")]
        public int NumHiddenLayers { get; set; } = 5;

        /// <summary>
        /// Number of key and value heads (grouped query attention).
        /// </summary>
        [JsonPropertyName("num_key_value_heads")]
        public int NumKeyValueHeads { get; set; } = 8;

        /// <summary>
        /// Epsilon of the RMS norm layers.
        /// </summary>
        [JsonPropertyName("rms_norm_eps")]
        public float RmsNormEps { get; set; } = 1e-06f;

        /// <summary>
        /// Rotary embedding scaling settings as read from config.json. Informational.
        /// </summary>
        [JsonPropertyName("rope_scaling")]
        public object? RopeScaling { get; set; }

        /// <summary>
        /// Rotary embedding base frequency.
        /// </summary>
        [JsonPropertyName("rope_theta")]
        public int RopeTheta { get; set; } = 1000000;

        /// <summary>
        /// Sliding attention window size, or null when the model uses full attention.
        /// </summary>
        [JsonPropertyName("sliding_window")]
        public int? SlidingWindow { get; set; }

        /// <summary>
        /// Whether the model uses a KV cache. Informational.
        /// </summary>
        [JsonPropertyName("use_cache")]
        public bool UseCache { get; set; } = true;

        /// <summary>
        /// Whether sliding window attention is on.
        /// </summary>
        [JsonPropertyName("use_sliding_window")]
        public bool UseSlidingWindow { get; set; } = false;

        /// <summary>
        /// Codebook size of the code predictor output.
        /// </summary>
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

        /// <summary>
        /// Speaker encoder defaults for the 0.6B model.
        /// </summary>
        public static SpeakerEncoderConfig SpeakerEncoder0b6 => new();
        /// <summary>
        /// Speaker encoder defaults for the 1.7B model.
        /// </summary>
        public static SpeakerEncoderConfig SpeakerEncoder1b7 => new() { EncoderDimension = 2048 };
    }

    /// <summary>
    /// Settings of the ONNX graphs, read from the config.json of a graph folder. Settings of the
    /// whole export are top-level entries. Each graph is listed in the "onnx" entry of the section
    /// of the component it runs: talker_config for the talker and the text and codec embeddings,
    /// talker_config.code_predictor_config for the code predictor and the residual embedding, and
    /// speaker_encoder_config for the speaker encoder. Generation needs every graph except the
    /// speaker encoder, which voice cloning also needs.
    /// </summary>
    public sealed record OnnxConfig
    {
        /// <summary>Value of <see cref="Format"/> that python_tools/Qwen3/export_qwen3.py writes.</summary>
        public const string FormatName = "neuralcodecs-qwen3-tts-onnx";

        /// <summary>Graph names, the keys of the "onnx" entries.</summary>
        public const string Talker = "talker", CodePredictor = "code_predictor", TextEmbed = "text_embed",
            CodecEmbed = "codec_embed", ResidualEmbed = "residual_embed", SpeakerEncoder = "speaker_encoder";

        private static readonly string[] RequiredGraphs = [Talker, CodePredictor, TextEmbed, CodecEmbed, ResidualEmbed];

        /// <summary>
        /// Name of the graph layout. Must be <see cref="FormatName"/>, since the inputs, outputs and
        /// KV cache handling of other Qwen3-TTS ONNX graphs differ.
        /// </summary>
        [JsonPropertyName("format")]
        public string? Format { get; init; }

        /// <summary>
        /// Graph layout version. Version 2 graphs have a batch dimension of up to <see cref="MaxBatch"/>.
        /// Version 1 graphs have a batch of 1.
        /// </summary>
        [JsonPropertyName("format_version")]
        public int FormatVersion { get; init; }

        /// <summary>Largest batch of the talker and code predictor. Version 1 files omit it, which means 1.</summary>
        [JsonPropertyName("max_batch")]
        public int MaxBatch { get; init; } = 1;

        /// <summary>The PyTorch checkpoint the graphs were made from.</summary>
        [JsonPropertyName("source")]
        public OnnxSourceConfig? Source { get; init; }

        /// <summary>Graphs of the talker section, with the code predictor section inside it.</summary>
        [JsonPropertyName("talker_config")]
        public OnnxTalkerSection? TalkerSection { get; init; }

        /// <summary>Graphs of the speaker encoder section.</summary>
        [JsonPropertyName("speaker_encoder_config")]
        public OnnxSection? SpeakerEncoderSection { get; init; }

        /// <summary>Largest KV capacity the rotary tables of the talker cover.</summary>
        [JsonIgnore]
        public int MaxPositions => Graph(Talker)?.MaxPositions ?? 0;

        /// <summary>
        /// Returns the settings of a graph from the section of its component, or null when that
        /// section does not list it.
        /// </summary>
        /// <param name="name">Graph name, such as <see cref="Talker"/>.</param>
        public OnnxGraphConfig? Graph(string name)
        {
            var section = name switch
            {
                Talker or TextEmbed or CodecEmbed => TalkerSection,
                CodePredictor or ResidualEmbed => TalkerSection?.CodePredictorSection,
                SpeakerEncoder => SpeakerEncoderSection,
                _ => null
            };
            return section?.Graphs?.GetValueOrDefault(name);
        }

        /// <summary>Checks that the settings describe graphs this library can run.</summary>
        /// <exception cref="ConfigurationException">A value is missing or out of range.</exception>
        public void Validate()
        {
            if (Format != FormatName)
                throw new ConfigurationException(
                    $"The Qwen3 graph format is '{Format}', but must be '{FormatName}'.", nameof(Format), Format);
            if (FormatVersion is not (1 or 2))
                throw new ConfigurationException(
                    $"Qwen3 graph format version {FormatVersion} is not supported. Versions 1 and 2 are.",
                    nameof(FormatVersion), FormatVersion.ToString());
            if (MaxBatch < 1 || (FormatVersion == 1 && MaxBatch != 1))
                throw new ConfigurationException(
                    $"The Qwen3 graph MaxBatch is {MaxBatch}, but must be 1 for format version 1 and positive for version 2.",
                    nameof(MaxBatch), MaxBatch.ToString());

            foreach (var name in RequiredGraphs)
            {
                if (Graph(name) is null)
                    throw new ConfigurationException(
                        $"The Qwen3 graph settings do not list the {name} graph. Configs that list their graphs in a " +
                        "top-level \"graphs\" entry are updated by python_tools/Qwen3/migrate_config.py.",
                        nameof(Graph), name);
            }
            foreach (var section in new OnnxSection?[] { TalkerSection, TalkerSection?.CodePredictorSection, SpeakerEncoderSection })
            {
                foreach (var (name, graph) in section?.Graphs ?? [])
                {
                    // Graphs are files of the settings' own folder, never paths that leave it.
                    if (string.IsNullOrWhiteSpace(graph?.Filename) || Path.GetFileName(graph.Filename) != graph.Filename)
                        throw new ConfigurationException(
                            $"The {name} graph must name a file in the folder of its {ConfigFileName}, but names '{graph?.Filename}'.",
                            nameof(OnnxGraphConfig.Filename), graph?.Filename);
                }
            }
            if (MaxPositions <= 0)
                throw new ConfigurationException(
                    "The talker graph must have a positive max_positions.",
                    nameof(OnnxGraphConfig.MaxPositions), Graph(Talker)!.MaxPositions?.ToString());
        }
    }

    /// <summary>The graphs a config section lists in its "onnx" entry.</summary>
    public record OnnxSection
    {
        /// <summary>The graphs by name, such as <see cref="OnnxConfig.SpeakerEncoder"/>.</summary>
        [JsonPropertyName("onnx")]
        public Dictionary<string, OnnxGraphConfig>? Graphs { get; init; }
    }

    /// <summary>The graphs of the talker section and of the code predictor section inside it.</summary>
    public sealed record OnnxTalkerSection : OnnxSection
    {
        /// <summary>Graphs of the code predictor section.</summary>
        [JsonPropertyName("code_predictor_config")]
        public OnnxSection? CodePredictorSection { get; init; }
    }

    /// <summary>The PyTorch checkpoint ONNX graphs were made from.</summary>
    public sealed record OnnxSourceConfig
    {
        /// <summary>Folder name of the checkpoint.</summary>
        [JsonPropertyName("checkpoint")]
        public string? Checkpoint { get; init; }

        /// <summary>Model type: base, custom_voice or voice_design.</summary>
        [JsonPropertyName("tts_model_type")]
        public string? TtsModelType { get; init; }

        /// <summary>Model size: 0b6 or 1b7.</summary>
        [JsonPropertyName("tts_model_size")]
        public string? TtsModelSize { get; init; }
    }

    /// <summary>One ONNX graph.</summary>
    public sealed record OnnxGraphConfig
    {
        /// <summary>File name of the graph, in the folder of its config.json.</summary>
        [JsonPropertyName("filename")]
        public string? Filename { get; init; }

        /// <summary>
        /// Largest KV cache capacity the talker's rotary tables cover. Set for the talker graph only.
        /// </summary>
        [JsonPropertyName("max_positions")]
        public int? MaxPositions { get; init; }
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