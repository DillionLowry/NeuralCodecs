using System.Text.Json;
using System.Text.Json.Serialization;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Configuration for Qwen3-TTS: the model settings (token ids, codec tokens, languages, speakers,
/// layer sizes) and the settings of its ONNX models. Qwen3-TTS is an autoregressive
/// text-to-speech model with a 12.5 Hz audio tokenizer (16 codebooks) and a transformer talker.
/// </summary>
/// <remarks>
/// The config.json of a model folder, written by python_tools/Qwen3/export_qwen3.py, holds both.
/// Its export settings, such as <see cref="MaxBatch"/>, sit next to the model settings. The config.json of a PyTorch checkpoint
/// holds only the model settings. Use <see cref="Load(string)"/> for one folder, or
/// <see cref="Load(string, string)"/> to take the model settings from another folder.
/// </remarks>
public class Qwen3TTSConfig
{
    /// <summary>File name of the config in a model folder and in a PyTorch checkpoint.</summary>
    public const string ConfigFileName = "config.json";

    /// <summary>Model file names in a model folder.</summary>
    public const string TalkerFile = "talker.onnx", CodePredictorFile = "code_predictor.onnx",
        TextEmbedFile = "text_embed.onnx", CodecEmbedFile = "codec_embed.onnx",
        ResidualEmbedFile = "residual_embed.onnx", SpeakerEncoderFile = "speaker_encoder.onnx";

    private static readonly JsonSerializerOptions _jsonOptions = new()
    {
        PropertyNameCaseInsensitive = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.Never,
        NumberHandling = JsonNumberHandling.AllowReadingFromString,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true
    };

    /// <summary>
    /// Directory the model settings were read from.
    /// </summary>
    [JsonIgnore]
    public string? ModelPath { get; private set; }

    /// <summary>
    /// Model folder that holds the ONNX models.
    /// </summary>
    [JsonIgnore]
    public string? OnnxPath { get; private set; }

    /// <summary>
    /// Largest batch the talker and code predictor were exported for. Exports whose models have a
    /// batch of 1 omit it, which means 1.
    /// </summary>
    [JsonPropertyName("max_batch")]
    [JsonInclude]
    public int MaxBatch { get; private set; } = 1;

    #region config.json

    /// <summary>
    /// Model class names from config.json. Informational.
    /// </summary>
    [JsonPropertyName("architectures")]
    [JsonConverter(typeof(ReadOnlyListConverter<string>))]
    public IReadOnlyList<string>? Architectures { get; init; }

    /// <summary>
    /// Model type from config.json. Informational.
    /// </summary>
    [JsonPropertyName("model_type")]
    public string ModelType { get; init; } = "qwen3_tts";

    /// <summary>
    /// Audio tokenizer type from config.json. Informational.
    /// </summary>
    [JsonPropertyName("tokenizer_type")]
    public string TokenizerType { get; init; } = "qwen3_tts_tokenizer_12hz";

    /// <summary>
    /// Model size variant (e.g., "0b6", "1b7").
    /// </summary>
    [JsonPropertyName("tts_model_size")]
    public string TtsModelSize { get; init; } = "0b6";

    /// <summary>
    /// Checkpoint variant: "base" (voice cloning), "custom_voice" (built-in speakers) or
    /// "voice_design" (voice from an instruction). Generation rejects options the variant does not
    /// support.
    /// </summary>
    [JsonPropertyName("tts_model_type")]
    public string TtsModelType { get; init; } = "base";

    /// <summary>
    /// Token ID for "assistant" role token.
    /// </summary>
    [JsonPropertyName("assistant_token_id")]
    public int AssistantTokenId { get; init; } = 77091;

    /// <summary>
    /// Token ID for &lt;|im_start|&gt; marker.
    /// </summary>
    [JsonPropertyName("im_start_token_id")]
    public int ImStartTokenId { get; init; } = 151644;

    /// <summary>
    /// Token ID for &lt;|im_end|&gt; marker.
    /// </summary>
    [JsonPropertyName("im_end_token_id")]
    public int ImEndTokenId { get; init; } = 151645;

    /// <summary>
    /// Token ID for TTS beginning-of-sequence marker.
    /// </summary>
    [JsonPropertyName("tts_bos_token_id")]
    public int TtsBosTokenId { get; init; } = 151672;

    /// <summary>
    /// Token ID for TTS end-of-sequence marker.
    /// </summary>
    [JsonPropertyName("tts_eos_token_id")]
    public int TtsEosTokenId { get; init; } = 151673;

    /// <summary>
    /// Token ID for TTS padding.
    /// </summary>
    [JsonPropertyName("tts_pad_token_id")]
    public int TtsPadTokenId { get; init; } = 151671;

    /// <summary>
    /// Transformers version that wrote config.json. Informational.
    /// </summary>
    [JsonPropertyName("transformers_version")]
    public string? TransformersVersion { get; init; }

    /// <summary>
    /// Speaker encoder configuration. Null for CustomVoice and VoiceDesign models, which have no
    /// speaker encoder.
    /// </summary>
    [JsonPropertyName("speaker_encoder_config")]
    public SpeakerEncoderConfig? SpeakerEncoder { get; init; }

    /// <summary>
    /// Talker (decoder) configuration.
    /// </summary>
    [JsonPropertyName("talker_config")]
    public TalkerConfig Talker { get; init; } = new();

    [JsonPropertyName("embedding_config")]
    public EmbeddingConfig Embedding { get; init; } = new();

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


    public class EmbeddingConfig
    {
        [JsonPropertyName("codec_embedding")]
        public string CodecEmbedding { get; init; } = "codec_embed.onnx";

        [JsonPropertyName("residual_embedding")]
        public string ResidualEmbedding { get; init; } = "residual_embed.onnx";

        [JsonPropertyName("text_embedding")]
        public string TextEmbedding { get; init; } = "text_embed.onnx";
    }

    #endregion config.json

    #region Computed Properties

    /// <summary>
    /// Whether this is the 0.6B model variant.
    /// </summary>
    [JsonIgnore]
    public bool Is06BModel => TtsModelSize == "0b6";

    #endregion Computed Properties

    /// <summary>
    /// Reads the config.json of a model folder, which holds the ONNX models.
    /// </summary>
    /// <param name="modelDirectory">Model folder containing config.json and the talker model.</param>
    /// <returns>
    /// The configuration, with <see cref="ModelPath"/> and <see cref="OnnxPath"/> set to <paramref name="modelDirectory"/>.
    /// </returns>
    /// <exception cref="FileNotFoundException">config.json does not exist.</exception>
    /// <exception cref="InvalidOperationException">config.json could not be read.</exception>
    /// <exception cref="ConfigurationException">The folder has no talker model, such as a PyTorch checkpoint.</exception>
    public static Qwen3TTSConfig Load(string modelDirectory)
    {
        var config = ReadConfigJson(modelDirectory);
        if (!IsModelFolder(modelDirectory))
        {
            throw new ConfigurationException($"{modelDirectory} does not contain the ONNX models. " +
                "Use Load(string, string) to read the ONNX models from another folder.");
        }
        return config;
    }

    /// <summary>
    /// Reads the model settings from the config.json of <paramref name="modelDirectory"/> and the
    /// export settings from the config.json of <paramref name="onnxDirectory"/>, and checks that the
    /// models were made from the model the first describes.
    /// </summary>
    /// <param name="modelDirectory">Directory containing config.json, such as a PyTorch checkpoint.</param>
    /// <param name="onnxDirectory">Model folder, with the ONNX models and their config.json.</param>
    /// <exception cref="FileNotFoundException">
    /// A config.json does not exist, or <paramref name="onnxDirectory"/> has no talker model.
    /// </exception>
    /// <exception cref="InvalidOperationException">config.json could not be read.</exception>
    /// <exception cref="ConfigurationException">
    /// The export settings are invalid or describe models of another model type or size.
    /// </exception>
    public static Qwen3TTSConfig Load(string modelDirectory, string onnxDirectory)
    {
        var config = ReadConfigJson(modelDirectory, onnxDirectory);
        if (!IsModelFolder(onnxDirectory))
        {
            var talker = Path.Combine(onnxDirectory, TalkerFile);
            throw new FileNotFoundException($"{talker} does not exist. Export the model with python_tools/Qwen3/export_qwen3.py.", talker);
        }

        var export = ReadConfigJson(onnxDirectory);
        // Models of one model type or size do not match the token ids and sizes of another.
        if (export.TtsModelType != config.TtsModelType || export.TtsModelSize != config.TtsModelSize)
        {
            throw new ConfigurationException(
                $"The models in {onnxDirectory} were made from a {export.TtsModelSize} {export.TtsModelType} model, " +
                $"but {Path.Combine(modelDirectory, ConfigFileName)} describes a {config.TtsModelSize} {config.TtsModelType} model.",
                nameof(TtsModelType), export.TtsModelType);
        }

        // The batch limit belongs to the export, not to the checkpoint.
        config.MaxBatch = export.MaxBatch;
        return config;
    }

    /// <summary>
    /// Reads the model settings of a model folder or a PyTorch checkpoint without checking for the
    /// ONNX models.
    /// </summary>
    /// <param name="modelDirectory">Directory containing config.json.</param>
    /// <exception cref="FileNotFoundException">config.json does not exist.</exception>
    /// <exception cref="InvalidOperationException">config.json could not be read.</exception>
    internal static Qwen3TTSConfig ReadModelSettings(string modelDirectory) => ReadConfigJson(modelDirectory);

    /// <summary>
    /// Returns whether <paramref name="directory"/> is a model folder, which holds the talker model.
    /// </summary>
    public static bool IsModelFolder(string directory) =>
        File.Exists(Path.Combine(directory, TalkerFile));

    private static Qwen3TTSConfig ReadConfigJson(string modelDirectory) => ReadConfigJson(modelDirectory, modelDirectory);

    private static Qwen3TTSConfig ReadConfigJson(string modelDirectory, string onnxDirectory)
    {
        var configPath = Path.Combine(modelDirectory, ConfigFileName);
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"config.json not found: {configPath}", configPath);

        var config = JsonSerializer.Deserialize<Qwen3TTSConfig>(File.ReadAllText(configPath), _jsonOptions)
            ?? throw new InvalidOperationException($"Failed to deserialize {configPath}");

        config.ModelPath = modelDirectory;
        config.OnnxPath = onnxDirectory;
        return config;
    }

    /// <summary>
    /// Returns the path of a model in the model folder, or null when no model folder was read or the
    /// file is missing.
    /// </summary>
    /// <param name="fileName">Model file name, such as <see cref="TalkerFile"/>.</param>
    internal string? GetModelPath(string fileName)
    {
        if (OnnxPath is null)
            return null;
        var path = Path.Combine(OnnxPath, fileName);
        return File.Exists(path) ? path : null;
    }

    /// <summary>Returns the path of a model the model needs.</summary>
    /// <param name="fileName">Model file name, such as <see cref="TalkerFile"/>.</param>
    /// <exception cref="LoadException">No model folder was read, or the file is missing.</exception>
    internal string RequireModel(string fileName) =>
        GetModelPath(fileName) ?? throw new LoadException(
            OnnxPath is null
                ? $"No model folder was read, so {fileName} cannot be found."
                : $"{fileName} is missing from {OnnxPath}.",
            "Qwen3TTS", OnnxPath);

    /// <summary>
    /// Configuration for the Talker (decoder) model. Specifies codec tokens, language mappings,
    /// speaker IDs, and model architecture parameters.
    /// </summary>
    public class TalkerConfig
    {
        /// <summary>
        /// Whether the attention projections have a bias.
        /// </summary>
        [JsonPropertyName("attention_bias")]
        public bool AttentionBias { get; init; } = false;

        /// <summary>
        /// Attention dropout used in training. Informational.
        /// </summary>
        [JsonPropertyName("attention_dropout")]
        public float AttentionDropout { get; init; }

        /// <summary>
        /// Codec token that starts the audio codes, after the codec prefix.
        /// </summary>
        [JsonPropertyName("codec_bos_id")]
        public int CodecBosId { get; init; } = 2149;

        /// <summary>
        /// Codec token that ends generation.
        /// </summary>
        [JsonPropertyName("codec_eos_token_id")]
        public int CodecEosTokenId { get; init; } = 2150;

        /// <summary>
        /// First codec prefix token when a language is set.
        /// </summary>
        [JsonPropertyName("codec_think_id")]
        public int CodecThinkId { get; init; } = 2154;

        /// <summary>
        /// First codec prefix token when the language is "auto".
        /// </summary>
        [JsonPropertyName("codec_nothink_id")]
        public int CodecNothinkId { get; init; } = 2155;

        /// <summary>
        /// Codec padding token. It also precedes <see cref="CodecBosId"/> in the prompt.
        /// </summary>
        [JsonPropertyName("codec_pad_id")]
        public int CodecPadId { get; init; } = 2148;

        /// <summary>
        /// Codec token that opens the language section of the codec prefix.
        /// </summary>
        [JsonPropertyName("codec_think_bos_id")]
        public int CodecThinkBosId { get; init; } = 2156;

        /// <summary>
        /// Codec token that closes the language section of the codec prefix.
        /// </summary>
        [JsonPropertyName("codec_think_eos_id")]
        public int CodecThinkEosId { get; init; } = 2157;

        /// <summary>
        /// Codec token for each language name, with lowercase keys. Dialect names are also keys.
        /// </summary>
        [JsonPropertyName("codec_language_id")]
        [JsonConverter(typeof(LowercaseKeyDictionaryConverter))]
        public IReadOnlyDictionary<string, int>? CodecLanguageId { get; init; } = new Dictionary<string, int>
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
        }.AsReadOnly();

        /// <summary>
        /// Codec token for each built-in speaker of a CustomVoice model, with lowercase keys. Null
        /// for other variants.
        /// </summary>
        [JsonPropertyName("spk_id")]
        [JsonConverter(typeof(LowercaseKeyDictionaryConverter))]
        public IReadOnlyDictionary<string, int>? SpkId { get; init; }

        /// <summary>
        /// For each built-in speaker, false or the dialect key in <see cref="CodecLanguageId"/>
        /// that replaces the language when it is Chinese or auto.
        /// </summary>
        [JsonPropertyName("spk_is_dialect")]
        [JsonConverter(typeof(LowercaseKeyObjectDictionaryConverter))]
        public IReadOnlyDictionary<string, object>? SpkIsDialect { get; init; }

        /// <summary>
        /// Attention head dimension.
        /// </summary>
        [JsonPropertyName("head_dim")]
        public int HeadDim { get; init; } = 128;

        /// <summary>
        /// Activation function name. Informational.
        /// </summary>
        [JsonPropertyName("hidden_act")]
        public string HiddenAct { get; init; } = "silu";

        /// <summary>
        /// Text hidden size for projection. 1024 for 0.6B model, 2048 for 1.7B model.
        /// </summary>
        [JsonPropertyName("hidden_size")]
        public int HiddenSize { get; init; } = 1024;

        /// <summary>
        /// Weight initializer range used in training. Informational.
        /// </summary>
        [JsonPropertyName("initializer_range")]
        public float InitializerRange { get; init; } = 0.02f;

        /// <summary>
        /// Intermediate (FFN) size. 3072 for 0.6B model, 6144 for 1.7B model.
        /// </summary>
        [JsonPropertyName("intermediate_size")]
        public int IntermediateSize { get; init; } = 3072;

        /// <summary>
        /// Maximum number of positions the talker supports.
        /// </summary>
        [JsonPropertyName("max_position_embeddings")]
        public int MaxPositionEmbeddings { get; init; } = 32768;

        /// <summary>
        /// Number of attention heads.
        /// </summary>
        [JsonPropertyName("num_attention_heads")]
        public int NumAttentionHeads { get; init; } = 16;

        /// <summary>
        /// Number of codebooks per audio frame.
        /// </summary>
        [JsonPropertyName("num_code_groups")]
        public int NumCodeGroups { get; init; } = 16;

        /// <summary>
        /// Number of transformer layers.
        /// </summary>
        [JsonPropertyName("num_hidden_layers")]
        public int NumHiddenLayers { get; init; } = 28;

        /// <summary>
        /// Number of key and value heads (grouped query attention).
        /// </summary>
        [JsonPropertyName("num_key_value_heads")]
        public int NumKeyValueHeads { get; init; } = 8;

        /// <summary>
        /// Position IDs per second of audio. Informational.
        /// </summary>
        [JsonPropertyName("position_id_per_seconds")]
        public int PositionIdPerSeconds { get; init; } = 13;

        /// <summary>
        /// Epsilon of the RMS norm layers.
        /// </summary>
        [JsonPropertyName("rms_norm_eps")]
        public float RmsNormEps { get; init; } = 1e-06f;

        /// <summary>
        /// Rotary embedding scaling settings.
        /// </summary>
        [JsonPropertyName("rope_scaling")]
        public RopeScalingConfig? RopeScaling { get; init; }

        /// <summary>
        /// Rotary embedding base frequency.
        /// </summary>
        [JsonPropertyName("rope_theta")]
        public int RopeTheta { get; init; } = 1000000;

        /// <summary>
        /// Sliding attention window size, or null when the model uses full attention.
        /// </summary>
        [JsonPropertyName("sliding_window")]
        public int? SlidingWindow { get; init; }

        /// <summary>
        /// Hidden size of the text embedding before projection.
        /// </summary>
        [JsonPropertyName("text_hidden_size")]
        public int TextHiddenSize { get; init; } = 2048;

        /// <summary>
        /// Size of the text vocabulary.
        /// </summary>
        [JsonPropertyName("text_vocab_size")]
        public int TextVocabSize { get; init; } = 151936;

        /// <summary>
        /// Whether the model uses a KV cache. Informational.
        /// </summary>
        [JsonPropertyName("use_cache")]
        public bool UseCache { get; init; } = true;

        /// <summary>
        /// Whether sliding window attention is on.
        /// </summary>
        [JsonPropertyName("use_sliding_window")]
        public bool UseSlidingWindow { get; init; } = false;

        /// <summary>
        /// Size of the codec vocabulary, including the special codec tokens.
        /// </summary>
        [JsonPropertyName("vocab_size")]
        public int VocabSize { get; init; } = 3072;

        /// <summary>
        /// Filename of the ONNX Talker model.
        /// </summary>
        [JsonPropertyName("filename")]
        public string Filename { get; init; } = "talker.onnx";

        /// <summary>
        /// Settings of the code predictor that generates codebooks 1 to 15 for each frame.
        /// </summary>
        [JsonPropertyName("code_predictor_config")]
        public CodePredictorConfig? CodePredictor { get; init; }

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
        public bool Interleaved { get; init; } = true;

        /// <summary>
        /// Rotary dimensions assigned to each multimodal position axis.
        /// </summary>
        [JsonPropertyName("mrope_section")]
        [JsonConverter(typeof(ReadOnlyListConverter<int>))]
        public IReadOnlyList<int>? MropeSection { get; init; }

        /// <summary>
        /// Rotary embedding type.
        /// </summary>
        [JsonPropertyName("rope_type")]
        public string RopeType { get; init; } = "default";

        /// <summary>
        /// Rotary embedding type (older key).
        /// </summary>
        [JsonPropertyName("type")]
        public string Type { get; init; } = "default";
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
        public string ModelType { get; init; } = "qwen3_tts_talker_code_predictor";

        /// <summary>
        /// Filename of the ONNX code predictor model.
        /// </summary>
        [JsonPropertyName("filename")]
        public string Filename { get; init; } = "code_predictor.onnx";

        /// <summary>
        /// Whether the attention projections have a bias.
        /// </summary>
        [JsonPropertyName("attention_bias")]
        public bool AttentionBias { get; init; } = false;

        /// <summary>
        /// Attention dropout used in training. Informational.
        /// </summary>
        [JsonPropertyName("attention_dropout")]
        public float AttentionDropout { get; init; }

        /// <summary>
        /// Attention head dimension.
        /// </summary>
        [JsonPropertyName("head_dim")]
        public int HeadDim { get; init; } = 128;

        /// <summary>
        /// Activation function name. Informational.
        /// </summary>
        [JsonPropertyName("hidden_act")]
        public string HiddenAct { get; init; } = "silu";

        /// <summary>
        /// Hidden size of the code predictor.
        /// </summary>
        [JsonPropertyName("hidden_size")]
        public int HiddenSize { get; init; } = 1024;

        /// <summary>
        /// Weight initializer range used in training. Informational.
        /// </summary>
        [JsonPropertyName("initializer_range")]
        public float InitializerRange { get; init; } = 0.02f;

        /// <summary>
        /// Intermediate (FFN) size of the code predictor.
        /// </summary>
        [JsonPropertyName("intermediate_size")]
        public int IntermediateSize { get; init; } = 3072;

        /// <summary>
        /// Attention type of each layer. Informational.
        /// </summary>
        [JsonPropertyName("layer_types")]
        [JsonConverter(typeof(ReadOnlyListConverter<string>))]
        public IReadOnlyList<string>? LayerTypes { get; init; }

        /// <summary>
        /// Maximum number of positions the code predictor supports.
        /// </summary>
        [JsonPropertyName("max_position_embeddings")]
        public int MaxPositionEmbeddings { get; init; } = 65536;

        /// <summary>
        /// Number of layers that use sliding window attention when it is on. Informational.
        /// </summary>
        [JsonPropertyName("max_window_layers")]
        public int MaxWindowLayers { get; init; } = 28;

        /// <summary>
        /// Number of attention heads.
        /// </summary>
        [JsonPropertyName("num_attention_heads")]
        public int NumAttentionHeads { get; init; } = 16;

        /// <summary>
        /// Number of codebooks per audio frame.
        /// </summary>
        [JsonPropertyName("num_code_groups")]
        public int NumCodeGroups { get; init; } = 16;

        /// <summary>
        /// Number of transformer layers.
        /// </summary>
        [JsonPropertyName("num_hidden_layers")]
        public int NumHiddenLayers { get; init; } = 5;

        /// <summary>
        /// Number of key and value heads (grouped query attention).
        /// </summary>
        [JsonPropertyName("num_key_value_heads")]
        public int NumKeyValueHeads { get; init; } = 8;

        /// <summary>
        /// Epsilon of the RMS norm layers.
        /// </summary>
        [JsonPropertyName("rms_norm_eps")]
        public float RmsNormEps { get; init; } = 1e-06f;

        /// <summary>
        /// Rotary embedding scaling settings as read from config.json. Informational.
        /// </summary>
        [JsonPropertyName("rope_scaling")]
        public object? RopeScaling { get; init; }

        /// <summary>
        /// Rotary embedding base frequency.
        /// </summary>
        [JsonPropertyName("rope_theta")]
        public int RopeTheta { get; init; } = 1000000;

        /// <summary>
        /// Sliding attention window size, or null when the model uses full attention.
        /// </summary>
        [JsonPropertyName("sliding_window")]
        public int? SlidingWindow { get; init; }

        /// <summary>
        /// Whether the model uses a KV cache. Informational.
        /// </summary>
        [JsonPropertyName("use_cache")]
        public bool UseCache { get; init; } = true;

        /// <summary>
        /// Whether sliding window attention is on.
        /// </summary>
        [JsonPropertyName("use_sliding_window")]
        public bool UseSlidingWindow { get; init; } = false;

        /// <summary>
        /// Codebook size of the code predictor output.
        /// </summary>
        [JsonPropertyName("vocab_size")]
        public int VocabSize { get; init; } = 2048;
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
        public int EncoderDimension { get; init; } = 1024;

        /// <summary>
        /// Audio sample rate for speaker encoder (24000 Hz).
        /// </summary>
        [JsonPropertyName("sample_rate")]
        public int SampleRate { get; init; } = 24000;

        /// <summary>
        /// Filename of the ONNX speaker encoder model.
        /// </summary>
        [JsonPropertyName("filename")]
        public string Filename { get; init; } = "speaker_encoder.onnx";

        /// <summary>
        /// FFT size for mel spectrogram.
        /// </summary>
        [JsonIgnore]
        public int NFft { get; init; } = 1024;

        /// <summary>
        /// Hop length for mel spectrogram.
        /// </summary>
        [JsonIgnore]
        public int HopSize { get; init; } = 256;

        /// <summary>
        /// Window size for mel spectrogram.
        /// </summary>
        [JsonIgnore]
        public int WinSize { get; init; } = 1024;

        /// <summary>
        /// Number of mel filterbank channels.
        /// </summary>
        [JsonIgnore]
        public int NumMels { get; init; } = 128;

        /// <summary>
        /// Minimum frequency for mel spectrogram.
        /// </summary>
        [JsonIgnore]
        public float FMin { get; init; } = 0.0f;

        /// <summary>
        /// Maximum frequency for mel spectrogram.
        /// </summary>
        [JsonIgnore]
        public float FMax { get; init; } = 12000.0f;

        /// <summary>
        /// Speaker encoder defaults for the 0.6B model.
        /// </summary>
        public static SpeakerEncoderConfig SpeakerEncoder0b6 => new();
        /// <summary>
        /// Speaker encoder defaults for the 1.7B model.
        /// </summary>
        public static SpeakerEncoderConfig SpeakerEncoder1b7 => new() { EncoderDimension = 2048 };
    }

}

/// <summary>
/// Reads a dictionary with lowercase keys into a read-only dictionary.
/// </summary>
internal class LowercaseKeyDictionaryConverter : JsonConverter<IReadOnlyDictionary<string, int>>
{
    public override IReadOnlyDictionary<string, int>? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null)
            return null;

        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected start of object");

        var dictionary = new Dictionary<string, int>();

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndObject)
                return dictionary.AsReadOnly();

            if (reader.TokenType != JsonTokenType.PropertyName)
                throw new JsonException("Expected property name");

            var key = reader.GetString()?.ToLowerInvariant() ?? string.Empty;

            reader.Read();
            var value = reader.GetInt32();

            dictionary[key] = value;
        }

        throw new JsonException("Unexpected end of JSON");
    }

    public override void Write(Utf8JsonWriter writer, IReadOnlyDictionary<string, int> value, JsonSerializerOptions options)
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
/// Reads a dictionary with lowercase keys and string, number or boolean values into a read-only dictionary.
/// </summary>
internal class LowercaseKeyObjectDictionaryConverter : JsonConverter<IReadOnlyDictionary<string, object>>
{
    public override IReadOnlyDictionary<string, object>? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        if (reader.TokenType == JsonTokenType.Null)
            return null;

        if (reader.TokenType != JsonTokenType.StartObject)
            throw new JsonException("Expected start of object");

        var dictionary = new Dictionary<string, object>();

        while (reader.Read())
        {
            if (reader.TokenType == JsonTokenType.EndObject)
                return dictionary.AsReadOnly();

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

    public override void Write(Utf8JsonWriter writer, IReadOnlyDictionary<string, object> value, JsonSerializerOptions options)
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

/// <summary>
/// Reads a JSON array into a read-only list.
/// </summary>
internal class ReadOnlyListConverter<T> : JsonConverter<IReadOnlyList<T>>
{
    public override IReadOnlyList<T>? Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options) =>
        JsonSerializer.Deserialize<List<T>>(ref reader, options)?.AsReadOnly();

    public override void Write(Utf8JsonWriter writer, IReadOnlyList<T> value, JsonSerializerOptions options) =>
        JsonSerializer.Serialize(writer, value.ToArray(), options);
}
