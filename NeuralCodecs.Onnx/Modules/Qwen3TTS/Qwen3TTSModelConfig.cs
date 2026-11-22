using NeuralCodecs.Onnx.Models.Qwen3;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Modules.Qwen3TTS;

/// <summary>
/// Main model configuration for Qwen3-TTS.
/// Ported from Qwen3-TTS-ONNX-Rust/src/model_config.rs.
/// </summary>
public class Qwen3TTSModelConfig
{
    /// <summary>Model type identifier (e.g., "qwen3-tts")</summary>
    [JsonPropertyName("tts_model_type")]
    public string TtsModelType { get; set; } = "";

    /// <summary>Model size identifier (e.g., "0.6B", "1.7B")</summary>
    [JsonPropertyName("tts_model_size")]
    public string TtsModelSize { get; set; } = "";

    /// <summary>Tokenizer type (e.g., "12hz")</summary>
    [JsonPropertyName("tokenizer_type")]
    public string TokenizerType { get; set; } = "";

    /// <summary>TTS beginning-of-sequence token ID</summary>
    [JsonPropertyName("tts_bos_token_id")]
    public long TtsBosTokenId { get; set; }

    /// <summary>TTS end-of-sequence token ID</summary>
    [JsonPropertyName("tts_eos_token_id")]
    public long TtsEosTokenId { get; set; }

    /// <summary>TTS padding token ID</summary>
    [JsonPropertyName("tts_pad_token_id")]
    public long TtsPadTokenId { get; set; }

    /// <summary>Assistant role token ID</summary>
    [JsonPropertyName("assistant_token_id")]
    public long? AssistantTokenId { get; set; }

    /// <summary>Instruction start token ID</summary>
    [JsonPropertyName("im_start_token_id")]
    public long? ImStartTokenId { get; set; }

    /// <summary>Instruction end token ID</summary>
    [JsonPropertyName("im_end_token_id")]
    public long? ImEndTokenId { get; set; }

    /// <summary>Talker (decoder) configuration</summary>
    [JsonPropertyName("talker_config")]
    public TalkerConfig Talker { get; set; } = new();

    /// <summary>Speaker encoder configuration</summary>
    [JsonPropertyName("speaker_encoder_config")]
    public Qwen3TTSSpeakerEncoderConfig SpeakerEncoder { get; set; } = new();

    /// <summary>
    /// Loads configuration from a JSON file.
    /// </summary>
    public static Qwen3TTSModelConfig Load(string configPath)
    {
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"Config file not found: {configPath}");

        var json = File.ReadAllText(configPath);
        return JsonSerializer.Deserialize<Qwen3TTSModelConfig>(json, new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        }) ?? new Qwen3TTSModelConfig();
    }

    /// <summary>
    /// Loads configuration from a model directory.
    /// </summary>
    public static Qwen3TTSModelConfig FromDirectory(string modelDirectory)
    {
        var configPath = Path.Combine(modelDirectory, "config.json");
        return Load(configPath);
    }
}

///// <summary>
///// Talker (autoregressive decoder) configuration.
///// </summary>
//public class Qwen3TTSTalkerConfig
//{
//    /// <summary>Hidden dimension size (default: 2048)</summary>
//    [JsonPropertyName("hidden_size")]
//    public int HiddenSize { get; set; } = 2048;

//    /// <summary>Codec beginning-of-sequence ID</summary>
//    [JsonPropertyName("codec_bos_id")]
//    public long CodecBosId { get; set; }

//    /// <summary>Codec end-of-sequence token ID</summary>
//    [JsonPropertyName("codec_eos_token_id")]
//    public long CodecEosTokenId { get; set; }

//    /// <summary>Codec padding ID</summary>
//    [JsonPropertyName("codec_pad_id")]
//    public long CodecPadId { get; set; }

//    /// <summary>Codec think token ID</summary>
//    [JsonPropertyName("codec_think_id")]
//    public long CodecThinkId { get; set; }

//    /// <summary>Codec no-think token ID</summary>
//    [JsonPropertyName("codec_nothink_id")]
//    public long CodecNothinkId { get; set; }

//    /// <summary>Codec think beginning-of-sequence ID</summary>
//    [JsonPropertyName("codec_think_bos_id")]
//    public long CodecThinkBosId { get; set; }

//    /// <summary>Codec think end-of-sequence ID</summary>
//    [JsonPropertyName("codec_think_eos_id")]
//    public long CodecThinkEosId { get; set; }

//    /// <summary>Number of codec codebook groups (default: 16 for 12Hz tokenizer)</summary>
//    [JsonPropertyName("num_code_groups")]
//    public int NumCodeGroups { get; set; } = 16;

//    /// <summary>Number of hidden layers</summary>
//    [JsonPropertyName("num_hidden_layers")]
//    public int NumHiddenLayers { get; set; } = 28;

//    /// <summary>Total vocabulary size</summary>
//    [JsonPropertyName("vocab_size")]
//    public long VocabSize { get; set; }

//    /// <summary>Text vocabulary size</summary>
//    [JsonPropertyName("text_vocab_size")]
//    public int TextVocabSize { get; set; }

//    /// <summary>Text hidden dimension size</summary>
//    [JsonPropertyName("text_hidden_size")]
//    public int TextHiddenSize { get; set; } = 2048;

//    /// <summary>Language ID mapping (language code -> token ID)</summary>
//    [JsonPropertyName("codec_language_id")]
//    public Dictionary<string, long> CodecLanguageId { get; set; } = new();

//    /// <summary>Speaker ID mapping (speaker name -> token ID)</summary>
//    [JsonPropertyName("spk_id")]
//    public Dictionary<string, long> SpkId { get; set; } = new();

//    /// <summary>Speaker dialect flags</summary>
//    [JsonPropertyName("spk_is_dialect")]
//    public Dictionary<string, object> SpkIsDialect { get; set; } = new();
//}

/// <summary>
/// Speaker encoder configuration for mel spectrogram processing.
/// </summary>
public class Qwen3TTSSpeakerEncoderConfig
{
    /// <summary>Audio sample rate (default: 24000)</summary>
    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; } = 24000;

    /// <summary>FFT size (default: 1024)</summary>
    [JsonPropertyName("n_fft")]
    public int NFft { get; set; } = 1024;

    /// <summary>Hop size in samples (default: 256)</summary>
    [JsonPropertyName("hop_size")]
    public int HopSize { get; set; } = 256;

    /// <summary>Window size in samples (default: 1024)</summary>
    [JsonPropertyName("win_size")]
    public int WinSize { get; set; } = 1024;

    /// <summary>Number of mel frequency bins (default: 128)</summary>
    [JsonPropertyName("num_mels")]
    public int NumMels { get; set; } = 128;

    /// <summary>Minimum frequency in Hz (default: 0.0)</summary>
    [JsonPropertyName("fmin")]
    public float Fmin { get; set; } = 0.0f;

    /// <summary>Maximum frequency in Hz (default: 12000.0)</summary>
    [JsonPropertyName("fmax")]
    public float Fmax { get; set; } = 12000.0f;

    /// <summary>Mel dimension for encoder input (default: 128)</summary>
    [JsonPropertyName("mel_dim")]
    public int MelDim { get; set; } = 128;

    /// <summary>Encoder output dimension (default: 1024)</summary>
    [JsonPropertyName("enc_dim")]
    public int EncDim { get; set; } = 1024;

    /// <summary>
    /// Converts to MelSpecConfig for mel spectrogram computation.
    /// </summary>
    public MelSpecConfig ToMelSpecConfig() => new()
    {
        SampleRate = SampleRate,
        NFft = NFft,
        HopLength = HopSize,
        WinLength = WinSize,
        NMels = NumMels,
        Fmin = Fmin,
        Fmax = Fmax
    };
}

/// <summary>
/// Generation options for Qwen3-TTS speech synthesis.
/// </summary>
public class Qwen3TTSGenerationConfig
{
    /// <summary>Maximum number of new tokens to generate</summary>
    public int MaxNewTokens { get; set; } = 2048;

    /// <summary>Whether to use sampling (vs greedy decoding)</summary>
    public bool DoSample { get; set; } = true;

    /// <summary>Top-K sampling parameter</summary>
    public int TopK { get; set; } = 50;

    /// <summary>Top-P (nucleus) sampling parameter</summary>
    public float TopP { get; set; } = 1.0f;

    /// <summary>Temperature for sampling</summary>
    public float Temperature { get; set; } = 0.9f;

    /// <summary>Repetition penalty</summary>
    public float RepetitionPenalty { get; set; } = 1.05f;

    /// <summary>Sub-talker (code predictor) sampling enabled</summary>
    public bool SubtalkerDoSample { get; set; } = true;

    /// <summary>Sub-talker Top-K</summary>
    public int SubtalkerTopK { get; set; } = 50;

    /// <summary>Sub-talker Top-P</summary>
    public float SubtalkerTopP { get; set; } = 1.0f;

    /// <summary>Sub-talker temperature</summary>
    public float SubtalkerTemperature { get; set; } = 0.9f;

    /// <summary>Random seed for reproducibility (null for random)</summary>
    public ulong? Seed { get; set; }

    /// <summary>Language code (e.g., "en", "zh", or "auto" for detection)</summary>
    public string Language { get; set; } = "auto";

    /// <summary>Whether to use non-streaming mode for better quality</summary>
    public bool NonStreamingMode { get; set; } = false;

    /// <summary>Default generation configuration</summary>
    public static Qwen3TTSGenerationConfig Default => new();
}

/// <summary>
/// ONNX model file paths for Qwen3-TTS.
/// </summary>
public class Qwen3TTSOnnxPaths
{
    public string TextProject { get; set; } = "text_project.onnx";
    public string CodecEmbed { get; set; } = "codec_embed.onnx";
    public string CodePredictorEmbed { get; set; } = "code_predictor_embed.onnx";
    public string SpeakerEncoder { get; set; } = "speaker_encoder.onnx";
    public string TalkerPrefill { get; set; } = "talker_prefill.onnx";
    public string TalkerDecode { get; set; } = "talker_decode.onnx";
    public string CodePredictor { get; set; } = "code_predictor.onnx";
    public string TokenizerEncode { get; set; } = "tokenizer12hz_encode.onnx";
    public string TokenizerDecode { get; set; } = "tokenizer12hz_decode.onnx";

    /// <summary>
    /// Resolves all paths relative to a base directory.
    /// </summary>
    public Qwen3TTSOnnxPaths ResolveRelativeTo(string onnxDirectory)
    {
        return new Qwen3TTSOnnxPaths
        {
            TextProject = Path.Combine(onnxDirectory, TextProject),
            CodecEmbed = Path.Combine(onnxDirectory, CodecEmbed),
            CodePredictorEmbed = Path.Combine(onnxDirectory, CodePredictorEmbed),
            SpeakerEncoder = Path.Combine(onnxDirectory, SpeakerEncoder),
            TalkerPrefill = Path.Combine(onnxDirectory, TalkerPrefill),
            TalkerDecode = Path.Combine(onnxDirectory, TalkerDecode),
            CodePredictor = Path.Combine(onnxDirectory, CodePredictor),
            TokenizerEncode = Path.Combine(onnxDirectory, TokenizerEncode),
            TokenizerDecode = Path.Combine(onnxDirectory, TokenizerDecode)
        };
    }

    /// <summary>
    /// Validates that all required ONNX files exist.
    /// </summary>
    public void ValidateAllExist()
    {
        var paths = new[]
        {
            TextProject, CodecEmbed, CodePredictorEmbed, SpeakerEncoder,
            TalkerPrefill, TalkerDecode, CodePredictor, TokenizerEncode, TokenizerDecode
        };

        var missing = paths.Where(p => !File.Exists(p)).ToList();
        if (missing.Count > 0)
        {
            throw new FileNotFoundException($"Missing ONNX files: {string.Join(", ", missing)}");
        }
    }
}
