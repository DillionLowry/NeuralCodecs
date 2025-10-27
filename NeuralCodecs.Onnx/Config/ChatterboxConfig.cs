using NeuralCodecs.Core.Configuration;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the Chatterbox TTS model.
/// Based on the onnx-community/chatterbox-onnx implementation.
/// </summary>
public class ChatterboxConfig : IModelConfig
{
    public DeviceConfiguration Device { get; set; } = new DeviceConfiguration();
    public int SampleRate { get; set; } = 24000; // S3GEN_SR
    public string Architecture { get; set; } = "Chatterbox";
    public string Version { get; set; } = "1.0";
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>();
    public string? ModelPath { get; set; }
    public string? DefaultModelPath { get; set; }

    /// <summary>
    /// Speech token constants for Chatterbox
    /// </summary>
    public static class SpeechTokens
    {
        public const int StartSpeechToken = 6561;
        public const int StopSpeechToken = 6562;
    }

    /// <summary>
    /// Model architecture constants based on config.json
    /// </summary>
    public static class ModelConstants
    {
        // From config.json text_config
        public const int NumHiddenLayers = 30;
        public const int NumAttentionHeads = 16;
        public const int NumKeyValueHeads = 16;
        public const int HeadDim = 64;
        public const int HiddenSize = 1024;
        public const int IntermediateSize = 4096;
        public const int VocabSize = 8194;
        public const int MaxPositionEmbeddings = 131072;
        
        // Audio constants
        public const int SampleRate = 24000; // S3GEN_SR
        
        // Model configuration
        public const float RmsNormEps = 1e-05f;
        public const float RopeTheta = 500000.0f;
        public const string HiddenAct = "silu";
        public const string ModelType = "chatterbox";
        public const string TextModelType = "llama";
        
        // Token IDs
        public const int BosTokenId = 1;
        public const int EosTokenId = 2;
        
        // RoPE scaling configuration
        public static class RopeScaling
        {
            public const float Factor = 8.0f;
            public const float HighFreqFactor = 4.0f;
            public const float LowFreqFactor = 1.0f;
            public const int OriginalMaxPositionEmbeddings = 8192;
            public const string RopeType = "llama3";
        }
        
        // Transformer configuration
        public const bool AttentionBias = false;
        public const float AttentionDropout = 0.0f;
        public const bool MlpBias = false;
        public const bool TieWordEmbeddings = false;
        public const bool UseCache = true;
        public const float InitializerRange = 0.02f;
        public const int PretrainingTp = 1;
    }

    /// <summary>
    /// Configuration options for Chatterbox TTS generation.
    /// </summary>
    public class GenerationOptions
    {
        /// <summary>
        /// Maximum number of new tokens to generate. Default: 256.
        /// Limited by max_position_embeddings (131072) from config.
        /// </summary>
        public int MaxNewTokens { get; set; } = 256;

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
        /// Whether to share buffer for past/present key values. Default: true.
        /// </summary>
        public bool PastPresentShareBuffer { get; set; } = true;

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
        public void Validate()
        {
            if (MaxNewTokens <= 0)
                throw new ArgumentException($"MaxNewTokens must be positive, but is {MaxNewTokens}");
                
            if (MaxNewTokens > ModelConstants.MaxPositionEmbeddings)
                throw new ArgumentException($"MaxNewTokens ({MaxNewTokens}) exceeds model limit ({ModelConstants.MaxPositionEmbeddings})");
                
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
            MaxNewTokens = 128,
            Temperature = 1.0f,
            Exaggeration = 0.3f
        };

        /// <summary>
        /// Options for high-quality, expressive speech.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            MaxNewTokens = 512,
            Temperature = 0.6f,
            Exaggeration = 0.7f,
            TopP = 0.95f
        };

        /// <summary>
        /// Options for conservative voice cloning (less exaggeration, more stable).
        /// </summary>
        public static GenerationOptions Conservative => new()
        {
            MaxNewTokens = 256,
            Temperature = 0.7f,
            Exaggeration = 0.2f,
            RepetitionPenalty = 1.1f
        };
    }

    /// <summary>
    /// Text model configuration from config.json
    /// </summary>
    public class TextConfig
    {
        public string[] Architectures { get; set; } = new[] { "LlamaForCausalLM" };
        public bool AttentionBias { get; set; } = false;
        public float AttentionDropout { get; set; } = 0.0f;
        public int BosTokenId { get; set; } = 1;
        public int EosTokenId { get; set; } = 2;
        public int HeadDim { get; set; } = 64;
        public string HiddenAct { get; set; } = "silu";
        public int HiddenSize { get; set; } = 1024;
        public float InitializerRange { get; set; } = 0.02f;
        public int IntermediateSize { get; set; } = 4096;
        public int MaxPositionEmbeddings { get; set; } = 131072;
        public bool MlpBias { get; set; } = false;
        public string ModelType { get; set; } = "llama";
        public int NumAttentionHeads { get; set; } = 16;
        public int NumHiddenLayers { get; set; } = 30;
        public int NumKeyValueHeads { get; set; } = 16;
        public int PretrainingTp { get; set; } = 1;
        public float RmsNormEps { get; set; } = 1e-05f;
        public RopeScalingConfig RopeScaling { get; set; } = new();
        public float RopeTheta { get; set; } = 500000.0f;
        public bool TieWordEmbeddings { get; set; } = false;
        public string TorchDtype { get; set; } = "float32";
        public string TransformersVersion { get; set; } = "4.46.3";
        public bool UseCache { get; set; } = true;
        public int VocabSize { get; set; } = 8194;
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
    /// Transformers.js configuration
    /// </summary>
    public class TransformersJsConfig
    {
        public bool UseExternalDataFormat { get; set; } = true;
        public Dictionary<string, string> KvCacheDtype { get; set; } = new()
        {
            { "fp16", "float16" },
            { "q4f16", "float16" }
        };
    }

    /// <summary>
    /// Full model configuration matching config.json structure
    /// </summary>
    public class FullModelConfig
    {
        public string ModelType { get; set; } = "chatterbox";
        public TextConfig TextConfig { get; set; } = new();
        public TransformersJsConfig TransformersJsConfig { get; set; } = new();
        
        /// <summary>
        /// Creates a FullModelConfig from a config.json file
        /// </summary>
        public static FullModelConfig FromConfigFile(string configPath)
        {
            var json = File.ReadAllText(configPath);
            return System.Text.Json.JsonSerializer.Deserialize<FullModelConfig>(json, new System.Text.Json.JsonSerializerOptions
            {
                PropertyNamingPolicy = System.Text.Json.JsonNamingPolicy.SnakeCaseLower,
                PropertyNameCaseInsensitive = true
            }) ?? new FullModelConfig();
        }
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
}