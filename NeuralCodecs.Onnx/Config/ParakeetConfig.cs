using NeuralCodecs.Core.Configuration;
using System.Collections.Generic;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for Parakeet CTC automatic speech recognition models.
/// </summary>
public class ParakeetConfig : IModelConfig
{
    public DeviceConfiguration Device { get; set; } = new DeviceConfiguration();
    
    /// <summary>
    /// Sample rate expected by the model. Parakeet models require 16kHz audio.
    /// </summary>
    public int SampleRate { get; set; } = 16000;
    
    public string Architecture { get; set; } = "FastConformer-CTC";
    public string Version { get; set; } = "1.0.0";
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>();
    public string? ModelPath { get; set; }

    /// <summary>
    /// Available model sizes for Parakeet CTC.
    /// </summary>
    public static class ModelSizes
    {
        public const string Small_0_6B = "parakeet-ctc-0.6b";
        public const string Large_1_1B = "parakeet-ctc-1.1b";

        public static readonly string[] All = { Small_0_6B, Large_1_1B };
    }

    /// <summary>
    /// Supported languages (currently English only).
    /// </summary>
    public static class Languages
    {
        public const string English = "en";

        public static readonly string[] All = { English };
    }

    /// <summary>
    /// Audio preprocessing configuration matching the actual Parakeet model specs.
    /// </summary>
    public class AudioPreprocessConfig
    {
        /// <summary>
        /// Sample rate for input audio. Must be 16000 for Parakeet models.
        /// </summary>
        public int SampleRate { get; set; } = 16000;

        /// <summary>
        /// Number of mel-spectrogram features. Default: 80 (feature_size from config).
        /// </summary>
        public int NumMelBins { get; set; } = 80;

        /// <summary>
        /// FFT size for spectrogram computation. Default: 512 (n_fft from config).
        /// </summary>
        public int FFTSize { get; set; } = 512;

        /// <summary>
        /// Hop length for STFT. Default: 160 samples (hop_length from config).
        /// </summary>
        public int HopLength { get; set; } = 160;

        /// <summary>
        /// Window length for STFT. Default: 400 samples (win_length from config).
        /// </summary>
        public int WinLength { get; set; } = 400;

        /// <summary>
        /// Preemphasis coefficient. Default: 0.97 (from config).
        /// </summary>
        public float Preemphasis { get; set; } = 0.97f;

        /// <summary>
        /// Padding side for feature sequences. Default: "right".
        /// </summary>
        public string PaddingSide { get; set; } = "right";

        /// <summary>
        /// Padding value for sequences. Default: 0.0.
        /// </summary>
        public float PaddingValue { get; set; } = 0.0f;

        /// <summary>
        /// Whether to return attention mask. Default: true.
        /// </summary>
        public bool ReturnAttentionMask { get; set; } = true;

        /// <summary>
        /// Maximum audio duration in seconds for processing. Default: 30.0.
        /// </summary>
        public float MaxDuration { get; set; } = 30.0f;

        /// <summary>
        /// Minimum audio duration in seconds for processing. Default: 0.1.
        /// </summary>
        public float MinDuration { get; set; } = 0.1f;
    }

    /// <summary>
    /// Decoding configuration for CTC inference.
    /// </summary>
    public class DecodingConfig
    {
        /// <summary>
        /// Decoding strategy. Options: "greedy", "beam_search". Default: "greedy".
        /// </summary>
        public string Strategy { get; set; } = "greedy";

        /// <summary>
        /// Number of beams for beam search decoding. Default: 1 (greedy).
        /// </summary>
        public int BeamWidth { get; set; } = 1;

        /// <summary>
        /// Length penalty for beam search. Default: 1.0.
        /// </summary>
        public float LengthPenalty { get; set; } = 1.0f;

        /// <summary>
        /// Coverage penalty for beam search. Default: 0.0.
        /// </summary>
        public float CoveragePenalty { get; set; } = 0.0f;

        /// <summary>
        /// Whether to preserve word-level alignments. Default: false.
        /// </summary>
        public bool PreserveAlignments { get; set; } = false;

        /// <summary>
        /// Whether to cleanup tokenization artifacts (spaces before punctuation, contractions). Default: true.
        /// </summary>
        public bool CleanupEnabled { get; set; } = true;

        /// <summary>
        /// Whether to compute confidence scores. Default: false.
        /// </summary>
        public bool ComputeConfidenceScores { get; set; } = false;

        /// <summary>
        /// Threshold for confidence-based filtering. Default: 0.0.
        /// </summary>
        public float ConfidenceThreshold { get; set; } = 0.0f;

        /// <summary>
        /// Maximum number of alternative hypotheses to return. Default: 1.
        /// </summary>
        public int MaxAlternatives { get; set; } = 1;
    }

    /// <summary>
    /// Inference configuration options.
    /// </summary>
    public class InferenceOptions
    {
        /// <summary>
        /// Batch size for processing multiple audio files. Default: 1.
        /// </summary>
        public int BatchSize { get; set; } = 1;

        /// <summary>
        /// Whether to use GPU acceleration if available. Default: true.
        /// </summary>
        public bool UseGpu { get; set; } = true;

        /// <summary>
        /// Number of CPU threads for inference. Default: 0 (auto).
        /// </summary>
        public int NumThreads { get; set; } = 0;

        /// <summary>
        /// Audio preprocessing configuration.
        /// </summary>
        public AudioPreprocessConfig AudioPreprocessing { get; set; } = new AudioPreprocessConfig();

        /// <summary>
        /// CTC decoding configuration.
        /// </summary>
        public DecodingConfig Decoding { get; set; } = new DecodingConfig();

        /// <summary>
        /// Whether to return word-level timestamps. Default: false.
        /// </summary>
        public bool ReturnTimestamps { get; set; } = false;

        /// <summary>
        /// Whether to return confidence scores. Default: false.
        /// </summary>
        public bool ReturnConfidenceScores { get; set; } = false;

        /// <summary>
        /// Language for transcription. Currently only English is supported.
        /// </summary>
        public string Language { get; set; } = Languages.English;

        /// <summary>
        /// Default inference options optimized for accuracy.
        /// </summary>
        public static InferenceOptions Default => new InferenceOptions();

        /// <summary>
        /// Options optimized for speed (greedy decoding, smaller batch sizes).
        /// </summary>
        public static InferenceOptions Fast => new InferenceOptions
        {
            Decoding = new DecodingConfig
            {
                Strategy = "greedy",
                BeamWidth = 1
            },
            BatchSize = 1
        };

        /// <summary>
        /// Options optimized for accuracy (beam search, confidence scores).
        /// </summary>
        public static InferenceOptions HighAccuracy => new InferenceOptions
        {
            Decoding = new DecodingConfig
            {
                Strategy = "beam_search",
                BeamWidth = 5,
                LengthPenalty = 1.2f,
                ComputeConfidenceScores = true
            },
            ReturnConfidenceScores = true,
            ReturnTimestamps = true
        };
    }

    /// <summary>
    /// Model-specific configurations for different Parakeet variants based on actual config files.
    /// </summary>
    public static class ModelConfigs
    {
        /// <summary>
        /// Configuration for Parakeet CTC 0.6B model (actual specs from config.json).
        /// Note: The "0.6B" folder actually contains a 1.1B model based on architecture.
        /// </summary>
        public static ParakeetConfig Parakeet_CTC_0_6B_ONNX => new ParakeetConfig
        {
            Architecture = "ParakeetForCTC",
            ModelPath = "onnx-community/parakeet-ctc-0.6b-ONNX",
            Metadata = new Dictionary<string, string>
            {
                ["model_type"] = "parakeet_ctc",
                ["vocab_size"] = "1025", // Actual vocab size from config
                ["encoder_layers"] = "24", // num_hidden_layers from config  
                ["encoder_dim"] = "1024", // hidden_size from config
                ["attention_heads"] = "8", // num_attention_heads from config
                ["conv_kernel_size"] = "9", // conv_kernel_size from config
                ["subsampling_factor"] = "8", // subsampling_factor from config
                ["intermediate_size"] = "4096", // FFN size from config
                ["max_position_embeddings"] = "5000",
                ["num_mel_bins"] = "80",
                ["dtype"] = "bfloat16",
                ["pad_token_id"] = "1024",
                ["unk_token_id"] = "0",
                ["ctc_loss_reduction"] = "mean",
                ["ctc_zero_infinity"] = "true"
            }
        };

        /// <summary>
        /// Configuration for standard Parakeet CTC 0.6B model (theoretical smaller variant).
        /// </summary>
        public static ParakeetConfig Parakeet_CTC_0_6B => new ParakeetConfig
        {
            Architecture = "ParakeetForCTC", 
            Metadata = new Dictionary<string, string>
            {
                ["model_size"] = "0.6B",
                ["parameters"] = "600M",
                ["vocab_size"] = "1025",
                ["encoder_layers"] = "18",
                ["encoder_dim"] = "512", 
                ["attention_heads"] = "8",
                ["conv_kernel_size"] = "9",
                ["subsampling_factor"] = "8"
            }
        };

        /// <summary>
        /// Configuration for Parakeet CTC 1.1B model (matches the actual ONNX model specs).
        /// </summary>
        public static ParakeetConfig Parakeet_CTC_1_1B => new ParakeetConfig
        {
            Architecture = "ParakeetForCTC",
            Metadata = new Dictionary<string, string>
            {
                ["model_size"] = "1.1B", 
                ["parameters"] = "1100M",
                ["vocab_size"] = "1025", // Corrected vocab size
                ["encoder_layers"] = "24",
                ["encoder_dim"] = "1024", 
                ["attention_heads"] = "8",
                ["conv_kernel_size"] = "9",
                ["subsampling_factor"] = "8",
                ["intermediate_size"] = "4096"
            }
        };
    }
}