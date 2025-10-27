using NeuralCodecs.Core.Configuration;
using System;
using System.Collections.Generic;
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
    /// Model architecture constants
    /// </summary>
    public static class ModelConstants
    {
        public const int NumHiddenLayers = 30;
        public const int NumKeyValueHeads = 16;
        public const int HeadDim = 64;
        public const int SampleRate = 24000; // S3GEN_SR
    }

    /// <summary>
    /// Configuration options for Chatterbox TTS generation.
    /// </summary>
    public class GenerationOptions
    {
        /// <summary>
        /// Maximum number of new tokens to generate. Default: 256.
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