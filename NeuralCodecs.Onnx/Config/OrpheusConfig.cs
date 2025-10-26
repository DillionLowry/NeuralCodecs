using NeuralCodecs.Core.Configuration;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralCodecs.Onnx.Config;
public class OrpheusConfig : IModelConfig
{
    public DeviceConfiguration Device { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }
    public int SampleRate { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }
    public string Architecture { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }
    public string Version { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }
    public IDictionary<string, string> Metadata { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }
    public string? ModelPath { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }

    /// <summary>
    /// Available voice options for Orpheus TTS.
    /// </summary>
    public static class Voices
    {
        public const string Tara = "tara";
        public const string Leah = "leah";
        public const string Jess = "jess";
        public const string Leo = "leo";
        public const string Dan = "dan";
        public const string Mia = "mia";
        public const string Zac = "zac";
        public const string Zoe = "zoe";

        public static readonly string[] All = { Tara, Leah, Jess, Leo, Dan, Mia, Zac, Zoe };
    }

    /// <summary>
    /// Emotive tags that can be inserted into text for expressive speech.
    /// </summary>
    public static class EmotiveTags
    {
        public const string Laugh = "<laugh>";
        public const string Chuckle = "<chuckle>";
        public const string Sigh = "<sigh>";
        public const string Cough = "<cough>";
        public const string Sniffle = "<sniffle>";
        public const string Groan = "<groan>";
        public const string Yawn = "<yawn>";
        public const string Gasp = "<gasp>";

        public static readonly string[] All = { Laugh, Chuckle, Sigh, Cough, Sniffle, Groan, Yawn, Gasp };
    }


    /// <summary>
    /// Configuration options for Orpheus TTS generation.
    /// </summary>
    public class GenerationOptions
    {
        /// <summary>
        /// Voice to use for speech synthesis. Default: "tara".
        /// </summary>
        public string Voice { get; set; } = Voices.Tara;

        /// <summary>
        /// Maximum number of tokens to generate. Default: 2048.
        /// </summary>
        public int MaxLength { get; set; } = 2048;

        /// <summary>
        /// Repetition penalty (must be >= 1.1 for stable generation). Default: 1.15.
        /// Higher values make the model speak faster.
        /// </summary>
        public float RepetitionPenalty { get; set; } = 1.15f;

        /// <summary>
        /// Temperature for sampling (higher = more random). Default: 0.8.
        /// Higher values make the model speak faster and more varied.
        /// </summary>
        public float Temperature { get; set; } = 0.6f;

        /// <summary>
        /// Top-p (nucleus) sampling parameter. Default: 0.9.
        /// </summary>
        public float TopP { get; set; } = 0.9f;

        /// <summary>
        /// Top-k sampling parameter. Default: 50.
        /// </summary>
        public int TopK { get; set; } = 50;

        /// <summary>
        /// Stop token ID to end generation. Default: 128258 (Orpheus standard).
        /// Set to null to disable stop tokens.
        /// </summary>
        public int? StopTokenId { get; set; } = 128258;

        /// <summary>
        /// Whether to include special tokens in the prompt (advanced). Default: true.
        /// </summary>
        public bool UseSpecialTokens { get; set; } = true;


        /*
                 "diversity_penalty": 0.0,
    "do_sample": true,
    "early_stopping": true,
    "length_penalty": 1.0,
    "max_length": 131072,
    "min_length": 0,
    "no_repeat_ngram_size": 0,
    "num_beams": 1,
    "num_return_sequences": 1,
    "past_present_share_buffer": true,
    "repetition_penalty": 1.0,
    "temperature": 0.6,
    "top_k": 1,
    "top_p": 0.9
        */

        public float DiversityPenalty { get; set; } = 0.0f;
        public bool DoSample { get; set; } = true;
        public bool EarlyStopping { get; set; } = true;
        public float LengthPenalty { get; set; } = 1.0f;
        public int MinLength { get; set; } = 0;
        public int NumBeams { get; set; } = 1;
        public int NumReturnSequences { get; set; } = 1;
        public bool PastPresentShareBuffer { get; set; } = true;


        /// <summary>
        /// Default options optimized for balanced quality and speed.
        /// </summary>
        public static GenerationOptions Default => new();

        /// <summary>
        /// Options for fast speech generation.
        /// </summary>
        public static GenerationOptions Fast => new()
        {
            RepetitionPenalty = 1.2f,
            Temperature = 1.0f,
            MaxLength = 1024
        };

        /// <summary>
        /// Options for high-quality, expressive speech.
        /// </summary>
        public static GenerationOptions HighQuality => new()
        {
            RepetitionPenalty = 1.1f,
            Temperature = 0.7f,
            TopP = 0.95f,
            MaxLength = 4096
        };
    }
}
