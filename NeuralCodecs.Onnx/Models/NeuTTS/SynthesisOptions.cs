using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Onnx.Models.NeuTTS;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models
{
        /// <summary>
        /// Synthesis options combining TTS generation and codec decoding settings.
        /// </summary>
        public class SynthesisOptions
        {
            /// <summary>
            /// NeuTTS generation options. Default: GenerationOptions.Default.
            /// </summary>
            //public GenerationOptions TtsOptions { get; init; } = GenerationOptions.Default;

            /// <summary>
            /// Whether to validate FSQ codes before decoding. Default: true.
            /// </summary>
            public bool ValidateCodes { get; init; } = true;

            /// <summary>
            /// Whether to apply post-processing (normalization, clipping). Default: true.
            /// </summary>
            public bool ApplyPostProcessing { get; init; } = true;

            /// <summary>
            /// Audio output gain (0.0 to 2.0). Default: 1.0 (no change).
            /// </summary>
            public float OutputGain { get; init; } = 1.0f;

            /// <summary>
            /// Default synthesis options optimized for quality.
            /// </summary>
            public static SynthesisOptions Default => new();

            /// <summary>
            /// Options optimized for fast processing.
            /// </summary>
            //public static SynthesisOptions Fast => new()
            //{
            //    TtsOptions = GenerationOptions.Fast,
            //    ValidateCodes = false
            //};

            ///// <summary>
            ///// Options optimized for highest quality output.
            ///// </summary>
            //public static SynthesisOptions HighQuality => new()
            //{
            //    TtsOptions = GenerationOptions.HighQuality,
            //    ApplyPostProcessing = true
            //};
        }
}