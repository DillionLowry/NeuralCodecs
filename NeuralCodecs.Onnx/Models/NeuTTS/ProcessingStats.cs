using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Onnx.Models.NeuTTS;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models
{
    /// <summary>
        /// Processing performance statistics.
        /// </summary>
        public struct ProcessingStats
        {
            public TimeSpan TtsGenerationTime { get; init; }
            public TimeSpan CodecDecodingTime { get; init; }
            public TimeSpan TotalProcessingTime { get; init; }
            public int GeneratedTokens { get; init; }
            public int SpeechTokens { get; init; }
            public double AudioRealTimeFactor { get; init; }

            public readonly override string ToString()
            {
                return $"TTS: {TtsGenerationTime.TotalMilliseconds:F1}ms, " +
                       $"Codec: {CodecDecodingTime.TotalMilliseconds:F1}ms, " +
                       $"Total: {TotalProcessingTime.TotalMilliseconds:F1}ms, " +
                       $"RTF: {AudioRealTimeFactor:F2}x";
            }
        }
}