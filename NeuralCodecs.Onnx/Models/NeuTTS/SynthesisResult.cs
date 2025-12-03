using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Onnx.Models.NeuTTS;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models
{
    /// <summary>
        /// Result of the TTS synthesis process.
        /// </summary>
        public class SynthesisResult
        {
            /// <summary>
            /// Generated audio waveform.
            /// </summary>
            public float[] Audio { get; init; } = Array.Empty<float>();

            /// <summary>
            /// Generated speech codes (intermediate representation).
            /// </summary>
            public long[] SpeechCodes { get; init; } = Array.Empty<long>();

            /// <summary>
            /// Input text that was synthesized.
            /// </summary>
            public string InputText { get; init; } = "";

            /// <summary>
            /// Reference text used for voice cloning.
            /// </summary>
            public string ReferenceText { get; init; } = "";

            /// <summary>
            /// Audio duration in seconds.
            /// </summary>
            public double DurationSeconds => (double)Audio.Length / NeuCodecDecoder.SampleRate;

            /// <summary>
            /// Number of generated speech codes.
            /// </summary>
            public int CodeCount => SpeechCodes.Length;

            /// <summary>
            /// Processing statistics.
            /// </summary>
            public ProcessingStats Stats { get; init; } = new();
        }
}