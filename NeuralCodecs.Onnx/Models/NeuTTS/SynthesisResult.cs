
namespace NeuralCodecs.Onnx.Models;

public sealed partial class NeuTTS
{
    /// <summary>
    /// Audio and speech codes from <see cref="SynthesizeWithCodes(string, ReadOnlySpan{long}, string, GenerationOptions?, CancellationToken)"/>.
    /// </summary>
    public sealed class SynthesisResult
    {
        /// <summary>
        /// Generated audio at <see cref="NeuCodec.SampleRate"/>.
        /// </summary>
        public float[] Audio { get; init; } = [];

        /// <summary>
        /// Generated NeuCodec speech codes.
        /// </summary>
        public long[] SpeechCodes { get; init; } = [];

        /// <summary>
        /// Input text that was synthesized.
        /// </summary>
        public string InputText { get; init; } = "";

        /// <summary>
        /// Transcript of the reference voice.
        /// </summary>
        public string ReferenceText { get; init; } = "";

        /// <summary>
        /// Audio duration in seconds.
        /// </summary>
        public double DurationSeconds => (double)Audio.Length / NeuCodec.SampleRate;

        /// <summary>
        /// Number of generated speech codes.
        /// </summary>
        public int CodeCount => SpeechCodes.Length;
    }
}