namespace NeuralCodecs.Onnx.Models;

public partial class Qwen3TTS
{
    /// <summary>
    /// Result of a synthesis operation.
    /// </summary>
    public class SynthesisResult
    {
        /// <summary>
        /// Generated audio samples (mono float PCM).
        /// </summary>
        public float[] Audio { get; set; } = [];

        /// <summary>
        /// Sample rate of the generated audio.
        /// </summary>
        public int SampleRate { get; set; }

        /// <summary>
        /// Generated codec codes (frames x codebooks).
        /// </summary>
        public long[,] Codes { get; set; } = new long[0, 0];

        /// <summary>
        /// Duration in seconds.
        /// </summary>
        public float DurationSeconds => Audio != null && SampleRate > 0
            ? Audio.Length / (float)SampleRate
            : 0f;
    }
}
