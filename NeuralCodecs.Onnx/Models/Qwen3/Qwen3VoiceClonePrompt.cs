using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Models
{
    /// <summary>
    /// Container for voice cloning data including reference codes and speaker embeddings.
    /// </summary>
    internal sealed class Qwen3VoiceClonePrompt : IDisposable
    {
        /// <summary>
        /// Reference codec codes for ICL mode.
        /// </summary>
        public List<(long[] Data, int Frames, int Groups)> RefCode { get; set; } = [];

        /// <summary>
        /// Reference speaker embeddings (x-vectors). Null for items without reference audio.
        /// </summary>
        public List<OrtValue?> RefSpkEmbedding { get; set; } = [];

        /// <summary>
        /// Flags indicating x-vector-only mode per batch element.
        /// </summary>
        public List<bool> XVectorOnlyMode { get; set; } = [];

        /// <summary>
        /// Flags indicating ICL (In-Context Learning) mode per batch element.
        /// </summary>
        public List<bool> IclMode { get; set; } = [];

        /// <summary>
        /// Disposes all speaker embedding OrtValues.
        /// </summary>
        public void Dispose()
        {
            foreach (var v in RefSpkEmbedding) v?.Dispose();
        }
    }
}