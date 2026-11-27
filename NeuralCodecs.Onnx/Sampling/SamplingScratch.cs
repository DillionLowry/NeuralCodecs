using Microsoft.ML.OnnxRuntime;
using System.Runtime.CompilerServices;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Sampling
{
    /// <summary>
    /// Pre-allocated buffers for token sampling during generation.
    /// Maintains scaled logits, filter workspaces and token result arrays without per-step allocation.
    /// </summary>
    public sealed class SamplingScratch : IDisposable
    {
        private OrtValue _scaledOrt;
        private int _capacityBV;

        // Pre-allocated token result buffer eliminates new long[B] per SampleNextToken call.
        private long[] _tokenResult;

        private int _tokenResultCapacity;

        /// <summary>
        /// Initializes scratch buffers for a given vocabulary size and batch size.
        /// </summary>
        /// <param name="vocabSize">Vocabulary size.</param>
        /// <param name="batch">Batch size. Default: 1.</param>
        public SamplingScratch(int vocabSize, int batch = 1)
        {
            _scaledOrt = OrtTensor.AllocFloat([batch, vocabSize]);
            _capacityBV = batch * vocabSize;
            _tokenResult = new long[batch];
            _tokenResultCapacity = batch;
        }

        /// <summary>
        /// Gets mutable span into the pre-allocated scaled logits tensor [batch, vocabSize].
        /// </summary>
        public Span<float> ScaledSpan => _scaledOrt.GetTensorMutableDataAsSpan<float>();

        /// <summary>Workspaces for the per-row top-k and top-p filters.</summary>
        internal RowBuffers Rows { get; } = new();

        /// <summary>
        /// Grows internal buffers if batch or vocabulary size increased.
        /// </summary>
        /// <param name="batch">New batch size.</param>
        /// <param name="vocabSize">New vocabulary size.</param>
        public void EnsureCapacity(int batch, int vocabSize)
        {
            int bv = batch * vocabSize;
            if (bv > _capacityBV)
            {
                _scaledOrt.Dispose();
                _scaledOrt = OrtTensor.AllocFloat([batch, vocabSize]);
                _capacityBV = bv;
            }
        }

        /// <summary>
        /// Returns the pre-allocated token result buffer, growing if needed.
        /// No allocation occurs when batch ≤ current capacity.
        /// </summary>
        /// <param name="batch">Required batch size.</param>
        /// <returns>Long array of at least batch size.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public long[] EnsureTokenResult(int batch)
        {
            if (batch > _tokenResultCapacity)
            {
                _tokenResult = new long[batch];
                _tokenResultCapacity = batch;
            }
            return _tokenResult;
        }

        /// <summary>
        /// Disposes the pre-allocated logits tensor.
        /// </summary>
        public void Dispose() => _scaledOrt?.Dispose();
    }
}
