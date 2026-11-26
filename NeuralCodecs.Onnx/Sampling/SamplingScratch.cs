using Microsoft.ML.OnnxRuntime;
using System.Runtime.CompilerServices;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Sampling
{
    /// <summary>
    /// Pre-allocated buffers for token sampling during generation.
    /// Maintains scaled logits, sorted indices, and token result arrays without per-step allocation.
    /// Uses a pre-allocated comparer to avoid lambda allocation on each sampling call.
    /// </summary>
    public sealed class SamplingScratch : IDisposable
    {
        private OrtValue _scaledOrt;
        private int _capacityBV;
        private int _capacityV;

        /// <summary>Workspace for logits row copies used in top-k/top-p filtering.</summary>
        public float[] RowCopy;
        /// <summary>Workspace for storing sorted indices during filtering.</summary>
        public int[] Indices;

        // Pre-allocated token result buffer — eliminates new long[B] per SampleNextToken call.
        private long[] _tokenResult;

        private int _tokenResultCapacity;

        // Cached comparer bound to RowCopy. Rebuilt only when RowCopy is reallocated.
        // Eliminates the Comparer<int>.Create(lambda) allocation on every TopP call.
        private RowCopyDescendingComparer _descendingComparer;

        /// <summary>
        /// Initializes scratch buffers for a given vocabulary size and batch size.
        /// </summary>
        /// <param name="vocabSize">Vocabulary size.</param>
        /// <param name="batch">Batch size. Default: 1.</param>
        public SamplingScratch(int vocabSize, int batch = 1)
        {
            _scaledOrt = OrtTensor.AllocFloat([batch, vocabSize]);
            _capacityBV = batch * vocabSize;
            _capacityV = vocabSize;
            RowCopy = new float[vocabSize];
            Indices = new int[vocabSize];
            _descendingComparer = new RowCopyDescendingComparer(RowCopy);
            _tokenResult = new long[batch];
            _tokenResultCapacity = batch;
        }

        /// <summary>
        /// Gets mutable span into the pre-allocated scaled logits tensor [batch, vocabSize].
        /// </summary>
        public Span<float> ScaledSpan => _scaledOrt.GetTensorMutableDataAsSpan<float>();

        /// <summary>
        /// Gets the comparer bound to the current <see cref="RowCopy"/> array.
        /// Valid until the next <see cref="EnsureCapacity"/> call that grows vocabulary size.
        /// </summary>
        public RowCopyDescendingComparer DescendingByRowCopy => _descendingComparer;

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
            if (vocabSize > _capacityV)
            {
                RowCopy = new float[vocabSize];
                Indices = new int[vocabSize];
                _capacityV = vocabSize;
                // Rebind comparer to new RowCopy instance
                _descendingComparer = new RowCopyDescendingComparer(RowCopy);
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

    /// <summary>
    /// Stable descending comparer over an external float[] buffer.
    /// Allocated once per SamplingScratch (or on vocab resize) rather than
    /// once per TopKTopP call via Comparer&lt;int&gt;.Create(lambda).
    /// Enables efficient in-place sorting without lambda allocation overhead.
    /// </summary>
    public sealed class RowCopyDescendingComparer : IComparer<int>
    {
        private readonly float[] _buf;

        /// <summary>
        /// Initializes comparer with reference to a logits row buffer.
        /// </summary>
        /// <param name="buf">Float array backing this comparer (must not be resized).</param>
        public RowCopyDescendingComparer(float[] buf) => _buf = buf;

        /// <summary>
        /// Compares two indices by their values in the buffer in descending order.
        /// </summary>
        /// <param name="x">First index.</param>
        /// <param name="y">Second index.</param>
        /// <returns>Negative if _buf[y] &lt; _buf[x], zero if equal, positive otherwise.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int Compare(int x, int y) => _buf[y].CompareTo(_buf[x]);
    }
}