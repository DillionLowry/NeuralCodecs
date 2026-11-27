using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Runtime
{
    /// <summary>
    /// Reusable scratch for the sub-group embed sequence built each decode step.
    /// Uses a managed <c>float[]</c> backing store for allocation-free views.
    /// <list type="bullet">
    /// <item>B=1: zero-copy. <see cref="ViewUpTo"/> wraps the managed array directly via
    /// <c>CreateTensorValueFromMemory</c> (pins, no data copy).</item>
    /// <item>B&gt;1: copies strided data into a pre-allocated compaction buffer, then wraps it
    /// (one copy, but no ORT-level allocation per call).</item>
    /// </list>
    /// </summary>
    internal sealed class EmbedSeqScratch : IDisposable
    {
        private float[] _buf;           // [B * _maxSlots * D] managed backing store
        private float[] _viewBuf = [];  // [B * _maxSlots * D] compaction buffer for B>1
        private int _B, _D, _maxSlots;

        /// <summary>
        /// Allocates room for <paramref name="maxSlots"/> frames of shape [batch, 1, hidDim].
        /// </summary>
        public EmbedSeqScratch(int batch, int hidDim, int maxSlots)
        {
            _B = batch; _D = hidDim; _maxSlots = maxSlots;
            _buf = new float[batch * maxSlots * hidDim];
            if (batch > 1)
                _viewBuf = new float[batch * maxSlots * hidDim];
        }

        /// <summary>
        /// Writes one [B, 1, D] frame into slot <paramref name="slotIndex"/>.
        /// The caller owns <paramref name="frame"/>. This method does not dispose it.
        /// </summary>
        public void WriteSlot(int slotIndex, OrtValue frame)
        {
            var src = frame.GetTensorDataAsSpan<float>();
            for (int b = 0; b < _B; b++)
            {
                int srcOff = b * _D;
                int dstOff = (b * _maxSlots + slotIndex) * _D;
                src.Slice(srcOff, _D).CopyTo(_buf.AsSpan(dstOff, _D));
            }
        }

        /// <summary>
        /// Returns an OrtValue view of shape [B, slotCount, D] covering slots [0, slotCount).
        /// <para>B=1: zero-copy view that pins the managed backing array. O(1).</para>
        /// <para>B&gt;1: compacts strided data into the pre-allocated buffer. O(B*slotCount*D). No ORT allocation.</para>
        /// Caller must dispose the returned value before the next <see cref="WriteSlot"/>
        /// on the same slot range or <see cref="ViewUpTo"/> call (to release the pin).
        /// </summary>
        public OrtValue ViewUpTo(int slotCount)
        {
            int rowLen = slotCount * _D;
            if (_B == 1)
            {
                return OrtValue.CreateTensorValueFromMemory<float>(
                    OrtMemoryInfo.DefaultInstance,
                    _buf.AsMemory(0, rowLen),
                    [1, slotCount, _D]);
            }

            for (int b = 0; b < _B; b++)
                Array.Copy(_buf, b * _maxSlots * _D, _viewBuf, b * rowLen, rowLen);

            return OrtValue.CreateTensorValueFromMemory<float>(
                OrtMemoryInfo.DefaultInstance,
                _viewBuf.AsMemory(0, _B * rowLen),
                [_B, slotCount, _D]);
        }

        /// <summary>
        /// Updates dimensions and grows internal buffers if any dimension exceeds current capacity.
        /// Always updates <c>_B</c>, <c>_D</c>, and <c>_maxSlots</c> so that
        /// <see cref="WriteSlot"/> and <see cref="ViewUpTo"/> iterate correctly even when
        /// batch size shrinks between successive generation calls.
        /// </summary>
        public void EnsureCapacity(int batch, int hidDim, int maxSlots)
        {
            bool needRealloc = batch > _B || hidDim > _D || maxSlots > _maxSlots;
            _B = batch; _D = hidDim; _maxSlots = maxSlots;
            if (!needRealloc) return;
            int size = batch * maxSlots * hidDim;
            _buf = new float[size];
            if (batch > 1)
                _viewBuf = new float[size];
        }

        /// <summary>Releases the backing arrays.</summary>
        public void Dispose()
        {
            _buf = [];
            _viewBuf = [];
            _B = _D = _maxSlots = 0;
        }
    }
}