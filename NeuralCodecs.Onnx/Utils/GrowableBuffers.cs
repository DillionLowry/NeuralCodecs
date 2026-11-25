using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Pre-allocated buffer for growing a [B, S] int64 attention mask tensor
    /// without per-step allocation/deallocation. Uses geometric growth (2x)
    /// when capacity is exceeded — O(log n) total reallocations over n appends.
    /// <para>
    /// For B=1, <see cref="CreateView"/> returns a zero-copy <see cref="OrtValue"/>
    /// wrapping the managed array via <c>CreateTensorValueFromMemory</c>.
    /// For B&gt;1, it compacts the strided layout into an ORT-allocated tensor.
    /// </para>
    /// <para>
    /// The returned <see cref="OrtValue"/> must be disposed before the next
    /// <see cref="Append"/> or capacity-growth call, to release the pin on
    /// the managed array (B=1 path).
    /// </para>
    /// </summary>
    internal sealed class GrowableMask
    {
        private long[] _buf;    // [B * _cap] layout; batch b starts at offset b * _cap
        private int _cap;       // capacity along the sequence dimension
        private int _used;      // current sequence length
        private readonly int _batch;

        /// <summary>Gets the current sequence length.</summary>
        public int Length => _used;

        /// <summary>
        /// Initialises the buffer from an existing attention mask OrtValue.
        /// </summary>
        /// <param name="initialMask">[B, S] int64 tensor to copy from.</param>
        /// <param name="extraCapacity">
        /// Number of additional slots to pre-allocate beyond the initial length.
        /// Clamped to at least 32.
        /// </param>
        public GrowableMask(OrtValue initialMask, int extraCapacity)
        {
            var info = initialMask.GetTensorTypeAndShape();
            _batch = (int)info.Shape[0];
            _used = (int)info.Shape[1];
            _cap = _used + Math.Max(extraCapacity, 32);
            _buf = new long[_batch * _cap];

            var src = initialMask.GetTensorDataAsSpan<long>();
            if (_batch == 1)
            {
                src.CopyTo(_buf.AsSpan(0, _used));
            }
            else
            {
                for (int b = 0; b < _batch; b++)
                    src.Slice(b * _used, _used).CopyTo(_buf.AsSpan(b * _cap, _used));
            }
        }

        /// <summary>
        /// Appends a 1 to each batch element's mask (extends the sequence by 1).
        /// </summary>
        public void Append()
        {
            EnsureCapacity(_used + 1);
            for (int b = 0; b < _batch; b++)
                _buf[b * _cap + _used] = 1L;
            _used++;
        }

        /// <summary>
        /// Creates an <see cref="OrtValue"/> of shape [B, <see cref="Length"/>].
        /// <para>
        /// B=1: zero-copy view — pins the managed array. O(1).
        /// </para>
        /// <para>
        /// B&gt;1: ORT-allocated compacted copy. O(B * Length).
        /// </para>
        /// Caller must dispose the returned value before the next <see cref="Append"/> call.
        /// </summary>
        public OrtValue CreateView()
        {
            if (_batch == 1)
                return OrtValue.CreateTensorValueFromMemory<long>(OrtMemoryInfo.DefaultInstance,
                    _buf.AsMemory(0, _used), [1, _used]);

            var ort = OrtTensor.AllocLong([_batch, _used]);
            var dst = ort.GetTensorMutableDataAsSpan<long>();
            for (int b = 0; b < _batch; b++)
                _buf.AsSpan(b * _cap, _used).CopyTo(dst.Slice(b * _used, _used));
            return ort;
        }

        private void EnsureCapacity(int needed)
        {
            if (needed <= _cap) return;
            int newCap = Math.Max(_cap * 2, needed);
            var newBuf = new long[_batch * newCap];
            for (int b = 0; b < _batch; b++)
                Array.Copy(_buf, b * _cap, newBuf, b * newCap, _used);
            _buf = newBuf;
            _cap = newCap;
        }
    }

    /// <summary>
    /// Pre-allocated buffer for growing a [B, S, D] float embed tensor
    /// without per-step allocation/deallocation. Uses geometric growth (2x)
    /// when capacity is exceeded.
    /// <para>
    /// For B=1, <see cref="CreateView"/> returns a zero-copy <see cref="OrtValue"/>.
    /// For B&gt;1, it compacts into an ORT-allocated tensor.
    /// </para>
    /// <para>
    /// The returned <see cref="OrtValue"/> must be disposed before the next
    /// <see cref="AppendFrame"/> or capacity-growth call.
    /// </para>
    /// </summary>
    internal sealed class GrowableEmbeds
    {
        private float[] _buf;   // [B * _cap * D] layout; batch b starts at offset b * _cap * D
        private int _cap;       // capacity along the sequence dimension
        private int _used;      // current sequence length
        private readonly int _batch;
        private readonly int _dim;

        /// <summary>Current sequence length.</summary>
        public int Length => _used;

        /// <summary>
        /// Initialises the buffer from an existing embed OrtValue.
        /// </summary>
        /// <param name="initialEmbeds">[B, S, D] float tensor to copy from.</param>
        /// <param name="extraCapacity">
        /// Number of additional sequence slots to pre-allocate. Clamped to at least 32.
        /// </param>
        public GrowableEmbeds(OrtValue initialEmbeds, int extraCapacity)
        {
            var info = initialEmbeds.GetTensorTypeAndShape();
            _batch = (int)info.Shape[0];
            _used = (int)info.Shape[1];
            _dim = (int)info.Shape[2];
            _cap = _used + Math.Max(extraCapacity, 32);
            _buf = new float[_batch * _cap * _dim];

            var src = initialEmbeds.GetTensorDataAsSpan<float>();
            if (_batch == 1)
            {
                src.CopyTo(_buf.AsSpan(0, _used * _dim));
            }
            else
            {
                int srcStride = _used * _dim;
                int dstStride = _cap * _dim;
                for (int b = 0; b < _batch; b++)
                    src.Slice(b * srcStride, srcStride)
                       .CopyTo(_buf.AsSpan(b * dstStride, srcStride));
            }
        }

        /// <summary>
        /// Appends a [B, 1, D] frame to each batch element.
        /// </summary>
        /// <param name="frame">
        /// Flat float span of length B*D representing one frame per batch element.
        /// </param>
        public void AppendFrame(ReadOnlySpan<float> frame)
        {
            EnsureCapacity(_used + 1);
            for (int b = 0; b < _batch; b++)
                frame.Slice(b * _dim, _dim)
                     .CopyTo(_buf.AsSpan((b * _cap + _used) * _dim, _dim));
            _used++;
        }

        /// <summary>
        /// Creates an <see cref="OrtValue"/> of shape [B, <see cref="Length"/>, D].
        /// <para>
        /// B=1: zero-copy view — pins the managed array. O(1).
        /// </para>
        /// <para>
        /// B&gt;1: ORT-allocated compacted copy. O(B * Length * D).
        /// </para>
        /// Caller must dispose the returned value before the next
        /// <see cref="AppendFrame"/> call.
        /// </summary>
        public OrtValue CreateView()
        {
            if (_batch == 1)
                return OrtValue.CreateTensorValueFromMemory<float>(OrtMemoryInfo.DefaultInstance,
                    _buf.AsMemory(0, _used * _dim), [1, _used, _dim]);

            var ort = OrtTensor.AllocFloat([_batch, _used, _dim]);
            var dst = ort.GetTensorMutableDataAsSpan<float>();
            int usedStride = _used * _dim;
            int capStride = _cap * _dim;
            for (int b = 0; b < _batch; b++)
                _buf.AsSpan(b * capStride, usedStride)
                    .CopyTo(dst.Slice(b * usedStride, usedStride));
            return ort;
        }

        private void EnsureCapacity(int needed)
        {
            if (needed <= _cap) return;
            int newCap = Math.Max(_cap * 2, needed);
            var newBuf = new float[_batch * newCap * _dim];
            int oldStride = _cap * _dim;
            int newStride = newCap * _dim;
            int usedStride = _used * _dim;
            for (int b = 0; b < _batch; b++)
                Array.Copy(_buf, b * oldStride, newBuf, b * newStride, usedStride);
            _buf = newBuf;
            _cap = newCap;
        }
    }
}
