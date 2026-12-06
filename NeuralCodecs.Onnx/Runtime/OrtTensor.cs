using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Runtime
{
    /// <summary>
    /// Methods for creating and manipulating OrtValue tensors.
    /// Shape parameters use long[] to match ONNX Runtime conventions.
    /// </summary>
    public static class OrtTensor
    {
        /// <summary>Default CPU allocator for ORT tensor allocation.</summary>
        public static readonly OrtAllocator CpuAllocator = OrtAllocator.DefaultInstance;

        /// <summary>
        /// Creates an OrtValue from a float array with specified shape.
        /// Pins the managed array for the lifetime of the OrtValue.
        /// </summary>
        /// <param name="data">Float array to wrap.</param>
        /// <param name="shape">Tensor shape.</param>
        /// <returns>OrtValue wrapping the array.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static OrtValue FromFloat(float[] data, long[] shape)
            => OrtValue.CreateTensorValueFromMemory(data, shape);

        /// <summary>
        /// Creates an OrtValue from a long array with specified shape.
        /// Pins the managed array for the lifetime of the OrtValue.
        /// </summary>
        /// <param name="data">Long array to wrap.</param>
        /// <param name="shape">Tensor shape.</param>
        /// <returns>OrtValue wrapping the array.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static OrtValue FromLong(long[] data, long[] shape)
            => OrtValue.CreateTensorValueFromMemory(data, shape);

        /// <summary>
        /// Creates a 1D OrtValue from a long array.
        /// </summary>
        /// <param name="data">Long array.</param>
        /// <returns>1D OrtValue.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static OrtValue FromLong1D(long[] data)
            => OrtValue.CreateTensorValueFromMemory(data, [data.Length]);

        /// <summary>
        /// Creates a scalar OrtValue containing a single long value.
        /// Allocates on the ORT side for this scalar.
        /// </summary>
        /// <param name="value">Scalar value.</param>
        /// <returns>Scalar OrtValue [1].</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static OrtValue ScalarLong(long value)
        {
            // Allocating an ORT tensor avoids pinning a managed long[] for a scalar.
            var v = OrtValue.CreateAllocatedTensorValue(CpuAllocator, TensorElementType.Int64, [1]);
            v.GetTensorMutableDataAsSpan<long>()[0] = value;
            return v;
        }

        /// <summary>
        /// Allocates a float tensor via ORT allocator.
        /// </summary>
        /// <param name="shape">Tensor shape.</param>
        /// <returns>OrtValue with uninitialized float data.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static OrtValue AllocFloat(long[] shape)
            => OrtValue.CreateAllocatedTensorValue(CpuAllocator, TensorElementType.Float, shape);

        /// <summary>
        /// Allocates a long tensor via ORT allocator.
        /// </summary>
        /// <param name="shape">Tensor shape.</param>
        /// <returns>OrtValue with uninitialized long data.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static OrtValue AllocLong(long[] shape)
            => OrtValue.CreateAllocatedTensorValue(CpuAllocator, TensorElementType.Int64, shape);

        /// <summary>
        /// Allocates an int tensor via ORT allocator.
        /// </summary>
        /// <param name="shape">Tensor shape.</param>
        /// <returns>OrtValue with uninitialized int data.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static OrtValue AllocInt(long[] shape)
            => OrtValue.CreateAllocatedTensorValue(CpuAllocator, TensorElementType.Int32, shape);

        /// <summary>
        /// Gets tensor shape, disposing the type-info wrapper immediately.
        /// Prefer calling this once and caching rather than repeatedly.
        /// </summary>
        /// <param name="v">OrtValue tensor.</param>
        /// <returns>Shape array.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static long[] GetShape(OrtValue v)
        {
            var info = v.GetTensorTypeAndShape();
            return info.Shape;
        }

        /// <summary>
        /// Gets 2D tensor dimensions (d0, d1) and disposes type-info in one call.
        /// Prefer calling once and caching rather than repeatedly.
        /// </summary>
        /// <param name="v">2D OrtValue.</param>
        /// <returns>Dimensions (d0, d1).</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static (long d0, long d1) Shape2D(OrtValue v)
        {
            var info = v.GetTensorTypeAndShape();
            var s = info.Shape;
            return (s[0], s[1]);
        }

        /// <summary>
        /// Gets 3D tensor dimensions (d0, d1, d2).
        /// </summary>
        /// <param name="v">3D OrtValue.</param>
        /// <returns>Dimensions (d0, d1, d2).</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static (long d0, long d1, long d2) Shape3D(OrtValue v)
        {
            var info = v.GetTensorTypeAndShape();
            var s = info.Shape;
            return (s[0], s[1], s[2]);
        }

        /// <summary>
        /// Gets read-only float span from OrtValue without copying.
        /// </summary>
        /// <param name="v">OrtValue.</param>
        /// <returns>Float span.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ReadOnlySpan<float> FloatSpan(OrtValue v) => v.GetTensorDataAsSpan<float>();

        /// <summary>
        /// Gets read-only long span from OrtValue without copying.
        /// </summary>
        /// <param name="v">OrtValue.</param>
        /// <returns>Long span.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ReadOnlySpan<long> LongSpan(OrtValue v) => v.GetTensorDataAsSpan<long>();

        /// <summary>
        /// Gets mutable float span from OrtValue.
        /// </summary>
        /// <param name="v">OrtValue.</param>
        /// <returns>Mutable float span.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Span<float> MutableFloatSpan(OrtValue v) => v.GetTensorMutableDataAsSpan<float>();

        /// <summary>
        /// Gets mutable long span from OrtValue.
        /// </summary>
        /// <param name="v">OrtValue.</param>
        /// <returns>Mutable long span.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Span<long> MutableLongSpan(OrtValue v) => v.GetTensorMutableDataAsSpan<long>();

        /// <summary>
        /// Copies float data from OrtValue to a new managed array.
        /// Use this method only when a float[] is needed. Prefer span methods otherwise.
        /// </summary>
        /// <param name="v">OrtValue.</param>
        /// <returns>New float array with copied data.</returns>
        public static float[] CopyFloatData(OrtValue v)
        {
            var span = v.GetTensorDataAsSpan<float>();
            var arr = new float[span.Length];
            span.CopyTo(arr);
            return arr;
        }

        /// <summary>
        /// Copies long data from OrtValue to a new managed array.
        /// </summary>
        /// <param name="v">OrtValue.</param>
        /// <returns>New long array with copied data.</returns>
        public static long[] CopyLongData(OrtValue v)
        {
            var span = v.GetTensorDataAsSpan<long>();
            var arr = new long[span.Length];
            span.CopyTo(arr);
            return arr;
        }

        /// <summary>
        /// Allocates a new ORT-owned buffer of the same shape and copies src into it.
        /// Reads shape once and copies through a mutable span. This creates no managed array.
        /// </summary>
        public static OrtValue CloneFloat(OrtValue src)
        {
            var info = src.GetTensorTypeAndShape();
            var dst = AllocFloat(info.Shape);
            src.GetTensorDataAsSpan<float>()
               .CopyTo(dst.GetTensorMutableDataAsSpan<float>());
            return dst;
        }

        /// <summary>
        /// Allocates a new ORT-owned buffer with <paramref name="shape"/> and copies src into it.
        /// The shape must hold the same number of elements as src.
        /// </summary>
        public static OrtValue CloneFloat(OrtValue src, long[] shape)
        {
            var dst = AllocFloat(shape);
            src.GetTensorDataAsSpan<float>()
               .CopyTo(dst.GetTensorMutableDataAsSpan<float>());
            return dst;
        }

        /// <summary>
        /// Allocates a new ORT-owned buffer of the same shape and copies src into it.
        /// </summary>
        public static OrtValue CloneLong(OrtValue src)
        {
            var info = src.GetTensorTypeAndShape();
            var dst = AllocLong(info.Shape);
            src.GetTensorDataAsSpan<long>()
               .CopyTo(dst.GetTensorMutableDataAsSpan<long>());
            return dst;
        }

        /// <summary>
        /// Element-wise add of two identically-shaped float OrtValues into a new ORT-allocated value.
        /// </summary>
        /// <exception cref="ArgumentException">The shapes differ.</exception>
        public static OrtValue Add(OrtValue a, OrtValue b)
        {
            var shape = a.GetTensorTypeAndShape().Shape;
            var otherShape = b.GetTensorTypeAndShape().Shape;
            if (!shape.AsSpan().SequenceEqual(otherShape))
            {
                throw new ArgumentException(
                    $"Cannot add tensors of shape [{string.Join(", ", shape)}] and [{string.Join(", ", otherShape)}].", nameof(b));
            }

            var dst = AllocFloat(shape);
            var aSpan = a.GetTensorDataAsSpan<float>();
            var bSpan = b.GetTensorDataAsSpan<float>();
            var dstSpan = dst.GetTensorMutableDataAsSpan<float>();
            for (int i = 0; i < dstSpan.Length; i++)
                dstSpan[i] = aSpan[i] + bSpan[i];
            return dst;
        }

        /// <summary>
        /// Concatenates [B, S, D] float OrtValues along axis 1 into a new ORT-allocated value. For
        /// N ≤ 16 uses stackalloc to avoid heap allocation of the metadata array. The caller is
        /// responsible for disposing the returned OrtValue.
        /// </summary>
        /// <exception cref="ArgumentException">A part is not rank 3, or its batch or width differs from the first part.</exception>
        public static OrtValue ConcatSeq(ReadOnlySpan<OrtValue> parts)
        {
            if (parts.Length == 1) return CloneFloat(parts[0]);

            // Use stackalloc for typical sub-group counts. Use heap allocation for larger inputs.
            const int StackThreshold = 16;
            int n = parts.Length;

            Span<int> seqLens = n <= StackThreshold ? stackalloc int[n] : new int[n];
            var (B, totalS, D) = ReadConcatShapes(parts, seqLens);
            var dst = AllocFloat([B, totalS, D]);
            var dstSpan = dst.GetTensorMutableDataAsSpan<float>();
            int seqOff = 0;
            for (int p = 0; p < n; p++)
            {
                CopyAlongSeq(parts[p].GetTensorDataAsSpan<float>(), dstSpan, B, seqLens[p], seqOff, totalS, D);
                seqOff += seqLens[p];
            }
            return dst;
        }

        /// <inheritdoc cref="ConcatSeq(ReadOnlySpan{OrtValue})"/>
        public static OrtValue ConcatSeq(IReadOnlyList<OrtValue> parts)
        {
            if (parts.Count == 1)
                return CloneFloat(parts[0]);

            var array = parts as OrtValue[] ?? [.. parts];
            return ConcatSeq(new ReadOnlySpan<OrtValue>(array));
        }


        /// <summary>
        /// Reads the [B, S, D] shape of each part into <paramref name="seqLens"/> and checks that B
        /// and D agree.
        /// </summary>
        private static (int B, int TotalS, int D) ReadConcatShapes(ReadOnlySpan<OrtValue> parts, Span<int> seqLens)
        {
            int totalS = 0, B = 0, D = 0;
            for (int p = 0; p < parts.Length; p++)
            {
                var shape = parts[p].GetTensorTypeAndShape().Shape;
                if (shape.Length != 3)
                    throw new ArgumentException($"Part {p} has rank {shape.Length}; expected [B, S, D].", nameof(parts));
                if (p == 0) { B = (int)shape[0]; D = (int)shape[2]; }
                else if (shape[0] != B || shape[2] != D)
                    throw new ArgumentException(
                        $"Part {p} has shape [{string.Join(", ", shape)}], which does not match batch {B} and width {D}.", nameof(parts));
                seqLens[p] = (int)shape[1];
                totalS += seqLens[p];
            }
            return (B, totalS, D);
        }

        /// <summary>
        /// Copies a [B, S, D] source into rows [seqOff, seqOff + S) of a [B, totalS, D] destination.
        /// </summary>
        private static void CopyAlongSeq(ReadOnlySpan<float> src, Span<float> dst, int B, int S, int seqOff, int totalS, int D)
        {
            int rowLen = S * D;
            for (int b = 0; b < B; b++)
                src.Slice(b * rowLen, rowLen).CopyTo(dst.Slice((b * totalS + seqOff) * D, rowLen));
        }


        /// <summary>
        /// Slices rows [startSeq, endSeq) from a [B, totalS, D] OrtValue.
        /// It reads the shape once and copies once per batch item.
        /// </summary>
        public static OrtValue SliceSeq(OrtValue src, int startSeq, int endSeq)
        {
            var info = src.GetTensorTypeAndShape();
            var shape = info.Shape;
            int B = (int)shape[0], totalS = (int)shape[1], D = (int)shape[2];
            int outS = endSeq - startSeq;
            int rowLen = outS * D;

            var dst = AllocFloat([B, outS, D]);
            var srcSpan = src.GetTensorDataAsSpan<float>();
            var dstSpan = dst.GetTensorMutableDataAsSpan<float>();

            for (int b = 0; b < B; b++)
            {
                srcSpan.Slice(b * totalS * D + startSeq * D, rowLen)
                       .CopyTo(dstSpan.Slice(b * rowLen, rowLen));
            }

            return dst;
        }

        /// <summary>
        /// Repeats a [B, 1, D] OrtValue along axis 1 to produce [B, times, D].
        /// It reads the shape once and uses a fixed-size source slice in the inner loop.
        /// </summary>
        public static OrtValue RepeatSeq(OrtValue frame, int times)
        {
            var info = frame.GetTensorTypeAndShape();
            var shape = info.Shape;
            int B = (int)shape[0], D = (int)shape[2];

            var dst = AllocFloat([B, times, D]);
            var srcSpan = frame.GetTensorDataAsSpan<float>();
            var dstSpan = dst.GetTensorMutableDataAsSpan<float>();

            for (int b = 0; b < B; b++)
            {
                var srcRow = srcSpan.Slice(b * D, D);
                int baseOff = b * times * D;
                for (int t = 0; t < times; t++)
                    srcRow.CopyTo(dstSpan.Slice(baseOff + t * D, D));
            }
            return dst;
        }

        /// <summary>Flat index of [b, v] in a row-major [B, V] tensor.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int Idx2(int b, int v, int V) => b * V + v;

        /// <summary>Flat index of [b, s, d] in a row-major [B, S, D] tensor.</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int Idx3(int b, int s, int d, int S, int D) => b * S * D + s * D + d;
    }
}