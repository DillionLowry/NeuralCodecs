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
        /// Copies float data from OrtValue to a new managed array.
        /// Use this method only when a float[] is needed. Prefer span methods otherwise.
        /// </summary>
        /// <param name="v">OrtValue.</param>
        /// <returns>New float array with copied data.</returns>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Span<long> MutableLongSpan(OrtValue v) => v.GetTensorMutableDataAsSpan<long>();

        public static float[] CopyFloatData(OrtValue v)
        {
            var span = v.GetTensorDataAsSpan<float>();
            var arr = new float[span.Length];
            span.CopyTo(arr);
            return arr;
        }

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

        public static OrtValue CloneFloat(OrtValue src, long[] shape)
        {
            var dst = AllocFloat(shape);
            src.GetTensorDataAsSpan<float>()
               .CopyTo(dst.GetTensorMutableDataAsSpan<float>());
            return dst;
        }

        public static OrtValue CloneLong(OrtValue src)
        {
            var info = src.GetTensorTypeAndShape();
            var dst = AllocLong(info.Shape);
            src.GetTensorDataAsSpan<long>()
               .CopyTo(dst.GetTensorMutableDataAsSpan<long>());
            return dst;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int Idx2(int b, int v, int V) => b * V + v;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int Idx3(int b, int s, int d, int S, int D) => b * S * D + s * D + d;
    }
}