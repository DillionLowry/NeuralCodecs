using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Zero-copy operations on OrtValue tensors. All operations work directly on native memory
    /// without intermediate allocations except for the final result buffer.
    /// </summary>
    public static class OrtValueOps
    {
        /// <summary>
        /// Concatenate two OrtValues along sequence dimension (axis=1).
        /// Shape: [batch, seqA, dim] + [batch, seqB, dim] → [batch, seqA+seqB, dim]
        /// </summary>
        public static OrtValue ConcatAlongSeq(OrtValue a, OrtValue b)
        {
            var shapeA = a.GetTensorTypeAndShape();
            var shapeB = b.GetTensorTypeAndShape();
            int batch = (int)shapeA.Shape[0];
            int seqA = (int)shapeA.Shape[1];
            int seqB = (int)shapeB.Shape[1];
            int dim = (int)shapeA.Shape[2];

            var spanA = a.GetTensorDataAsSpan<float>();
            var spanB = b.GetTensorDataAsSpan<float>();
            var result = new float[batch * (seqA + seqB) * dim];

            for (int i = 0; i < batch; i++)
            {
                int dstOffset = i * (seqA + seqB) * dim;
                spanA.Slice(i * seqA * dim, seqA * dim)
                    .CopyTo(result.AsSpan(dstOffset, seqA * dim));
                spanB.Slice(i * seqB * dim, seqB * dim)
                    .CopyTo(result.AsSpan(dstOffset + seqA * dim, seqB * dim));
            }

            return OrtValue.CreateTensorValueFromMemory(result,
                [batch, seqA + seqB, dim]);
        }

        /// <summary>
        /// Concatenate multiple OrtValues along sequence dimension (axis=1).
        /// All inputs must have same batch size and hidden dimension.
        /// </summary>
        public static OrtValue ConcatAlongSeq(params OrtValue[] values)
        {
            if (values.Length == 0)
                throw new ArgumentException("At least one value required");
            if (values.Length == 1)
                return values[0];

            var result = values[0];
            for (int i = 1; i < values.Length; i++)
            {
                var next = ConcatAlongSeq(result, values[i]);
                if (i > 1) result.Dispose();
                result = next;
            }
            return result;
        }

        /// <summary>
        /// Element-wise addition: result = a + b.
        /// Both tensors must have identical shapes.
        /// </summary>
        public static OrtValue Add(OrtValue a, OrtValue b)
        {
            var shape = a.GetTensorTypeAndShape();
            var spanA = a.GetTensorDataAsSpan<float>();
            var spanB = b.GetTensorDataAsSpan<float>();

            var result = new float[spanA.Length];
            for (int i = 0; i < result.Length; i++)
                result[i] = spanA[i] + spanB[i];

            return OrtValue.CreateTensorValueFromMemory(result, shape.Shape);
        }

        /// <summary>
        /// In-place element-wise addition: target += source.
        /// Zero allocation - mutates target's underlying memory.
        /// Both tensors must have identical shapes.
        /// </summary>
        public static void AddInPlace(OrtValue target, OrtValue source)
        {
            var targetSpan = target.GetTensorMutableDataAsSpan<float>();
            var sourceSpan = source.GetTensorDataAsSpan<float>();

            if (targetSpan.Length != sourceSpan.Length)
                throw new ArgumentException("Tensors must have same total size");

            for (int i = 0; i < targetSpan.Length; i++)
                targetSpan[i] += sourceSpan[i];
        }

        /// <summary>
        /// Slice along sequence dimension (axis=1).
        /// Shape: [batch, seq, dim] → [batch, end-start, dim]
        /// </summary>
        public static OrtValue SliceSeq(OrtValue arr, int start, int end)
        {
            var shape = arr.GetTensorTypeAndShape();

            if (shape.Shape.Length != 3)
                throw new ArgumentException($"Expected 3D tensor, got {shape.Shape.Length}D tensor with shape [{string.Join(", ", shape.Shape)}]");

            int batch = (int)shape.Shape[0];
            int origSeq = (int)shape.Shape[1];
            int dim = (int)shape.Shape[2];

            if (start < 0)
                throw new ArgumentOutOfRangeException(nameof(start), $"Start {start} cannot be negative");
            if (end > origSeq)
                throw new ArgumentOutOfRangeException(nameof(end), $"End {end} exceeds sequence length {origSeq}");
            if (start >= end)
                throw new ArgumentOutOfRangeException($"Start {start} must be less than end {end}");

            try
            {
                var span = arr.GetTensorDataAsSpan<float>();
                int newSeq = end - start;
                var result = new float[batch * newSeq * dim];

                // Validate span size
                long expectedSize = batch * origSeq * dim;
                if (span.Length != expectedSize)
                    throw new InvalidOperationException($"Span length {span.Length} doesn't match expected size {expectedSize} (batch={batch}, seq={origSeq}, dim={dim})");

                // Copy data for each batch element
                for (int b = 0; b < batch; b++)
                {
                    for (int s = 0; s < newSeq; s++)
                    {
                        int srcIdx = (b * origSeq + start + s) * dim;
                        int dstIdx = (b * newSeq + s) * dim;

                        // Safety check
                        if (srcIdx + dim > span.Length)
                            throw new IndexOutOfRangeException($"Source index {srcIdx} + {dim} exceeds span length {span.Length}");
                        if (dstIdx + dim > result.Length)
                            throw new IndexOutOfRangeException($"Dest index {dstIdx} + {dim} exceeds result length {result.Length}");

                        // Copy entire hidden dimension
                        span.Slice(srcIdx, dim).CopyTo(result.AsSpan(dstIdx, dim));
                    }
                }

                return OrtValue.CreateTensorValueFromMemory(result,
                    [batch, newSeq, dim]);
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException(
                    $"SliceSeq failed: shape=[{batch}, {origSeq}, {dim}], slice=[{start}:{end}]", ex);
            }
        }

        /// <summary>
        /// Slice single batch from [batch, seq, dim] → [1, seq, dim].
        /// Zero-copy when possible.
        /// </summary>
        public static OrtValue SliceBatch(OrtValue arr, int batchIdx)
        {
            var shape = arr.GetTensorTypeAndShape();
            int batch = (int)shape.Shape[0];
            int seq = (int)shape.Shape[1];
            int dim = (int)shape.Shape[2];

            if (batchIdx < 0 || batchIdx >= batch)
                throw new ArgumentOutOfRangeException(nameof(batchIdx));

            var span = arr.GetTensorDataAsSpan<float>();
            int offset = batchIdx * seq * dim;
            int length = seq * dim;

            var result = new float[length];
            span.Slice(offset, length).CopyTo(result);

            return OrtValue.CreateTensorValueFromMemory(result,
                [1, seq, dim]);
        }

        /// <summary>
        /// Repeat tensor along sequence dimension.
        /// Shape: [batch, seq, dim] → [batch, seq*times, dim]
        /// </summary>
        public static OrtValue Repeat(OrtValue arr, int times)
        {
            if (times <= 0)
                throw new ArgumentOutOfRangeException(nameof(times));
            if (times == 1)
                return arr;

            var shape = arr.GetTensorTypeAndShape();
            int batch = (int)shape.Shape[0];
            int origSeq = (int)shape.Shape[1];
            int dim = (int)shape.Shape[2];

            var span = arr.GetTensorDataAsSpan<float>();
            var result = new float[batch * origSeq * times * dim];

            for (int b = 0; b < batch; b++)
            {
                int srcOffset = b * origSeq * dim;
                for (int t = 0; t < times; t++)
                {
                    int dstOffset = b * (origSeq * times) * dim + t * origSeq * dim;
                    span.Slice(srcOffset, origSeq * dim)
                        .CopyTo(result.AsSpan(dstOffset, origSeq * dim));
                }
            }

            return OrtValue.CreateTensorValueFromMemory(result,
                [batch, origSeq * times, dim]);
        }

        /// <summary>
        /// Squeeze batch dimension: [1, seq, dim] → [seq, dim].
        /// Throws if batch dimension is not 1.
        /// </summary>
        public static float[,] Squeeze3DTo2D(OrtValue arr)
        {
            var shape = arr.GetTensorTypeAndShape();
            if (shape.Shape[0] != 1)
                throw new InvalidOperationException($"Can only squeeze batch dimension of 1, got {shape.Shape[0]}");

            int seq = (int)shape.Shape[1];
            int dim = (int)shape.Shape[2];
            var result = new float[seq, dim];
            var span = arr.GetTensorDataAsSpan<float>();

            unsafe
            {
                fixed (float* dst = result)
                {
                    span.CopyTo(new Span<float>(dst, span.Length));
                }
            }
            return result;
        }

        /// <summary>
        /// Clone an OrtValue (deep copy of data).
        /// </summary>
        public static OrtValue Clone(OrtValue source)
        {
            var shape = source.GetTensorTypeAndShape();
            var span = source.GetTensorDataAsSpan<float>();
            var copy = new float[span.Length];
            span.CopyTo(copy);
            return OrtValue.CreateTensorValueFromMemory(copy, shape.Shape);
        }

        /// <summary>
        /// Create OrtValue from 1D array with shape [batch, 1].
        /// </summary>
        public static OrtValue From1DTo2D(long[] arr)
        {
            var result = new long[arr.Length];
            Array.Copy(arr, result, arr.Length);
            return OrtValue.CreateTensorValueFromMemory(result, [arr.Length, 1]);
        }

        /// <summary>
        /// Create OrtValue from multidimensional array.
        /// </summary>
        public static OrtValue FromArray3D(float[,,] data)
        {
            int d0 = data.GetLength(0), d1 = data.GetLength(1), d2 = data.GetLength(2);
            var flat = new float[d0 * d1 * d2];
            Buffer.BlockCopy(data, 0, flat, 0, flat.Length * sizeof(float));
            return OrtValue.CreateTensorValueFromMemory(flat, [d0, d1, d2]);
        }

        /// <summary>
        /// Create OrtValue from 2D long array.
        /// </summary>
        public static OrtValue FromArray2DLong(long[,] data)
        {
            int d0 = data.GetLength(0), d1 = data.GetLength(1);
            var flat = new long[d0 * d1];
            Buffer.BlockCopy(data, 0, flat, 0, flat.Length * sizeof(long));
            return OrtValue.CreateTensorValueFromMemory(flat, [d0, d1]);
        }

        /// <summary>
        /// Get shape information without extracting data.
        /// </summary>
        public static (int batch, int seq, int dim) GetShape3D(OrtValue value)
        {
            var shape = value.GetTensorTypeAndShape();
            return ((int)shape.Shape[0], (int)shape.Shape[1], (int)shape.Shape[2]);
        }

        /// <summary>
        /// Get total element count.
        /// </summary>
        public static long GetElementCount(OrtValue value)
        {
            var shape = value.GetTensorTypeAndShape();
            long count = 1;
            for (int i = 0; i < shape.Shape.Length; i++)
                count *= shape.Shape[i];
            return count;
        }
    }
}