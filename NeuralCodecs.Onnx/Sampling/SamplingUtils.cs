using Microsoft.ML.OnnxRuntime;
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Sampling
{
    /// <summary>
    /// Sampling utilities for token selection including softmax, top-k, top-p filtering.
    /// </summary>
    public static class SamplingUtils
    {
        /// <summary>
        /// Computes softmax in-place over logits for each batch element.
        /// </summary>
        /// <param name="logits">Flat logits array [B*V]. Modified in-place.</param>
        /// <param name="B">Batch size.</param>
        /// <param name="V">Vocabulary size.</param>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static void SoftmaxInPlace(Span<float> logits, int B, int V)
        {
            for (int b = 0; b < B; b++)
            {
                var row = logits.Slice(b * V, V);

                float max = float.NegativeInfinity;
                for (int i = 0; i < V; i++) if (row[i] > max) max = row[i];

                float sum = 0f;
                for (int i = 0; i < V; i++) { row[i] = MathF.Exp(row[i] - max); sum += row[i]; }

                // Vectorised scale pass
                float inv = 1f / sum;
                var vInv = new Vector<float>(inv);
                int vi = 0;
                int vLen = Vector<float>.Count;
                for (; vi <= V - vLen; vi += vLen)
                {
                    var v = new Vector<float>(row[vi..]);
                    (v * vInv).CopyTo(row[vi..]);
                }
                for (; vi < V; vi++) row[vi] *= inv;
            }
        }

        /// <summary>
        /// Suppresses specified tokens by setting their logits to -1e9.
        /// </summary>
        /// <param name="logits">Flat logits array [B*V]. Modified in-place.</param>
        /// <param name="B">Batch size.</param>
        /// <param name="V">Vocabulary size.</param>
        /// <param name="suppressTokens">Token IDs to suppress.</param>
        public static void ApplySuppressTokens(Span<float> logits, int B, int V, int[]? suppressTokens)
        {
            if (suppressTokens == null || suppressTokens.Length == 0) return;
            foreach (var tok in suppressTokens)
            {
                if ((uint)tok >= (uint)V) continue;
                for (int b = 0; b < B; b++)
                    logits[b * V + tok] = -1e9f;
            }
        }

        /// <summary>
        /// Applies repetition penalty to reduce likelihood of repeating tokens.
        /// </summary>
        /// <param name="logits">Flat logits array [B*V]. Modified in-place.</param>
        /// <param name="B">Batch size.</param>
        /// <param name="V">Vocabulary size.</param>
        /// <param name="tokenHist">Flat token history [B*T].</param>
        /// <param name="T">History length per batch.</param>
        /// <param name="penalty">Repetition penalty (>1 reduces repeats). Exactly 1 is a no-op.</param>
        /// <remarks>
        /// Each distinct token in a row's history is penalized once, however often it repeats.
        /// Tokens outside [0, V) are ignored.
        /// </remarks>
        public static void ApplyRepetitionPenalty(
            Span<float> logits, int B, int V,
            ReadOnlySpan<long> tokenHist, int T,
            float penalty)
        {
            if (T == 0 || penalty == 1f) return;

            // One bit per vocabulary entry marks tokens already penalized in the current row.
            int words = (V + 63) >> 6;
            ulong[] rented = ArrayPool<ulong>.Shared.Rent(words);
            try
            {
                var seen = rented.AsSpan(0, words);
                for (int b = 0; b < B; b++)
                {
                    seen.Clear();
                    var hist = tokenHist.Slice(b * T, T);
                    int off = b * V;
                    foreach (var tok in hist)
                    {
                        if ((ulong)tok >= (ulong)V) continue;
                        int t = (int)tok;
                        ulong mask = 1UL << (t & 63);
                        ref ulong word = ref seen[t >> 6];
                        if ((word & mask) != 0) continue;
                        word |= mask;

                        int i = off + t;
                        float s = logits[i];
                        logits[i] = s >= 0f ? s / penalty : s * penalty;
                    }
                }
            }
            finally
            {
                ArrayPool<ulong>.Shared.Return(rented);
            }
        }

        /// <summary>
        /// Applies top-k and top-p filtering to logits, zeroing out low-probability tokens.
        /// </summary>
        /// <param name="logits">Flat logits array [B*V]. Modified in-place.</param>
        /// <param name="B">Batch size.</param>
        /// <param name="V">Vocabulary size.</param>
        /// <param name="topK">Top-k value (0 to disable).</param>
        /// <param name="topP">Top-p (nucleus) value (1.0 to disable).</param>
        /// <param name="scratch">Pre-allocated scratch buffers for filtering.</param>
        public static void TopKTopPFilterInPlace(
            Span<float> logits, int B, int V,
            int topK, float topP,
            SamplingScratch scratch)
        {
            var rowCopy = scratch.RowCopy.AsSpan(0, V);
            var indices = scratch.Indices;

            for (int b = 0; b < B; b++)
            {
                var row = logits.Slice(b * V, V);

                if (topK > 0 && topK < V)
                {
                    // Quickselect uses average O(V) time instead of sorting in O(V log V) time.
                    row.CopyTo(rowCopy);
                    float thresh = KthLargest(rowCopy, V, topK);
                    for (int v = 0; v < V; v++)
                        if (row[v] < thresh) row[v] = -1e9f;
                }

                if (topP < 1f)
                {
                    for (int v = 0; v < V; v++) indices[v] = v;

                    row.CopyTo(rowCopy);
                    var rowArr = scratch.RowCopy;

                    // The cached comparer avoids allocating a lambda on each top-p call.
                    Array.Sort(indices, 0, V, scratch.DescendingByRowCopy);

                    float max = rowArr[indices[0]];
                    float psum = 0f;
                    for (int i = 0; i < V; i++)
                    {
                        float p = MathF.Exp(rowArr[indices[i]] - max);
                        rowArr[i] = p;
                        psum += p;
                    }
                    float inv = 1f / psum, cum = 0f;
                    for (int i = 0; i < V; i++)
                    {
                        cum += rowArr[i] * inv;
                        if (cum > topP && i > 0)
                        {
                            for (int j = i; j < V; j++)
                                row[indices[j]] = -1e9f;
                            break;
                        }
                    }
                }
            }
        }

        /// <summary>
        /// Returns the k-th largest value in <paramref name="buf"/>.
        /// Uses an introselect-style partition and mutates <paramref name="buf"/>.
        /// The average complexity is O(n). The worst-case complexity is O(n²).
        /// </summary>
        private static float KthLargest(Span<float> buf, int n, int k)
        {
            // The k-th largest value is at index n-k in ascending order.
            int lo = 0, hi = n - 1, target = n - k;
            while (lo < hi)
            {
                float pivot = buf[lo + (hi - lo) / 2];
                int l = lo, r = hi;
                while (l <= r)
                {
                    while (buf[l] < pivot) l++;
                    while (buf[r] > pivot) r--;
                    if (l <= r) { (buf[l], buf[r]) = (buf[r], buf[l]); l++; r--; }
                }
                if (r < target) lo = l;
                if (l > target) hi = r;
                if (r < target || l > target) continue;
                break;
            }
            return buf[target];
        }

        /// <summary>
        /// Samples the next token for each batch row. Result is written into
        /// <paramref name="scratch"/>.TokenResult (pre-allocated, no per-call heap alloc).
        /// Callers must not hold the returned span across another call on the same scratch.
        /// </summary>
        public static long[] SampleNextToken(
            OrtValue logitsOrt,
            int B, int S, int V,
            OrtValue? histOrt,
            int T,
            float repetitionPenalty,
            int[]? suppressTokens,
            bool doSample, int topK, float topP, float temperature,
            SamplingScratch scratch,
            Random rng)
        {
            scratch.EnsureCapacity(B, V);
            if (temperature <= 0f) temperature = 1f;
            float invTemp = 1f / temperature;

            var logitsSrc = logitsOrt.GetTensorDataAsSpan<float>();
            var scaled = scratch.ScaledSpan;

            for (int b = 0; b < B; b++)
            {
                var src = logitsSrc.Slice((b * S + S - 1) * V, V);
                var dst = scaled.Slice(b * V, V);
                for (int i = 0; i < V; i++) dst[i] = src[i] * invTemp;
            }

            ApplySuppressTokens(scaled, B, V, suppressTokens);

            if (histOrt != null && T > 0 && repetitionPenalty != 1f)
                ApplyRepetitionPenalty(scaled, B, V,
                    histOrt.GetTensorDataAsSpan<long>(), T, repetitionPenalty);

            var result = scratch.EnsureTokenResult(B);

            if (!doSample)
            {
                for (int b = 0; b < B; b++)
                {
                    var row = scaled.Slice(b * V, V);
                    int best = 0; float bestVal = row[0];
                    for (int v = 1; v < V; v++)
                        if (row[v] > bestVal) { bestVal = row[v]; best = v; }
                    result[b] = best;
                }
                return result;
            }

            TopKTopPFilterInPlace(scaled, B, V, topK, topP, scratch);
            SoftmaxInPlace(scaled, B, V);

            for (int b = 0; b < B; b++)
            {
                var row = scaled.Slice(b * V, V);
                float rowSum = 0f; bool valid = false;
                for (int i = 0; i < V; i++)
                {
                    float v = row[i];
                    if (float.IsFinite(v)) { valid = true; rowSum += v; }
                }

                result[b] = (!valid || rowSum <= 0f)
                    ? Argmax(row)
                    : SampleRow(row, rowSum, rng);
            }
            return result;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int Argmax(Span<float> row)
        {
            int best = 0; float bestVal = row[0];
            for (int v = 1; v < row.Length; v++)
                if (row[v] > bestVal) { bestVal = row[v]; best = v; }
            return best;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int SampleRow(Span<float> probs, float sum, Random rng)
        {
            float val = (float)rng.NextDouble() * sum;
            float cum = 0f;
            for (int i = 0; i < probs.Length; i++)
            {
                cum += probs[i];
                if (val <= cum) return i;
            }
            return probs.Length - 1;
        }
    }
}