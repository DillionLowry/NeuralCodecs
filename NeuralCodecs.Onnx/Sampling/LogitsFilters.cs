using System.Numerics.Tensors;

namespace NeuralCodecs.Onnx.Sampling;

/// <summary>
/// Reusable buffers for the single-row operations in <see cref="LogitsFilters"/>. Each buffer is
/// reallocated only when the vocabulary size changes.
/// </summary>
internal sealed class RowBuffers
{
    private float[] _values = [];
    private float[] _probabilities = [];
    private double[] _exponentials = [];
    private int[] _indices = [];
    private bool[] _allowed = [];

    public float[] Values(int length) => Ensure(ref _values, length);

    public float[] Probabilities(int length) => Ensure(ref _probabilities, length);

    public double[] Exponentials(int length) => Ensure(ref _exponentials, length);

    public bool[] Allowed(int length) => Ensure(ref _allowed, length);

    /// <summary>
    /// Returns the identity permutation 0..length-1.
    /// </summary>
    public int[] Indices(int length)
    {
        var indices = Ensure(ref _indices, length);
        for (int i = 0; i < length; i++)
            indices[i] = i;
        return indices;
    }

    private static T[] Ensure<T>(ref T[] buffer, int length)
    {
        if (buffer.Length != length)
            buffer = new T[length];
        return buffer;
    }
}

/// <summary>
/// Single-row logits filters and sampling with the semantics of the Hugging Face logits warpers.
/// Filtered tokens are set to negative infinity.
/// </summary>
internal static class LogitsFilters
{
    /// <summary>
    /// Divides the logits by <paramref name="temperature"/>. Values at or below 0, and 1, leave them unchanged.
    /// </summary>
    public static void ApplyTemperature(Span<float> logits, float temperature)
    {
        if (temperature <= 0 || Math.Abs(temperature - 1.0f) < 1e-6f)
            return;

        TensorPrimitives.Divide(logits, temperature, logits);
    }

    /// <summary>
    /// Keeps the logits at or above the <paramref name="topK"/>-th largest value, so ties at the
    /// threshold are kept. Zero or less, or a value of at least the row length, keeps every token.
    /// </summary>
    public static void ApplyTopK(Span<float> logits, int topK, RowBuffers buffers)
    {
        if (topK <= 0 || topK >= logits.Length)
            return;

        var work = buffers.Values(logits.Length);
        logits.CopyTo(work);
        var threshold = KthLargest(work, topK);

        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] < threshold)
                logits[i] = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// Keeps the smallest set of most likely tokens whose probabilities add up to at least
    /// <paramref name="topP"/>, including the token that crosses it. One or more keeps every token.
    /// </summary>
    public static void ApplyTopP(Span<float> logits, float topP, RowBuffers buffers)
    {
        if (topP >= 1.0f)
            return;

        var vocabSize = logits.Length;
        float maxLogit = TensorPrimitives.Max(logits);

        // The sum is accumulated in double precision so seeded runs stay reproducible.
        double expSum = 0;
        var probs = buffers.Probabilities(vocabSize);
        for (int i = 0; i < vocabSize; i++)
        {
            probs[i] = (float)Math.Exp(logits[i] - maxLogit);
            expSum += probs[i];
        }
        TensorPrimitives.Divide(probs, (float)expSum, probs);

        var indices = buffers.Indices(vocabSize);
        Array.Sort(indices, (a, b) => probs[b].CompareTo(probs[a]));

        float cumProb = 0f;
        int cutoffIdx = vocabSize - 1;
        for (int i = 0; i < vocabSize; i++)
        {
            cumProb += probs[indices[i]];
            if (cumProb >= topP)
            {
                cutoffIdx = i;
                break;
            }
        }

        var allowed = buffers.Allowed(vocabSize);
        Array.Clear(allowed);
        for (int i = 0; i <= cutoffIdx; i++)
            allowed[indices[i]] = true;

        for (int i = 0; i < vocabSize; i++)
        {
            if (!allowed[i])
                logits[i] = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// Removes tokens whose probability is below <paramref name="minP"/> times the largest
    /// probability. In log space that is every logit below <c>max + ln(minP)</c>. Zero or less
    /// keeps every token.
    /// </summary>
    public static void ApplyMinP(Span<float> logits, float minP)
    {
        if (minP <= 0f)
            return;

        var threshold = TensorPrimitives.Max(logits) + MathF.Log(minP);
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] < threshold)
                logits[i] = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// Samples a token index from the softmax of the logits. The softmax is computed in double precision.
    /// </summary>
    /// <returns>The sampled index, or null when no logit is finite (every token was filtered, or the logits are NaN).</returns>
    public static int? SampleMultinomial(ReadOnlySpan<float> logits, Random random, RowBuffers buffers)
    {
        var vocabSize = logits.Length;
        float maxLogit = TensorPrimitives.Max(logits);
        if (!float.IsFinite(maxLogit))
            return null;

        var exponentials = buffers.Exponentials(vocabSize);
        double expSum = 0;
        int lastCandidate = 0;
        for (int i = 0; i < vocabSize; i++)
        {
            exponentials[i] = Math.Exp(logits[i] - maxLogit);
            expSum += exponentials[i];
            if (exponentials[i] > 0)
                lastCandidate = i;
        }

        var sample = random.NextDouble();
        double cumProb = 0;

        for (int i = 0; i < vocabSize; i++)
        {
            cumProb += exponentials[i] / expSum;
            if (sample <= cumProb)
                return i;
        }

        // Rounding left the cumulative sum below the sample, so return the last token that had nonzero probability.
        return lastCandidate;
    }

    /// <summary>
    /// Returns the k-th largest value in <paramref name="buffer"/>, reordering it. Uses a Hoare
    /// partition quickselect: average O(n), worst case O(n²).
    /// </summary>
    private static float KthLargest(Span<float> buffer, int k)
    {
        // The k-th largest value is at index n-k in ascending order.
        int lo = 0, hi = buffer.Length - 1, target = buffer.Length - k;
        while (lo < hi)
        {
            float pivot = buffer[lo + (hi - lo) / 2];
            int l = lo, r = hi;
            while (l <= r)
            {
                while (buffer[l] < pivot) l++;
                while (buffer[r] > pivot) r--;
                if (l <= r) { (buffer[l], buffer[r]) = (buffer[r], buffer[l]); l++; r--; }
            }
            if (r < target) lo = l;
            if (l > target) hi = r;
            if (r < target || l > target) continue;
            break;
        }
        return buffer[target];
    }
}
