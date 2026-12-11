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
    private float[] _exponentials = [];
    private ulong[] _candidates = [];

    public float[] Values(int length) => Ensure(ref _values, length);

    public float[] Probabilities(int length) => Ensure(ref _probabilities, length);

    public float[] Exponentials(int length) => Ensure(ref _exponentials, length);

    public ulong[] Candidates(int length) => Ensure(ref _candidates, length);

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
        var probs = buffers.Probabilities(vocabSize);
        Softmax(logits, probs);

        // Only tokens with nonzero probability can be kept before the cutoff, so only they are
        // sorted. Tokens below (1 - topP) / vocabSize together hold less than 1 - topP, so the
        // cutoff is normally found among the tokens at or above that floor, which are the first
        // entries of the full order. If rounding leaves their total short, every nonzero token is
        // sorted. Each key holds the inverted bits of a positive probability above the token
        // index, so an ascending sort orders by descending probability, then ascending index.
        var candidates = buffers.Candidates(vocabSize);
        var floor = (1f - topP) / vocabSize;
        var sorted = SortCandidates(probs, floor, candidates);
        var cutoffIdx = FindCutoff(probs, sorted, topP);
        if (cutoffIdx < 0 && floor > 0f)
        {
            sorted = SortCandidates(probs, 0f, candidates);
            cutoffIdx = FindCutoff(probs, sorted, topP);
        }

        // Rounding kept the total below topP, so every token stays.
        if (cutoffIdx < 0)
            return;

        // Mark kept tokens by setting their probability to -1, then mask the rest.
        for (int i = 0; i <= cutoffIdx; i++)
            probs[(int)(uint)sorted[i]] = -1f;
        for (int i = 0; i < vocabSize; i++)
        {
            if (probs[i] != -1f)
                logits[i] = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// Writes the softmax of <paramref name="logits"/> to <paramref name="probabilities"/>.
    /// Filtered logits give zero.
    /// </summary>
    private static void Softmax(ReadOnlySpan<float> logits, Span<float> probabilities)
    {
        TensorPrimitives.Subtract(logits, TensorPrimitives.Max(logits), probabilities);
        TensorPrimitives.Exp(probabilities, probabilities);
        TensorPrimitives.Divide(probabilities, TensorPrimitives.Sum(probabilities), probabilities);
    }

    /// <summary>
    /// Sorts the keys of the tokens whose probability is positive and at least
    /// <paramref name="floor"/>, in descending order of probability, then ascending index.
    /// </summary>
    private static Span<ulong> SortCandidates(ReadOnlySpan<float> probs, float floor, ulong[] candidates)
    {
        int count = 0;
        for (int i = 0; i < probs.Length; i++)
        {
            if (probs[i] > 0f && probs[i] >= floor)
                candidates[count++] = (ulong)~BitConverter.SingleToUInt32Bits(probs[i]) << 32 | (uint)i;
        }
        var sorted = candidates.AsSpan(0, count);
        sorted.Sort();
        return sorted;
    }

    /// <summary>
    /// Returns the position in <paramref name="sorted"/> where the running total first reaches
    /// <paramref name="topP"/>, or -1 when it never does.
    /// </summary>
    private static int FindCutoff(ReadOnlySpan<float> probs, ReadOnlySpan<ulong> sorted, float topP)
    {
        float cumProb = 0f;
        for (int i = 0; i < sorted.Length; i++)
        {
            cumProb += probs[(int)(uint)sorted[i]];
            if (cumProb >= topP)
                return i;
        }
        return -1;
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
    /// Samples a token index from the softmax of the logits. The running total is accumulated in double precision.
    /// </summary>
    /// <returns>The sampled index, or null when no logit is finite (every token was filtered, or the logits are NaN).</returns>
    public static int? SampleMultinomial(ReadOnlySpan<float> logits, Random random, RowBuffers buffers)
    {
        var vocabSize = logits.Length;
        float maxLogit = TensorPrimitives.Max(logits);
        if (!float.IsFinite(maxLogit))
            return null;

        var exponentials = buffers.Exponentials(vocabSize);
        TensorPrimitives.Subtract(logits, maxLogit, exponentials);
        TensorPrimitives.Exp(exponentials, exponentials);
        double expSum = TensorPrimitives.Sum(exponentials);

        int lastCandidate = vocabSize - 1;
        while (lastCandidate > 0 && !(exponentials[lastCandidate] > 0f))
            lastCandidate--;

        var sample = random.NextDouble();
        double cumProb = 0;

        // The running total stops growing after the last candidate, so later tokens cannot be picked.
        for (int i = 0; i <= lastCandidate; i++)
        {
            cumProb += exponentials[i] / expSum;
            if (sample <= cumProb)
                return i;
        }

        // Rounding left the running total below the sample, so return the last token that had nonzero probability.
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
