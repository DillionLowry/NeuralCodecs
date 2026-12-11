using NeuralCodecs.Onnx.Config;
using Microsoft.ML.OnnxRuntimeGenAI;
using TensorPrimitives = System.Numerics.Tensors.TensorPrimitives;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Picks the next OuteTTS token from raw model logits, with the sampling OuteTTS recommends: a
/// repetition penalty over a recent token window, then temperature, top-k, top-p and min-p. ONNX
/// Runtime GenAI applies its repetition penalty to the whole sequence and has no min-p, so OuteTTS
/// uses this when either is set.
/// </summary>
internal sealed class OuteTtsSampler
{
    private readonly bool _doSample;
    private readonly float _temperature;
    private readonly int _topK;
    private readonly float _topP;
    private readonly float _minP;
    private readonly float _repetitionPenalty;
    private readonly int _repetitionPenaltyRange;
    private readonly Random _random;
    private readonly HashSet<int> _window = [];
    private float[] _row = [];
    private int[] _candidates = [];
    private float[] _probabilities = [];
    private float[] _keys = [];

    /// <summary>Creates a sampler from the generation options.</summary>
    /// <param name="options">Merged options, where every sampling value is set.</param>
    public OuteTtsSampler(OuteTtsGenerationOptions options)
    {
        _doSample = OptionChecks.Required(options.DoSample);
        _temperature = OptionChecks.Required(options.Temperature);
        _topK = OptionChecks.Required(options.TopK);
        _topP = OptionChecks.Required(options.TopP);
        _minP = OptionChecks.Required(options.MinP);
        _repetitionPenalty = OptionChecks.Required(options.RepetitionPenalty);
        _repetitionPenaltyRange = OptionChecks.Required(options.RepetitionPenaltyRange);
        _random = options.Seed is int seed ? new Random(seed) : new Random();
    }

    /// <summary>
    /// Picks the next token from the last position of <paramref name="logits"/>.
    /// </summary>
    /// <param name="logits">
    /// Model logits have shape [batch, positions, vocab]. Only the last row of batch 0 is used.
    /// </param>
    /// <param name="sequence">
    /// Every token so far, prompt included. The penalty window is taken from its end.
    /// </param>
    /// <param name="blocked">Token ids that cannot be picked.</param>
    public int Next(Tensor logits, ReadOnlySpan<int> sequence, ReadOnlySpan<int> blocked = default)
    {
        var row = LastRow(logits);
        return Next(row, sequence, blocked);
    }

    /// <summary>
    /// Picks the next token from one row of logits. The row is modified.
    /// </summary>
    internal int Next(Span<float> row, ReadOnlySpan<int> sequence, ReadOnlySpan<int> blocked = default)
    {
        foreach (var token in blocked)
        {
            if ((uint)token < (uint)row.Length)
                row[token] = float.NegativeInfinity;
        }

        ApplyRepetitionPenalty(row, sequence);

        if (!_doSample || _temperature <= 0f)
            return ArgMax(row);

        var temperature = _temperature;
        if (temperature != 1f)
        {
            var inverse = 1f / temperature;
            for (int i = 0; i < row.Length; i++)
                row[i] *= inverse;
        }

        var count = SelectCandidates(row);
        var candidates = _candidates.AsSpan(0, count);
        var probabilities = _probabilities.AsSpan(0, count);

        // Softmax over the candidates, which are sorted by descending logit.
        var max = row[candidates[0]];
        double sum = 0;
        for (int i = 0; i < count; i++)
        {
            var p = Math.Exp(row[candidates[i]] - max);
            probabilities[i] = (float)p;
            sum += p;
        }
        for (int i = 0; i < count; i++)
            probabilities[i] = (float)(probabilities[i] / sum);

        // Top-p keeps the smallest prefix whose mass reaches TopP.
        var keep = count;
        if (_topP is > 0f and < 1f)
        {
            double cumulative = 0;
            for (int i = 0; i < count; i++)
            {
                cumulative += probabilities[i];
                if (cumulative >= _topP)
                {
                    keep = i + 1;
                    break;
                }
            }
        }

        // Min-p drops tokens less likely than MinP times the most likely token.
        if (_minP > 0f)
        {
            var floor = _minP * probabilities[0];
            var minPKeep = 1;
            while (minPKeep < keep && probabilities[minPKeep] >= floor)
                minPKeep++;
            keep = minPKeep;
        }

        double kept = 0;
        for (int i = 0; i < keep; i++)
            kept += probabilities[i];

        var target = _random.NextDouble() * kept;
        double acc = 0;
        for (int i = 0; i < keep; i++)
        {
            acc += probabilities[i];
            if (acc >= target)
                return candidates[i];
        }
        return candidates[keep - 1];
    }

    private Span<float> LastRow(Tensor logits)
    {
        var shape = logits.Shape();
        var vocab = (int)shape[^1];
        var rows = (int)(logits.NumElements() / vocab);
        var offset = (rows - 1) * vocab;

        if (_row.Length != vocab)
            _row = new float[vocab];

        switch (logits.Type())
        {
            case ElementType.float32:
                logits.GetData<float>().Slice(offset, vocab).CopyTo(_row);
                break;

            case ElementType.float16:
                TensorPrimitives.ConvertToSingle(logits.GetData<Half>().Slice(offset, vocab), _row);
                break;

            default:
                throw new NotSupportedException($"OuteTTS logits of type {logits.Type()} are not supported.");
        }
        return _row;
    }

    /// <summary>
    /// Penalizes each distinct token in the last <see
    /// cref="OuteTtsGenerationOptions.RepetitionPenaltyRange"/> tokens once: positive logits are divided
    /// by the penalty and negative ones multiplied. A range of zero or less uses the whole sequence.
    /// </summary>
    private void ApplyRepetitionPenalty(Span<float> row, ReadOnlySpan<int> sequence)
    {
        var penalty = _repetitionPenalty;
        if (penalty == 1f || penalty <= 0f || sequence.IsEmpty)
            return;

        var range = _repetitionPenaltyRange;
        var window = range > 0 && range < sequence.Length ? sequence[^range..] : sequence;

        _window.Clear();
        foreach (var token in window)
        {
            if ((uint)token >= (uint)row.Length || !_window.Add(token))
                continue;
            row[token] = row[token] > 0 ? row[token] / penalty : row[token] * penalty;
        }
    }

    /// <summary>
    /// Fills <see cref="_candidates"/> with the top-k token ids, or every id when top-k is off,
    /// sorted by descending logit.
    /// </summary>
    private int SelectCandidates(ReadOnlySpan<float> row)
    {
        var vocab = row.Length;
        var k = _topK > 0 && _topK < vocab ? _topK : vocab;
        if (_candidates.Length < k)
        {
            _candidates = new int[k];
            _probabilities = new float[k];
        }

        var candidates = _candidates.AsSpan(0, k);
        if (k == vocab)
        {
            for (int i = 0; i < vocab; i++)
                candidates[i] = i;
        }
        else
        {
            // Min-heap of the k best ids seen so far, keyed by logit.
            int size = 0;
            for (int id = 0; id < vocab; id++)
            {
                if (size < k)
                {
                    candidates[size] = id;
                    SiftUp(candidates, size++, row);
                }
                else if (row[id] > row[candidates[0]])
                {
                    candidates[0] = id;
                    SiftDown(candidates, 0, size, row);
                }
            }
        }

        if (_keys.Length < k)
            _keys = new float[k];
        var keys = _keys.AsSpan(0, k);
        for (int i = 0; i < k; i++)
            keys[i] = -row[candidates[i]];
        keys.Sort(candidates);
        return k;
    }

    private static void SiftUp(Span<int> heap, int index, ReadOnlySpan<float> row)
    {
        while (index > 0)
        {
            var parent = (index - 1) / 2;
            if (row[heap[index]] >= row[heap[parent]])
                break;
            (heap[index], heap[parent]) = (heap[parent], heap[index]);
            index = parent;
        }
    }

    private static void SiftDown(Span<int> heap, int index, int size, ReadOnlySpan<float> row)
    {
        while (true)
        {
            var left = 2 * index + 1;
            if (left >= size)
                return;
            var smallest = left + 1 < size && row[heap[left + 1]] < row[heap[left]] ? left + 1 : left;
            if (row[heap[index]] <= row[heap[smallest]])
                return;
            (heap[index], heap[smallest]) = (heap[smallest], heap[index]);
            index = smallest;
        }
    }

    private static int ArgMax(ReadOnlySpan<float> row)
    {
        int best = 0;
        for (int i = 1; i < row.Length; i++)
            if (row[i] > row[best]) best = i;
        return best;
    }
}