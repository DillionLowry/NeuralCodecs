using System.Numerics;

namespace NeuralCodecs.Onnx.Audio;

/// <summary>
/// A row-major filterbank that stores the nonzero range of each row, so a filter is applied only
/// over the bins it covers. Triangular mel filters cover a small part of the spectrum, and adding
/// the skipped zero products would not change the result.
/// </summary>
/// <typeparam name="T">Weight type</typeparam>
internal sealed class SparseFilterbank<T> where T : INumberBase<T>
{
    private readonly T[] _weights;
    private readonly int[] _start;
    private readonly int[] _end;

    /// <summary>Wraps a row-major [rows, columns] weight matrix.</summary>
    /// <param name="weights">Weights, row-major</param>
    /// <param name="rows">Number of filters</param>
    /// <param name="columns">Number of spectrum bins per filter</param>
    public SparseFilterbank(T[] weights, int rows, int columns)
    {
        if (weights.Length != rows * columns)
            throw new ArgumentException($"Expected {rows * columns} weights, got {weights.Length}.", nameof(weights));

        _weights = weights;
        Rows = rows;
        Columns = columns;
        _start = new int[rows];
        _end = new int[rows];
        for (int row = 0; row < rows; row++)
        {
            var values = weights.AsSpan(row * columns, columns);
            int start = 0, end = columns;
            while (start < end && T.IsZero(values[start]))
                start++;
            while (end > start && T.IsZero(values[end - 1]))
                end--;
            _start[row] = start;
            _end[row] = end;
        }
    }

    /// <summary>Number of filters.</summary>
    public int Rows { get; }

    /// <summary>Number of spectrum bins per filter.</summary>
    public int Columns { get; }

    /// <summary>First column of the nonzero range of <paramref name="row"/>.</summary>
    public int Start(int row) => _start[row];

    /// <summary>
    /// Weights of <paramref name="row"/> from <see cref="Start"/> to its last nonzero column.
    /// Empty for an all-zero row.
    /// </summary>
    public ReadOnlySpan<T> Weights(int row) =>
        _weights.AsSpan(row * Columns + _start[row], _end[row] - _start[row]);
}
