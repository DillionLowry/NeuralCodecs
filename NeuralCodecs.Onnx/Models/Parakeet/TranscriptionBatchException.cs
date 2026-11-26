namespace NeuralCodecs.Onnx.Models.Parakeet;

/// <summary>
/// One file in a batch transcription that failed.
/// </summary>
/// <param name="Index">Position of the file in the batch.</param>
/// <param name="Path">Path of the file.</param>
/// <param name="Error">The exception the file raised.</param>
public sealed record TranscriptionFailure(int Index, string Path, Exception Error);

/// <summary>
/// Thrown when one or more files in a batch transcription fail. The batch still attempts every
/// file, so <see cref="Results"/> holds the transcriptions that succeeded.
/// </summary>
public sealed class TranscriptionBatchException : AggregateException
{
    /// <summary>
    /// Initializes the exception with the batch results and failures.
    /// </summary>
    /// <param name="results">One entry per input file. An entry is null where the file failed.</param>
    /// <param name="failures">The files that failed.</param>
    public TranscriptionBatchException(IReadOnlyList<string?> results, IReadOnlyList<TranscriptionFailure> failures)
        : base(
            $"{failures.Count} of {results.Count} files failed to transcribe: " +
            string.Join("; ", failures.Select(f => $"{f.Path}: {f.Error.Message}")),
            failures.Select(f => f.Error))
    {
        Results = results;
        Failures = failures;
    }

    /// <summary>
    /// One entry per input file, in input order. Null where the file failed.
    /// </summary>
    public IReadOnlyList<string?> Results { get; }

    /// <summary>
    /// The files that failed, in input order.
    /// </summary>
    public IReadOnlyList<TranscriptionFailure> Failures { get; }
}