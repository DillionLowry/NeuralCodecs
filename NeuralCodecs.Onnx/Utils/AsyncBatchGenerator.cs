using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Result from a batch generation operation.
/// </summary>
/// <typeparam name="TOutput">The output type.</typeparam>
public class BatchGenerationResult<TOutput>
{
    public required TOutput Output { get; init; }

    /// <summary>
    /// The batch item ID for tracking.
    /// </summary>
    public required int Id { get; init; }

    public long GenerationTimeMs { get; init; }
}

/// <summary>
/// Processes prompts in parallel and reports batch progress.
/// </summary>
/// <typeparam name="TInput">Input prompt type (typically string).</typeparam>
/// <typeparam name="TOutput">Output type (typically string tokens or audio codes).</typeparam>
public abstract class AsyncBatchGenerator<TInput, TOutput> : IDisposable
{
    private readonly SemaphoreSlim _semaphore;
    private bool _disposed = false;

    /// <summary>
    /// Maximum number of items generated at the same time. Further items wait for a free slot.
    /// </summary>
    public int MaxBatchSize { get; }

    /// <summary>
    /// Called after each item finishes with the completed item count, the total item count, and
    /// the time elapsed since the batch started. Calls can come from several threads at once and
    /// may arrive out of order, but each call reports a distinct completed count.
    /// </summary>
    public Action<int, int, TimeSpan>? ProgressCallback { get; set; }

    /// <summary>
    /// Initializes a new async batch generator.
    /// </summary>
    /// <param name="maxBatchSize">Maximum number of items generated at the same time.</param>
    protected AsyncBatchGenerator(int maxBatchSize = 16)
    {
        if (maxBatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxBatchSize), "Must be greater than 0");

        MaxBatchSize = maxBatchSize;
        _semaphore = new SemaphoreSlim(maxBatchSize, maxBatchSize);
    }

    /// <summary>
    /// Generates output for a batch of inputs asynchronously.
    /// </summary>
    /// <param name="inputs">Array of input prompts.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Array of batch generation results in the same order as inputs.</returns>
    public async Task<BatchGenerationResult<TOutput>[]> GenerateBatchAsync(
        TInput[] inputs,
        CancellationToken cancellationToken = default)
    {
        if (inputs == null || inputs.Length == 0)
            throw new ArgumentException("Inputs cannot be null or empty", nameof(inputs));
        ObjectDisposedException.ThrowIf(_disposed, this);

        var progress = new BatchProgress(inputs.Length);

        var tasks = inputs.Select((input, index) =>
            GenerateWithTrackingAsync(input, index, progress, cancellationToken)
        ).ToArray();

        return await Task.WhenAll(tasks).ConfigureAwait(false);
    }

    // Shared by every item of one GenerateBatchAsync call.
    private sealed class BatchProgress(int total)
    {
        public readonly int Total = total;
        public readonly Stopwatch Elapsed = Stopwatch.StartNew();
        public int Completed;
    }

    /// <summary>
    /// Generates output with progress tracking and semaphore control.
    /// </summary>
    private async Task<BatchGenerationResult<TOutput>> GenerateWithTrackingAsync(
        TInput input,
        int id,
        BatchProgress progress,
        CancellationToken cancellationToken)
    {
        await _semaphore.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var itemStopwatch = Stopwatch.StartNew();

            var output = await GenerateSingleAsync(input, id, cancellationToken).ConfigureAwait(false);

            itemStopwatch.Stop();

            int completed = Interlocked.Increment(ref progress.Completed);
            ProgressCallback?.Invoke(completed, progress.Total, progress.Elapsed.Elapsed);

            return new BatchGenerationResult<TOutput>
            {
                Output = output,
                Id = id,
                GenerationTimeMs = itemStopwatch.ElapsedMilliseconds
            };
        }
        finally
        {
            _semaphore.Release();
        }
    }

    /// <summary>
    /// Generates output for a single input. Must be implemented by derived classes.
    /// </summary>
    /// <param name="input">The input prompt.</param>
    /// <param name="id">Request ID for tracking.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Generated output.</returns>
    protected abstract Task<TOutput> GenerateSingleAsync(TInput input, int id, CancellationToken cancellationToken);

    /// <summary>
    /// Releases the managed resources when <paramref name="disposing"/> is true.
    /// </summary>
    /// <param name="disposing">True when called from <see cref="Dispose()"/>.</param>
    protected virtual void Dispose(bool disposing)
    {
        if (!_disposed)
        {
            if (disposing)
            {
                _semaphore?.Dispose();
            }
            _disposed = true;
        }
    }

    /// <summary>
    /// Releases the concurrency limiter.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }
}

/// <summary>
/// Intermediate text result that precedes audio decoding.
/// </summary>
public class TextBatchResult
{
    /// <summary>
    /// The generated text containing audio tokens.
    /// </summary>
    public required string Text { get; init; }

    /// <summary>
    /// The batch item ID for tracking.
    /// </summary>
    public required int Id { get; init; }
}
