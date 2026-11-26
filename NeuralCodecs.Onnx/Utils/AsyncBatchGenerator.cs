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
    private readonly int _maxBatchSize;
    private bool _disposed = false;

    /// <summary>
    /// Receives the completed item count, total item count, and current RTF.
    /// </summary>
    public Action<int, int, double>? ProgressCallback { get; set; }

    /// <summary>
    /// Initializes a new async batch generator.
    /// </summary>
    /// <param name="maxBatchSize">Maximum number of parallel tasks.</param>
    protected AsyncBatchGenerator(int maxBatchSize = 16)
    {
        if (maxBatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(maxBatchSize), "Must be greater than 0");

        _maxBatchSize = maxBatchSize;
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

        var stopwatch = Stopwatch.StartNew();
        int completedCount = 0;
        var lockObject = new object();

        var tasks = inputs.Select((input, index) =>
            GenerateWithTrackingAsync(input, index, completedCount, inputs.Length, lockObject, cancellationToken)
        ).ToArray();

        var results = await Task.WhenAll(tasks).ConfigureAwait(false);

        stopwatch.Stop();

        return results;
    }

    /// <summary>
    /// Generates output with progress tracking and semaphore control.
    /// </summary>
    private async Task<BatchGenerationResult<TOutput>> GenerateWithTrackingAsync(
        TInput input,
        int id,
        int completedCount,
        int totalItems,
        object lockObject,
        CancellationToken cancellationToken)
    {
        await _semaphore.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var itemStopwatch = Stopwatch.StartNew();

            var output = await GenerateSingleAsync(input, id, cancellationToken).ConfigureAwait(false);

            itemStopwatch.Stop();

            int currentCompleted;
            lock (lockObject)
            {
                currentCompleted = Interlocked.Increment(ref completedCount);
            }

            // Estimate RTF using an assumed audio rate of 150 tokens per second.
            double rtf = itemStopwatch.ElapsedMilliseconds > 0
                ? 1.0 / (itemStopwatch.ElapsedMilliseconds / 1000.0 * 150.0)
                : 0.0;

            ProgressCallback?.Invoke(currentCompleted, totalItems, rtf);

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

    public required int Id { get; init; }
}
