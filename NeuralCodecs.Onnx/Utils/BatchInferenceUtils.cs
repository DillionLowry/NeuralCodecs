using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Optimized batching utilities for ONNX inference with dynamic batching,
/// parallel preprocessing pipelines, and multi-model orchestration.
/// </summary>
public static class BatchInferenceUtils
{
    /// <summary>
    /// Dynamic batcher that accumulates inputs and flushes based on batch size or timeout.
    /// </summary>
    /// <typeparam name="TInput">Input data type</typeparam>
    /// <typeparam name="TOutput">Output data type</typeparam>
    public class DynamicBatcher<TInput, TOutput> : IDisposable
    {
        private readonly Func<TInput[], Task<TOutput[]>> _inferenceFunc;
        private readonly int _maxBatchSize;
        private readonly TimeSpan _maxWaitTime;
        private readonly ConcurrentQueue<BatchItem> _queue = new();
        private readonly SemaphoreSlim _batchSemaphore = new(1, 1);
        private readonly CancellationTokenSource _cts = new();
        private readonly Task _flushTask;
        private int _currentBatchSize;

        private class BatchItem
        {
            public TInput Input { get; }
            public TaskCompletionSource<TOutput> CompletionSource { get; }
            public DateTime EnqueueTime { get; }

            public BatchItem(TInput input)
            {
                Input = input;
                CompletionSource = new TaskCompletionSource<TOutput>();
                EnqueueTime = DateTime.UtcNow;
            }
        }

        public int CurrentQueueSize => _queue.Count;
        public int MaxBatchSize => _maxBatchSize;

        public DynamicBatcher(
            Func<TInput[], Task<TOutput[]>> inferenceFunc,
            int maxBatchSize = 8,
            TimeSpan? maxWaitTime = null)
        {
            _inferenceFunc = inferenceFunc ?? throw new ArgumentNullException(nameof(inferenceFunc));
            _maxBatchSize = maxBatchSize;
            _maxWaitTime = maxWaitTime ?? TimeSpan.FromMilliseconds(50);

            // Start background flush task
            _flushTask = Task.Run(FlushWorker, _cts.Token);
        }

        /// <summary>
        /// Adds an input to the batch and returns a task that completes when inference is done.
        /// </summary>
        public Task<TOutput> EnqueueAsync(TInput input)
        {
            var item = new BatchItem(input);
            _queue.Enqueue(item);
            Interlocked.Increment(ref _currentBatchSize);

            // Trigger flush if batch is full
            if (_currentBatchSize >= _maxBatchSize)
            {
                _ = Task.Run(() => FlushBatchAsync());
            }

            return item.CompletionSource.Task;
        }

        private async Task FlushWorker()
        {
            while (!_cts.Token.IsCancellationRequested)
            {
                try
                {
                    await Task.Delay(_maxWaitTime, _cts.Token).ConfigureAwait(false);
                    await FlushBatchAsync().ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
            }
        }

        private async Task FlushBatchAsync()
        {
            if (_queue.IsEmpty)
                return;

            await _batchSemaphore.WaitAsync().ConfigureAwait(false);
            try
            {
                var batch = new List<BatchItem>();

                // Dequeue items up to max batch size or until timeout
                while (batch.Count < _maxBatchSize && _queue.TryDequeue(out var item))
                {
                    batch.Add(item);
                    Interlocked.Decrement(ref _currentBatchSize);
                }

                if (batch.Count == 0)
                    return;

                // Run inference
                var inputs = batch.Select(b => b.Input).ToArray();
                TOutput[] outputs;

                try
                {
                    outputs = await _inferenceFunc(inputs).ConfigureAwait(false);
                }
                catch (Exception ex)
                {
                    // Propagate error to all items in batch
                    foreach (var item in batch)
                    {
                        item.CompletionSource.SetException(ex);
                    }
                    return;
                }

                // Set results
                for (int i = 0; i < batch.Count && i < outputs.Length; i++)
                {
                    batch[i].CompletionSource.SetResult(outputs[i]);
                }
            }
            finally
            {
                _batchSemaphore.Release();
            }
        }

        public void Dispose()
        {
            _cts.Cancel();
            _flushTask.Wait(TimeSpan.FromSeconds(5));
            _cts.Dispose();
            _batchSemaphore.Dispose();
        }
    }

    /// <summary>
    /// Parallel preprocessing pipeline for audio/text data before inference.
    /// </summary>
    /// <typeparam name="TInput">Raw input type</typeparam>
    /// <typeparam name="TPreprocessed">Preprocessed type ready for inference</typeparam>
    public class PreprocessingPipeline<TInput, TPreprocessed>
    {
        private readonly Func<TInput, TPreprocessed> _preprocessFunc;
        private readonly int _maxParallelism;

        public PreprocessingPipeline(
            Func<TInput, TPreprocessed> preprocessFunc,
            int maxParallelism = -1)
        {
            _preprocessFunc = preprocessFunc ?? throw new ArgumentNullException(nameof(preprocessFunc));
            _maxParallelism = maxParallelism == -1 ? Environment.ProcessorCount : maxParallelism;
        }

        /// <summary>
        /// Preprocesses a batch in parallel.
        /// </summary>
        public async Task<TPreprocessed[]> PreprocessBatchAsync(TInput[] inputs)
        {
            var results = new TPreprocessed[inputs.Length];
            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = _maxParallelism
            };

            await Task.Run(() =>
            {
                Parallel.For(0, inputs.Length, options, i =>
                {
                    results[i] = _preprocessFunc(inputs[i]);
                });
            }).ConfigureAwait(false);

            return results;
        }
    }

    /// <summary>
    /// Queue-based inference scheduler with priority levels.
    /// </summary>
    /// <typeparam name="TInput">Input type</typeparam>
    /// <typeparam name="TOutput">Output type</typeparam>
    public class PriorityInferenceScheduler<TInput, TOutput> : IDisposable
    {
        private readonly Func<TInput, Task<TOutput>> _inferenceFunc;
        private readonly PriorityQueue<QueueItem, int> _queue = new();
        private readonly SemaphoreSlim _queueSemaphore = new(1, 1);
        private readonly CancellationTokenSource _cts = new();
        private readonly Task[] _workers;

        private class QueueItem
        {
            public TInput Input { get; }
            public TaskCompletionSource<TOutput> CompletionSource { get; }

            public QueueItem(TInput input)
            {
                Input = input;
                CompletionSource = new TaskCompletionSource<TOutput>();
            }
        }

        public int QueueLength
        {
            get
            {
                _queueSemaphore.Wait();
                try
                {
                    return _queue.Count;
                }
                finally
                {
                    _queueSemaphore.Release();
                }
            }
        }

        public PriorityInferenceScheduler(
            Func<TInput, Task<TOutput>> inferenceFunc,
            int numWorkers = 4)
        {
            _inferenceFunc = inferenceFunc ?? throw new ArgumentNullException(nameof(inferenceFunc));

            _workers = new Task[numWorkers];
            for (int i = 0; i < numWorkers; i++)
            {
                _workers[i] = Task.Run(() => WorkerLoop(_cts.Token), _cts.Token);
            }
        }

        /// <summary>
        /// Enqueues an inference request with the specified priority (lower = higher priority).
        /// </summary>
        public async Task<TOutput> EnqueueAsync(TInput input, int priority = 0)
        {
            var item = new QueueItem(input);

            await _queueSemaphore.WaitAsync().ConfigureAwait(false);
            try
            {
                _queue.Enqueue(item, priority);
            }
            finally
            {
                _queueSemaphore.Release();
            }

            return await item.CompletionSource.Task.ConfigureAwait(false);
        }

        private async Task WorkerLoop(CancellationToken cancellationToken)
        {
            while (!cancellationToken.IsCancellationRequested)
            {
                QueueItem? item = null;

                await _queueSemaphore.WaitAsync(cancellationToken).ConfigureAwait(false);
                try
                {
                    if (_queue.Count > 0)
                    {
                        item = _queue.Dequeue();
                    }
                }
                finally
                {
                    _queueSemaphore.Release();
                }

                if (item == null)
                {
                    await Task.Delay(10, cancellationToken).ConfigureAwait(false);
                    continue;
                }

                try
                {
                    var result = await _inferenceFunc(item.Input).ConfigureAwait(false);
                    item.CompletionSource.SetResult(result);
                }
                catch (Exception ex)
                {
                    item.CompletionSource.SetException(ex);
                }
            }
        }

        public void Dispose()
        {
            _cts.Cancel();
            Task.WaitAll(_workers, TimeSpan.FromSeconds(5));
            _cts.Dispose();
            _queueSemaphore.Dispose();
        }
    }

    /// <summary>
    /// Automatic padding/unpadding for variable-length sequences.
    /// </summary>
    public static class SequencePadding
    {
        /// <summary>
        /// Pads sequences to the same length.
        /// </summary>
        public static (T[][] padded, int[] originalLengths) PadSequences<T>(
            T[][] sequences,
            T padValue,
            int? targetLength = null)
        {
            int maxLen = targetLength ?? sequences.Max(s => s.Length);
            var padded = new T[sequences.Length][];
            var originalLengths = new int[sequences.Length];

            for (int i = 0; i < sequences.Length; i++)
            {
                originalLengths[i] = sequences[i].Length;
                
                if (sequences[i].Length >= maxLen)
                {
                    padded[i] = sequences[i].AsSpan(0, maxLen).ToArray();
                }
                else
                {
                    padded[i] = new T[maxLen];
                    sequences[i].CopyTo(padded[i], 0);
                    
                    // Fill remaining with pad value
                    for (int j = sequences[i].Length; j < maxLen; j++)
                    {
                        padded[i][j] = padValue;
                    }
                }
            }

            return (padded, originalLengths);
        }

        /// <summary>
        /// Unpads sequences to their original lengths.
        /// </summary>
        public static T[][] UnpadSequences<T>(T[][] paddedSequences, int[] originalLengths)
        {
            var unpadded = new T[paddedSequences.Length][];

            for (int i = 0; i < paddedSequences.Length; i++)
            {
                int length = Math.Min(originalLengths[i], paddedSequences[i].Length);
                unpadded[i] = paddedSequences[i].AsSpan(0, length).ToArray();
            }

            return unpadded;
        }
    }

    /// <summary>
    /// Multi-model pipeline orchestrator (e.g., ASR → TTS, Encoder → Decoder).
    /// </summary>
    public class ModelPipeline<TInput, TIntermediate, TOutput> : IDisposable
    {
        private readonly Func<TInput, Task<TIntermediate>> _stage1;
        private readonly Func<TIntermediate, Task<TOutput>> _stage2;
        private readonly SemaphoreSlim _stage1Semaphore;
        private readonly SemaphoreSlim _stage2Semaphore;

        public ModelPipeline(
            Func<TInput, Task<TIntermediate>> stage1Func,
            Func<TIntermediate, Task<TOutput>> stage2Func,
            int stage1Parallelism = 4,
            int stage2Parallelism = 4)
        {
            _stage1 = stage1Func ?? throw new ArgumentNullException(nameof(stage1Func));
            _stage2 = stage2Func ?? throw new ArgumentNullException(nameof(stage2Func));
            _stage1Semaphore = new SemaphoreSlim(stage1Parallelism, stage1Parallelism);
            _stage2Semaphore = new SemaphoreSlim(stage2Parallelism, stage2Parallelism);
        }

        /// <summary>
        /// Runs the full pipeline: stage1 → stage2.
        /// </summary>
        public async Task<TOutput> RunAsync(TInput input)
        {
            TIntermediate intermediate;

            await _stage1Semaphore.WaitAsync().ConfigureAwait(false);
            try
            {
                intermediate = await _stage1(input).ConfigureAwait(false);
            }
            finally
            {
                _stage1Semaphore.Release();
            }

            await _stage2Semaphore.WaitAsync().ConfigureAwait(false);
            try
            {
                return await _stage2(intermediate).ConfigureAwait(false);
            }
            finally
            {
                _stage2Semaphore.Release();
            }
        }

        /// <summary>
        /// Runs the pipeline for a batch of inputs.
        /// </summary>
        public async Task<TOutput[]> RunBatchAsync(TInput[] inputs)
        {
            var tasks = inputs.Select(RunAsync).ToArray();
            return await Task.WhenAll(tasks).ConfigureAwait(false);
        }

        public void Dispose()
        {
            _stage1Semaphore?.Dispose();
            _stage2Semaphore?.Dispose();
        }
    }

    /// <summary>
    /// Throughput vs latency configuration for inference.
    /// </summary>
    public enum InferenceMode
    {
        /// <summary>Minimize latency (small batches, immediate processing)</summary>
        LowLatency,
        
        /// <summary>Balance latency and throughput</summary>
        Balanced,
        
        /// <summary>Maximize throughput (large batches, longer waits)</summary>
        HighThroughput
    }

    /// <summary>
    /// Configuration helper for inference modes.
    /// </summary>
    public static class InferenceConfig
    {
        public static (int batchSize, TimeSpan waitTime) GetConfig(InferenceMode mode)
        {
            return mode switch
            {
                InferenceMode.LowLatency => (1, TimeSpan.FromMilliseconds(1)),
                InferenceMode.Balanced => (4, TimeSpan.FromMilliseconds(20)),
                InferenceMode.HighThroughput => (16, TimeSpan.FromMilliseconds(100)),
                _ => (4, TimeSpan.FromMilliseconds(20))
            };
        }
    }

    /// <summary>
    /// Batch metrics tracker for monitoring inference performance.
    /// </summary>
    public class BatchMetrics
    {
        private long _totalBatches;
        private long _totalSamples;
        private long _totalInferenceTimeMs;
        private readonly object _lock = new();

        public double AverageBatchSize => _totalBatches > 0 ? (double)_totalSamples / _totalBatches : 0;
        public double AverageInferenceTimeMs => _totalBatches > 0 ? (double)_totalInferenceTimeMs / _totalBatches : 0;
        public double Throughput => _totalInferenceTimeMs > 0 ? (_totalSamples * 1000.0) / _totalInferenceTimeMs : 0;

        public void RecordBatch(int batchSize, long inferenceTimeMs)
        {
            lock (_lock)
            {
                _totalBatches++;
                _totalSamples += batchSize;
                _totalInferenceTimeMs += inferenceTimeMs;
            }
        }

        public void Reset()
        {
            lock (_lock)
            {
                _totalBatches = 0;
                _totalSamples = 0;
                _totalInferenceTimeMs = 0;
            }
        }

        public override string ToString()
        {
            return $"Batches: {_totalBatches}, Avg Size: {AverageBatchSize:F1}, " +
                   $"Avg Time: {AverageInferenceTimeMs:F1}ms, Throughput: {Throughput:F1} samples/sec";
        }
    }

    /// <summary>
    /// Batch inference helper with automatic batching and metrics.
    /// </summary>
    public class BatchInferenceHelper<TInput, TOutput> : IDisposable
    {
        private readonly DynamicBatcher<TInput, TOutput> _batcher;
        private readonly BatchMetrics _metrics = new();
        private readonly Stopwatch _stopwatch = new();

        public BatchMetrics Metrics => _metrics;

        public BatchInferenceHelper(
            Func<TInput[], Task<TOutput[]>> inferenceFunc,
            InferenceMode mode = InferenceMode.Balanced)
        {
            var (batchSize, waitTime) = InferenceConfig.GetConfig(mode);

            _batcher = new DynamicBatcher<TInput, TOutput>(
                async inputs =>
                {
                    _stopwatch.Restart();
                    var results = await inferenceFunc(inputs).ConfigureAwait(false);
                    _stopwatch.Stop();
                    _metrics.RecordBatch(inputs.Length, _stopwatch.ElapsedMilliseconds);
                    return results;
                },
                batchSize,
                waitTime);
        }

        public Task<TOutput> InferAsync(TInput input) => _batcher.EnqueueAsync(input);

        public async Task<TOutput[]> InferBatchAsync(TInput[] inputs)
        {
            var tasks = inputs.Select(i => _batcher.EnqueueAsync(i)).ToArray();
            return await Task.WhenAll(tasks).ConfigureAwait(false);
        }

        public void Dispose() => _batcher?.Dispose();
    }
}
