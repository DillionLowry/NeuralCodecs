namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs the talker for every caller of one model on a single worker, which batches the queued
/// sequences together.
/// </summary>
/// <remarks>
/// The talker owns one set of KV buffers and CUDA graphs, so only one generation loop can run at a
/// time. Callers submit jobs from any thread. The worker takes the oldest jobs, as many as the batch
/// size and the KV buffers allow, and runs them in one loop. Jobs that arrive during a loop wait for
/// the next one. Jobs run in submission order, and the jobs of one <see cref="Submit"/> call stay
/// adjacent in the queue.
/// The worker is one thread for the life of the scheduler. The CUDA provider keeps captured CUDA
/// graphs per thread, so a new thread would capture them again on its first loop.
/// </remarks>
internal sealed class Qwen3GenerationScheduler : IDisposable
{
    private readonly Qwen3Talker _talker;
    private readonly Func<int> _batchSize;
    private readonly object _lock = new();
    private readonly Queue<TalkerJob> _pending = new();
    private readonly CancellationTokenSource _shutdown = new();
    private Thread? _worker;
    private bool _stopped;

    /// <summary>Creates a scheduler for a talker.</summary>
    /// <param name="talker">The talker the worker runs.</param>
    /// <param name="batchSize">Reads the largest number of sequences per loop, clamped to the talker's limit.</param>
    public Qwen3GenerationScheduler(Qwen3Talker talker, Func<int> batchSize)
    {
        _talker = talker;
        _batchSize = batchSize;
    }

    /// <summary>Checks and queues jobs. Each job completes through its own <see cref="TalkerJob.Completion"/>.</summary>
    /// <exception cref="ArgumentException">A prompt has the wrong shape.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A frame limit is negative.</exception>
    /// <exception cref="NotSupportedException">A prompt needs more positions than the talker has.</exception>
    /// <exception cref="ObjectDisposedException">The scheduler has shut down.</exception>
    public void Submit(IReadOnlyList<TalkerJob> jobs)
    {
        foreach (var job in jobs)
            _talker.CheckPrompt(job.Prompt);

        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_stopped, typeof(Qwen3TTS));
            foreach (var job in jobs)
                _pending.Enqueue(job);
            if (_worker is null)
            {
                _worker = new Thread(Drain) { IsBackground = true, Name = "Qwen3 generation" };
                _worker.Start();
            }
            Monitor.Pulse(_lock);
        }
    }

    /// <summary>Waits for queued jobs and runs them in batches until the scheduler shuts down.</summary>
    private void Drain()
    {
        while (true)
        {
            List<TalkerJob> batch;
            lock (_lock)
            {
                while (true)
                {
                    if (_stopped)
                        return;
                    batch = TakeBatch();
                    if (batch.Count > 0)
                        break;
                    if (_pending.Count == 0)
                        Monitor.Wait(_lock);
                }
            }

            try
            {
                _talker.Run(batch, _shutdown.Token);
            }
            catch (Exception ex)
            {
                Exception error = _shutdown.IsCancellationRequested
                    ? new ObjectDisposedException(nameof(Qwen3TTS), "The model was disposed during generation.")
                    : ex;
                foreach (var job in batch)
                    job.Fail(error);
            }

            // Every row completes its job in a finished loop. This catches any that did not.
            foreach (var job in batch)
            {
                job.Fail(new InvalidOperationException("The generation loop ended without completing the sequence."));
            }
        }
    }

    /// <summary>
    /// Takes the oldest jobs that fit in one loop. Canceled jobs are completed and skipped. Called
    /// under the lock.
    /// </summary>
    private List<TalkerJob> TakeBatch()
    {
        var batch = new List<TalkerJob>();
        if (_stopped)
            return batch;

        var limit = Math.Clamp(_batchSize(), 1, _talker.MaxBatch);
        var positions = 0;
        while (batch.Count < limit && _pending.TryPeek(out var job))
        {
            if (job.CancellationToken.IsCancellationRequested)
            {
                _pending.Dequeue();
                job.Cancel();
                continue;
            }

            // Every row of a loop reserves the cache length of its longest sequence.
            var widest = Math.Max(positions, job.Prompt.Positions);
            if (batch.Count > 0 && batch.Count + 1 > _talker.RowsThatFit(widest))
                break;
            _pending.Dequeue();
            batch.Add(job);
            positions = widest;
        }
        return batch;
    }

    /// <summary>
    /// Stops the scheduler: fails the queued jobs, stops the running loop at its next step and waits
    /// for the worker to exit. Later submissions throw <see cref="ObjectDisposedException"/>.
    /// </summary>
    public void Shutdown()
    {
        Thread? worker;
        List<TalkerJob> pending;
        lock (_lock)
        {
            if (_stopped)
                return;
            _stopped = true;
            pending = [.. _pending];
            _pending.Clear();
            worker = _worker;
            Monitor.Pulse(_lock);
        }

        var error = new ObjectDisposedException(nameof(Qwen3TTS), "The model was disposed before the sequence ran.");
        foreach (var job in pending)
            job.Fail(error);
        _shutdown.Cancel();
        // The worker fails its own jobs when the loop stops, then exits.
        if (worker is not null && worker != Thread.CurrentThread)
            worker.Join();
    }

    public void Dispose()
    {
        Shutdown();
        _shutdown.Dispose();
    }
}
