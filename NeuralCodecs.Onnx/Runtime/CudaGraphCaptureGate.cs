namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Keeps the other GPU work of a model off the device while one of its CUDA graphs is captured.
/// </summary>
/// <remarks>
/// A CUDA graph capture can fail when another thread makes a CUDA call that is not allowed during
/// capture, such as an allocation. Runs that may capture take the gate exclusively, and the model's
/// other GPU runs take it shared, so they only wait while a capture may be in progress. ONNX Runtime
/// runs a graph ID normally a few times before it captures it, so callers hold the gate exclusively
/// for the first <see cref="CaptureRuns"/> runs of each graph ID.
/// A disabled gate, for models without CUDA graphs, never blocks.
/// </remarks>
internal sealed class CudaGraphCaptureGate : IDisposable
{
    /// <summary>Runs of one graph ID that are treated as possible captures.</summary>
    public const int CaptureRuns = 4;

    private readonly ReaderWriterLockSlim? _lock;

    /// <summary>Creates a gate. A disabled gate never blocks.</summary>
    public CudaGraphCaptureGate(bool enabled)
    {
        if (enabled)
            _lock = new ReaderWriterLockSlim(LockRecursionPolicy.NoRecursion);
    }

    /// <summary>Gets whether the gate blocks at all.</summary>
    public bool Enabled => _lock is not null;

    /// <summary>Enters for an ordinary GPU run, which may overlap other ordinary runs.</summary>
    public Scope EnterRun()
    {
        if (_lock is null)
            return default;
        _lock.EnterReadLock();
        return new Scope(_lock, exclusive: false);
    }

    /// <summary>Enters for a run that may capture a graph, which waits for every other run.</summary>
    public Scope EnterCapture()
    {
        if (_lock is null)
            return default;
        _lock.EnterWriteLock();
        return new Scope(_lock, exclusive: true);
    }

    /// <summary>Releases the lock.</summary>
    public void Dispose() => _lock?.Dispose();

    /// <summary>A held gate. Disposing it releases the gate.</summary>
    public readonly struct Scope : IDisposable
    {
        private readonly ReaderWriterLockSlim? _lock;
        private readonly bool _exclusive;

        internal Scope(ReaderWriterLockSlim gate, bool exclusive)
        {
            _lock = gate;
            _exclusive = exclusive;
        }

        /// <summary>Releases the gate.</summary>
        public void Dispose()
        {
            if (_lock is null)
                return;
            if (_exclusive)
                _lock.ExitWriteLock();
            else
                _lock.ExitReadLock();
        }
    }
}
