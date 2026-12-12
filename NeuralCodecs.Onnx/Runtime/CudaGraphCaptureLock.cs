namespace NeuralCodecs.Onnx.Runtime;

/// <summary>Keeps the other GPU work of a model off the device while one of its CUDA graphs is captured.</summary>
/// <remarks>A capture can fail if another thread makes a CUDA call such as an allocation. Possible
/// captures take the lock exclusively and other GPU runs take it shared. ONNX Runtime captures a
/// graph ID after a few runs, so the first <see cref="CaptureRuns"/> runs of each are exclusive. A
/// disabled lock never blocks.</remarks>
internal sealed class CudaGraphCaptureLock : IDisposable
{
    /// <summary>Runs of one graph ID that are treated as possible captures.</summary>
    public const int CaptureRuns = 4;

    private readonly ReaderWriterLockSlim? _lock;

    /// <summary>Creates a lock. A disabled lock never blocks.</summary>
    public CudaGraphCaptureLock(bool enabled)
    {
        if (enabled)
            _lock = new ReaderWriterLockSlim(LockRecursionPolicy.NoRecursion);
    }

    /// <summary>Gets whether the lock blocks at all.</summary>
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

    /// <summary>A held lock. Disposing it releases the lock.</summary>
    public readonly struct Scope : IDisposable
    {
        private readonly ReaderWriterLockSlim? _lock;
        private readonly bool _exclusive;

        internal Scope(ReaderWriterLockSlim rwLock, bool exclusive)
        {
            _lock = rwLock;
            _exclusive = exclusive;
        }

        /// <summary>Releases the lock.</summary>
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