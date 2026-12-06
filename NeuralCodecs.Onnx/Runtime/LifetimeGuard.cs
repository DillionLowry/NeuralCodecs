namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Lets calls run concurrently with each other while keeping native resources alive until every
/// running call has left. Disposal waits for running calls, and calls that start afterwards throw
/// <see cref="ObjectDisposedException"/>.
/// </summary>
/// <remarks>
/// Entering costs two interlocked operations and no allocation. Do not call
/// <see cref="TryDispose()"/> on a thread that is inside a scope of the same guard: it waits for that
/// scope and never returns. Streams therefore never hold a scope across a <c>yield</c>. They enter
/// once per step, and hold a <see cref="Lease"/> when native objects created from the owner must
/// stay valid between steps.
/// </remarks>
internal sealed class LifetimeGuard
{
    private readonly string? _ownerName;
    private int _active;
    private int _disposed;
    private int _leases;
    private Action? _release;

    /// <summary>Creates a guard for an instance of <paramref name="ownerType"/>, which names the exception.</summary>
    public LifetimeGuard(Type ownerType)
    {
        ArgumentNullException.ThrowIfNull(ownerType);
        _ownerName = ownerType.FullName;
    }

    /// <summary>Gets whether <see cref="TryDispose()"/> has been called.</summary>
    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    /// <summary>Gets the number of calls inside the guard.</summary>
    public int ActiveCount => Volatile.Read(ref _active);

    /// <summary>Enters the guard. Dispose the returned scope when the call ends.</summary>
    /// <exception cref="ObjectDisposedException">The guard has been disposed.</exception>
    public Scope Enter()
    {
        // The increment comes before the disposed check, and TryDispose sets the flag before it
        // reads the count. Both are full fences, so either this call sees the flag or TryDispose
        // sees this call.
        Interlocked.Increment(ref _active);
        if (Volatile.Read(ref _disposed) != 0)
        {
            Interlocked.Decrement(ref _active);
            throw new ObjectDisposedException(_ownerName);
        }
        return new Scope(this);
    }

    /// <summary>Throws when the guard has been disposed, without entering it.</summary>
    /// <exception cref="ObjectDisposedException">The guard has been disposed.</exception>
    public void ThrowIfDisposed()
    {
        if (IsDisposed)
            throw new ObjectDisposedException(_ownerName);
    }

    /// <summary>
    /// Marks the guard disposed and waits until every running call has left.
    /// </summary>
    /// <returns>True for the first caller, which then releases the resources. False after that.</returns>
    public bool TryDispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return false;

        var spinner = new SpinWait();
        while (Volatile.Read(ref _active) != 0)
            spinner.SpinOnce(sleep1Threshold: 20);
        return true;
    }

    /// <summary>
    /// Marks the guard disposed, waits until every running call has left, and runs
    /// <paramref name="release"/> once no lease is held. With leases still held, the last lease to
    /// be disposed runs it on its own thread.
    /// </summary>
    /// <returns>True for the first caller. False after that, and <paramref name="release"/> is not used.</returns>
    public bool TryDispose(Action release)
    {
        ArgumentNullException.ThrowIfNull(release);
        if (!TryDispose())
            return false;

        // A lease released between these two lines finds the action, or leaves the count at zero
        // for the check below. The exchange in RunRelease makes sure it runs once.
        Volatile.Write(ref _release, release);
        if (Volatile.Read(ref _leases) == 0)
            RunRelease();
        return true;
    }

    /// <summary>
    /// Keeps the resources alive past disposal until the lease is disposed, for work that runs
    /// between calls, such as a stream suspended at a <c>yield</c>. Owners that hand out leases
    /// dispose with <see cref="TryDispose(Action)"/>.
    /// </summary>
    /// <remarks>A lease that is never disposed keeps the resources alive for the life of the process.</remarks>
    /// <exception cref="ObjectDisposedException">The guard has been disposed.</exception>
    public Lease AcquireLease()
    {
        // Holding a scope while counting makes TryDispose wait, so it always sees this lease.
        using var scope = Enter();
        Interlocked.Increment(ref _leases);
        return new Lease(this);
    }

    private void ReleaseLease()
    {
        if (Interlocked.Decrement(ref _leases) == 0 && IsDisposed)
            RunRelease();
    }

    private void RunRelease() => Interlocked.Exchange(ref _release, null)?.Invoke();

    private void Exit() => Interlocked.Decrement(ref _active);

    /// <summary>Keeps the guarded resources alive until disposed. Disposing more than once has no effect.</summary>
    public sealed class Lease : IDisposable
    {
        private LifetimeGuard? _guard;

        internal Lease(LifetimeGuard guard) => _guard = guard;

        /// <summary>Releases the lease.</summary>
        public void Dispose() => Interlocked.Exchange(ref _guard, null)?.ReleaseLease();
    }

    /// <summary>A call inside the guard. Disposing it leaves the guard.</summary>
    public readonly struct Scope : IDisposable
    {
        private readonly LifetimeGuard? _guard;

        internal Scope(LifetimeGuard guard) => _guard = guard;

        /// <summary>Leaves the guard.</summary>
        public void Dispose() => _guard?.Exit();
    }
}
