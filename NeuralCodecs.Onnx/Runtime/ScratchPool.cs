using System.Collections.Concurrent;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Hands out reusable per-call scratch objects, such as buffers or I/O bindings, so concurrent
/// calls never share one.
/// </summary>
/// <remarks>
/// One item is cached in a single slot. A lone caller takes and returns it with one interlocked
/// operation each and allocates nothing after the first call. Concurrent callers create extra items,
/// and up to <c>maxRetained</c> of them are kept for later calls. Items that implement
/// <see cref="IDisposable"/> are disposed when they are dropped or when the pool is disposed.
/// Callers must overwrite whatever they read from an item, because items are not cleared.
/// </remarks>
/// <typeparam name="T">The scratch type.</typeparam>
internal sealed class ScratchPool<T> : IDisposable where T : class
{
    private readonly Func<T> _factory;
    private readonly int _maxRetained;
    private readonly ConcurrentBag<T> _overflow = [];
    private T? _cached;
    private int _overflowCount;
    private int _disposed;

    /// <summary>Creates a pool.</summary>
    /// <param name="factory">Creates an item when none is free.</param>
    /// <param name="maxRetained">
    /// Items kept besides the cached one. Null keeps <see cref="Environment.ProcessorCount"/>.
    /// </param>
    public ScratchPool(Func<T> factory, int? maxRetained = null)
    {
        ArgumentNullException.ThrowIfNull(factory);
        if (maxRetained < 0)
            throw new ArgumentOutOfRangeException(nameof(maxRetained), maxRetained, "Must not be negative.");
        _factory = factory;
        _maxRetained = maxRetained ?? Environment.ProcessorCount;
    }

    /// <summary>Gets the number of free items held by the pool.</summary>
    public int FreeCount => (Volatile.Read(ref _cached) is null ? 0 : 1) + Volatile.Read(ref _overflowCount);

    /// <summary>Takes a free item or creates one. Give it back with <see cref="Return"/>.</summary>
    /// <exception cref="ObjectDisposedException">The pool has been disposed.</exception>
    public T Rent()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        var item = Interlocked.Exchange(ref _cached, null);
        if (item is not null)
            return item;
        if (_overflow.TryTake(out item))
        {
            Interlocked.Decrement(ref _overflowCount);
            return item;
        }
        return _factory();
    }

    /// <summary>Takes an item that goes back to the pool when the lease is disposed.</summary>
    /// <exception cref="ObjectDisposedException">The pool has been disposed.</exception>
    public Lease RentLease() => new(this, Rent());

    /// <summary>Gives an item back. After disposal of the pool the item is disposed instead.</summary>
    public void Return(T item)
    {
        ArgumentNullException.ThrowIfNull(item);
        if (Volatile.Read(ref _disposed) != 0)
        {
            DisposeItem(item);
            return;
        }

        if (Interlocked.CompareExchange(ref _cached, item, null) is not null)
        {
            if (Interlocked.Increment(ref _overflowCount) <= _maxRetained)
            {
                _overflow.Add(item);
            }
            else
            {
                Interlocked.Decrement(ref _overflowCount);
                DisposeItem(item);
                return;
            }
        }

        // Dispose may have drained the pool between the check above and storing the item.
        if (Volatile.Read(ref _disposed) != 0)
            Drain();
    }

    /// <summary>Disposes the free items. Items rented later are disposed when returned.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
            Drain();
    }

    private void Drain()
    {
        if (Interlocked.Exchange(ref _cached, null) is { } cached)
            DisposeItem(cached);
        while (_overflow.TryTake(out var item))
        {
            Interlocked.Decrement(ref _overflowCount);
            DisposeItem(item);
        }
    }

    private static void DisposeItem(T item) => (item as IDisposable)?.Dispose();

    /// <summary>A rented item that returns to its pool when disposed.</summary>
    public readonly struct Lease : IDisposable
    {
        private readonly ScratchPool<T>? _pool;

        internal Lease(ScratchPool<T> pool, T item)
        {
            _pool = pool;
            Item = item;
        }

        /// <summary>Gets the rented item.</summary>
        public T Item { get; }

        /// <summary>Returns the item to the pool.</summary>
        public void Dispose() => _pool?.Return(Item);
    }
}
