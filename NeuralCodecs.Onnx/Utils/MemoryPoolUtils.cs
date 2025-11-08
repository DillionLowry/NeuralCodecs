using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Memory management utilities for high-throughput ONNX inference scenarios.
/// Provides pooling for tensors, OrtValues, and memory arenas to reduce GC pressure.
/// </summary>
public static class MemoryPoolUtils
{
    /// <summary>
    /// Pool for reusable DenseTensor instances.
    /// </summary>
    public class TensorPool<T> where T : unmanaged
    {
        private readonly ConcurrentBag<PooledTensor<T>> _pool = new();
        private readonly int _maxPoolSize;
        private int _currentSize;

        public int PoolSize => _currentSize;
        public int MaxPoolSize => _maxPoolSize;

        public TensorPool(int maxPoolSize = 100)
        {
            _maxPoolSize = maxPoolSize;
        }

        /// <summary>
        /// Rents a tensor from the pool or creates a new one.
        /// </summary>
        public PooledTensor<T> Rent(params int[] dimensions)
        {
            // Try to find a matching tensor in the pool
            var candidates = new List<PooledTensor<T>>();
            
            while (_pool.TryTake(out var candidate))
            {
                if (DimensionsMatch(candidate.Tensor.Dimensions, dimensions))
                {
                    // Return non-matching ones back to pool
                    foreach (var c in candidates)
                    {
                        _pool.Add(c);
                    }

                    candidate.Reset();
                    return candidate;
                }
                
                candidates.Add(candidate);
            }

            // Return all candidates back to pool
            foreach (var c in candidates)
            {
                _pool.Add(c);
            }

            // Create new tensor
            var tensor = new DenseTensor<T>(dimensions);
            return new PooledTensor<T>(tensor, this);
        }

        /// <summary>
        /// Returns a tensor to the pool.
        /// </summary>
        internal void Return(PooledTensor<T> pooledTensor)
        {
            if (_currentSize < _maxPoolSize)
            {
                _pool.Add(pooledTensor);
                System.Threading.Interlocked.Increment(ref _currentSize);
            }
            // If pool is full, let it be garbage collected
        }

        private static bool DimensionsMatch(ReadOnlySpan<int> dims1, ReadOnlySpan<int> dims2)
        {
            if (dims1.Length != dims2.Length)
                return false;

            for (int i = 0; i < dims1.Length; i++)
            {
                if (dims1[i] != dims2[i])
                    return false;
            }

            return true;
        }

        /// <summary>
        /// Clears the pool and releases all cached tensors.
        /// </summary>
        public void Clear()
        {
            while (_pool.TryTake(out _))
            {
                System.Threading.Interlocked.Decrement(ref _currentSize);
            }
        }
    }

    /// <summary>
    /// Pooled tensor wrapper that automatically returns to pool on disposal.
    /// </summary>
    public class PooledTensor<T> : IDisposable where T : unmanaged
    {
        private readonly TensorPool<T> _pool;
        private bool _disposed;

        public DenseTensor<T> Tensor { get; }

        internal PooledTensor(DenseTensor<T> tensor, TensorPool<T> pool)
        {
            Tensor = tensor;
            _pool = pool;
        }

        /// <summary>
        /// Resets tensor data to zero.
        /// </summary>
        internal void Reset()
        {
            Tensor.Buffer.Span.Clear();
        }

        public void Dispose()
        {
            if (!_disposed)
            {
                _pool.Return(this);
                _disposed = true;
            }
        }
    }

    /// <summary>
    /// Pool for OrtValue instances to reduce allocation overhead.
    /// </summary>
    public class OrtValuePool : IDisposable
    {
        private readonly ConcurrentBag<OrtValue> _pool = new();
        private readonly int _maxPoolSize;
        private int _currentSize;
        private bool _disposed;

        public int PoolSize => _currentSize;

        public OrtValuePool(int maxPoolSize = 50)
        {
            _maxPoolSize = maxPoolSize;
        }

        /// <summary>
        /// Creates an OrtValue from tensor data. Will reuse from pool if possible.
        /// Note: Actual pooling of OrtValue is limited by ONNX Runtime's API.
        /// This mainly tracks and manages the lifecycle.
        /// </summary>
        public OrtValue CreateFromTensor<T>(Memory<T> memory, long[] shape) where T : unmanaged
        {
            return OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                memory,
                shape);
        }

        /// <summary>
        /// Returns an OrtValue to be managed by the pool (for disposal).
        /// </summary>
        public void Track(OrtValue ortValue)
        {
            if (_currentSize < _maxPoolSize && !_disposed)
            {
                _pool.Add(ortValue);
                System.Threading.Interlocked.Increment(ref _currentSize);
            }
            else
            {
                ortValue?.Dispose();
            }
        }

        public void Dispose()
        {
            if (!_disposed)
            {
                while (_pool.TryTake(out var ortValue))
                {
                    ortValue?.Dispose();
                    System.Threading.Interlocked.Decrement(ref _currentSize);
                }

                _disposed = true;
            }
        }
    }

    /// <summary>
    /// Memory arena for batch processing with pre-allocated buffers.
    /// </summary>
    public class MemoryArena<T> : IDisposable where T : unmanaged
    {
        private readonly T[] _buffer;
        private int _offset;
        private readonly object _lock = new();

        public int Capacity { get; }
        public int Available => Capacity - _offset;
        public int Used => _offset;

        public MemoryArena(int capacity)
        {
            Capacity = capacity;
            _buffer = new T[capacity];
        }

        /// <summary>
        /// Allocates a span from the arena.
        /// </summary>
        public Span<T> Allocate(int count)
        {
            lock (_lock)
            {
                if (_offset + count > Capacity)
                    throw new OutOfMemoryException($"Arena exhausted. Requested: {count}, Available: {Available}");

                var span = _buffer.AsSpan(_offset, count);
                _offset += count;
                return span;
            }
        }

        /// <summary>
        /// Allocates and returns a memory segment.
        /// </summary>
        public Memory<T> AllocateMemory(int count)
        {
            lock (_lock)
            {
                if (_offset + count > Capacity)
                    throw new OutOfMemoryException($"Arena exhausted. Requested: {count}, Available: {Available}");

                var memory = _buffer.AsMemory(_offset, count);
                _offset += count;
                return memory;
            }
        }

        /// <summary>
        /// Resets the arena to allow reuse.
        /// </summary>
        public void Reset()
        {
            lock (_lock)
            {
                _offset = 0;
                Array.Clear(_buffer, 0, _buffer.Length);
            }
        }

        public void Dispose()
        {
            // Buffer will be garbage collected
        }
    }

    /// <summary>
    /// Pre-allocated tensor buffers for common audio lengths to avoid allocations.
    /// </summary>
    public class AudioBufferPool : IDisposable
    {
        private readonly Dictionary<int, ArrayPool<float>> _poolsBySize = new();
        private readonly int[] _commonSizes;

        public AudioBufferPool(params int[] commonSizes)
        {
            _commonSizes = commonSizes ?? new[] { 16000, 22050, 24000, 48000 }; // 1 second at common sample rates

            foreach (var size in _commonSizes)
            {
                _poolsBySize[size] = ArrayPool<float>.Create(size * 2, 50);
            }
        }

        /// <summary>
        /// Rents a buffer for the specified length.
        /// </summary>
        public float[] Rent(int length)
        {
            // Find closest common size
            int bestSize = _commonSizes[0];
            int minDiff = Math.Abs(length - bestSize);

            foreach (var size in _commonSizes)
            {
                int diff = Math.Abs(length - size);
                if (diff < minDiff && size >= length)
                {
                    bestSize = size;
                    minDiff = diff;
                }
            }

            if (_poolsBySize.TryGetValue(bestSize, out var pool) && bestSize >= length)
            {
                return pool.Rent(length);
            }

            // Fallback to shared pool
            return ArrayPool<float>.Shared.Rent(length);
        }

        /// <summary>
        /// Returns a buffer to the pool.
        /// </summary>
        public void Return(float[] buffer, bool clearArray = false)
        {
            int length = buffer.Length;

            foreach (var size in _commonSizes)
            {
                if (_poolsBySize.TryGetValue(size, out var pool) && length <= size * 2)
                {
                    pool.Return(buffer, clearArray);
                    return;
                }
            }

            // Fallback to shared pool
            ArrayPool<float>.Shared.Return(buffer, clearArray);
        }

        public void Dispose()
        {
            // ArrayPools don't need explicit disposal
            _poolsBySize.Clear();
        }
    }

    /// <summary>
    /// Monitors memory pressure and adjusts pool sizes accordingly.
    /// </summary>
    public class MemoryPressureMonitor
    {
        private readonly long _lowThreshold;
        private readonly long _highThreshold;
        private long _lastTotalMemory;

        public MemoryPressureMonitor(long lowThresholdMB = 100, long highThresholdMB = 500)
        {
            _lowThreshold = lowThresholdMB * 1024 * 1024;
            _highThreshold = highThresholdMB * 1024 * 1024;
            _lastTotalMemory = GC.GetTotalMemory(false);
        }

        /// <summary>
        /// Gets current memory pressure level.
        /// </summary>
        public MemoryPressureLevel GetPressureLevel()
        {
            long currentMemory = GC.GetTotalMemory(false);
            long delta = currentMemory - _lastTotalMemory;

            _lastTotalMemory = currentMemory;

            if (currentMemory > _highThreshold || delta > _highThreshold / 10)
                return MemoryPressureLevel.High;

            if (currentMemory > _lowThreshold)
                return MemoryPressureLevel.Medium;

            return MemoryPressureLevel.Low;
        }

        /// <summary>
        /// Suggests pool size based on memory pressure.
        /// </summary>
        public int SuggestPoolSize(int defaultSize)
        {
            return GetPressureLevel() switch
            {
                MemoryPressureLevel.Low => defaultSize * 2,
                MemoryPressureLevel.Medium => defaultSize,
                MemoryPressureLevel.High => defaultSize / 2,
                _ => defaultSize
            };
        }

        /// <summary>
        /// Forces garbage collection if memory pressure is high.
        /// </summary>
        public void CollectIfNeeded()
        {
            if (GetPressureLevel() == MemoryPressureLevel.High)
            {
                GC.Collect(2, GCCollectionMode.Optimized, false);
            }
        }
    }

    public enum MemoryPressureLevel
    {
        Low,
        Medium,
        High
    }

    /// <summary>
    /// Global tensor pools for common data types.
    /// </summary>
    public static class GlobalPools
    {
        public static TensorPool<float> FloatTensorPool { get; } = new(maxPoolSize: 100);
        public static TensorPool<int> IntTensorPool { get; } = new(maxPoolSize: 50);
        public static TensorPool<long> LongTensorPool { get; } = new(maxPoolSize: 50);
        public static AudioBufferPool AudioPool { get; } = new(16000, 22050, 24000, 44100, 48000);

        /// <summary>
        /// Clears all global pools.
        /// </summary>
        public static void ClearAll()
        {
            FloatTensorPool.Clear();
            IntTensorPool.Clear();
            LongTensorPool.Clear();
        }
    }

    /// <summary>
    /// Scoped memory tracker for debugging memory allocations.
    /// </summary>
    public sealed class MemoryScope : IDisposable
    {
        private readonly string _name;
        private readonly long _startMemory;
        private readonly DateTime _startTime;

        public MemoryScope(string name)
        {
            _name = name;
            _startMemory = GC.GetTotalMemory(false);
            _startTime = DateTime.UtcNow;
        }

        public void Dispose()
        {
            var endMemory = GC.GetTotalMemory(false);
            var duration = DateTime.UtcNow - _startTime;
            var memoryDelta = endMemory - _startMemory;

            Console.WriteLine($"[{_name}] Duration: {duration.TotalMilliseconds:F1}ms, " +
                            $"Memory delta: {memoryDelta / 1024.0:F1} KB");
        }
    }

    /// <summary>
    /// Batch allocator for efficiently allocating multiple tensors at once.
    /// </summary>
    public class BatchAllocator : IDisposable
    {
        private readonly List<IDisposable> _allocations = new();

        public PooledTensor<T> RentTensor<T>(params int[] dimensions) where T : unmanaged
        {
            var pool = GetPool<T>();
            var tensor = pool.Rent(dimensions);
            _allocations.Add(tensor);
            return tensor;
        }

        public float[] RentAudioBuffer(int length)
        {
            var buffer = GlobalPools.AudioPool.Rent(length);
            // Note: We need to track this for returning
            return buffer;
        }

        private static TensorPool<T> GetPool<T>() where T : unmanaged
        {
            if (typeof(T) == typeof(float))
                return (TensorPool<T>)(object)GlobalPools.FloatTensorPool;
            if (typeof(T) == typeof(int))
                return (TensorPool<T>)(object)GlobalPools.IntTensorPool;
            if (typeof(T) == typeof(long))
                return (TensorPool<T>)(object)GlobalPools.LongTensorPool;

            throw new NotSupportedException($"No pool available for type {typeof(T).Name}");
        }

        public void Dispose()
        {
            foreach (var allocation in _allocations)
            {
                allocation?.Dispose();
            }
            _allocations.Clear();
        }
    }
}
