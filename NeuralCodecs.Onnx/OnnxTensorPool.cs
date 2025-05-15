using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Collections.Concurrent;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Represents a pooled tensor entry with metadata.
    /// </summary>
    internal class PooledTensor
    {
        public OrtValue Tensor { get; }
        public int[] Shape { get; }
        public TensorElementType ElementType { get; }
        public DateTime LastUsed { get; set; }
        public bool InUse { get; set; }

        public PooledTensor(OrtValue tensor, int[] shape, TensorElementType elementType)
        {
            Tensor = tensor;
            Shape = shape;
            ElementType = elementType;
            LastUsed = DateTime.UtcNow;
            InUse = false;
        }
    }

    /// <summary>
    /// Provides memory pooling for ONNX tensors to optimize repeated inference operations.
    /// Reduces garbage collection pressure and allocation overhead.
    /// </summary>
    public class OnnxTensorPool : IDisposable
    {
        private readonly ConcurrentQueue<PooledTensor> _availableTensors = new();
        private readonly ConcurrentDictionary<OrtValue, PooledTensor> _rentedTensors = new();
        private readonly object _lock = new();
        private readonly int _maxPoolSize;
        private readonly TimeSpan _maxIdleTime;
        private readonly Timer _cleanupTimer;
        private bool _disposed = false;

        /// <summary>
        /// Initializes a new instance of the <see cref="OnnxTensorPool"/> class.
        /// </summary>
        /// <param name="maxPoolSize">Maximum number of tensors to keep in the pool. Defaults to 100.</param>
        /// <param name="maxIdleTimeMinutes">Maximum time in minutes a tensor can stay idle before cleanup. Defaults to 5 minutes.</param>
        public OnnxTensorPool(int maxPoolSize = 100, int maxIdleTimeMinutes = 5)
        {
            _maxPoolSize = maxPoolSize;
            _maxIdleTime = TimeSpan.FromMinutes(maxIdleTimeMinutes);
            
            // Setup cleanup timer to run every minute
            _cleanupTimer = new Timer(CleanupExpiredTensors, null, TimeSpan.FromMinutes(1), TimeSpan.FromMinutes(1));
        }

        /// <summary>
        /// Gets the current number of available tensors in the pool.
        /// </summary>
        public int AvailableCount => _availableTensors.Count;

        /// <summary>
        /// Gets the current number of rented tensors.
        /// </summary>
        public int RentedCount => _rentedTensors.Count;

        /// <summary>
        /// Gets the total number of tensors managed by the pool.
        /// </summary>
        public int TotalCount => AvailableCount + RentedCount;

        /// <summary>
        /// Rents a tensor with the specified shape and element type from the pool.
        /// </summary>
        /// <param name="shape">The required tensor shape.</param>
        /// <param name="elementType">The required element type.</param>
        /// <returns>An OrtValue tensor that matches the requirements.</returns>
        public OrtValue RentTensor(int[] shape, TensorElementType elementType)
        {
            if (_disposed)
                throw new ObjectDisposedException(nameof(OnnxTensorPool));

            // Try to find a matching tensor in the pool
            PooledTensor? foundTensor = null;
            var tempList = new List<PooledTensor>();

            while (_availableTensors.TryDequeue(out var pooledTensor))
            {
                if (!pooledTensor.InUse && 
                    pooledTensor.ElementType == elementType && 
                    ShapesEqual(pooledTensor.Shape, shape))
                {
                    foundTensor = pooledTensor;
                    break;
                }
                else
                {
                    tempList.Add(pooledTensor);
                }
            }

            // Return non-matching tensors to the pool
            foreach (var tensor in tempList)
            {
                _availableTensors.Enqueue(tensor);
            }

            OrtValue result;
            if (foundTensor != null)
            {
                // Reuse existing tensor
                foundTensor.InUse = true;
                foundTensor.LastUsed = DateTime.UtcNow;
                result = foundTensor.Tensor;
            }
            else
            {
                // Create new tensor
                result = CreateTensor(shape, elementType);
                foundTensor = new PooledTensor(result, shape, elementType)
                {
                    InUse = true
                };
            }

            _rentedTensors[result] = foundTensor;
            return result;
        }

        /// <summary>
        /// Rents a named tensor for use as ONNX input.
        /// </summary>
        /// <param name="name">The name of the tensor.</param>
        /// <param name="shape">The required tensor shape.</param>
        /// <param name="elementType">The required element type. Defaults to Float.</param>
        /// <returns>A NamedOnnxValue containing the rented tensor.</returns>
        public NamedOnnxValue RentNamedTensor(string name, int[] shape, TensorElementType elementType = TensorElementType.Float)
        {
            var tensor = RentTensor(shape, elementType);
            
            // Create the named tensor based on element type
            switch (elementType)
            {
                case TensorElementType.Float:
                    var floatData = new float[CalculateSize(shape)];
                    return OnnxTensorConverter.ToNamedOnnxValue(name, floatData, shape);
                    
                case TensorElementType.Int32:
                    var intData = new int[CalculateSize(shape)];
                    return OnnxTensorConverter.ToNamedOnnxValue(name, intData, shape);
                    
                case TensorElementType.Int64:
                    var longData = new long[CalculateSize(shape)];
                    return OnnxTensorConverter.ToNamedOnnxValue(name, longData, shape);
                    
                default:
                    throw new NotSupportedException($"Element type {elementType} is not supported for named tensors.");
            }
        }

        /// <summary>
        /// Returns a rented tensor back to the pool for reuse.
        /// </summary>
        /// <param name="tensor">The tensor to return to the pool.</param>
        public void ReturnTensor(OrtValue tensor)
        {
            if (_disposed || tensor == null)
                return;

            if (_rentedTensors.TryRemove(tensor, out var pooledTensor))
            {
                pooledTensor.InUse = false;
                pooledTensor.LastUsed = DateTime.UtcNow;

                // Only return to pool if we haven't exceeded the maximum size
                if (TotalCount <= _maxPoolSize)
                {
                    _availableTensors.Enqueue(pooledTensor);
                }
                else
                {
                    // Pool is full, dispose the tensor
                    pooledTensor.Tensor.Dispose();
                }
            }
        }

        /// <summary>
        /// Returns a named tensor back to the pool.
        /// </summary>
        /// <param name="namedTensor">The named tensor to return.</param>
        public void ReturnNamedTensor(NamedOnnxValue namedTensor)
        {
            if (namedTensor?.Value != null)
            {
                ReturnTensor((OrtValue)namedTensor.Value);
            }
        }

        /// <summary>
        /// Clears all tensors from the pool and disposes them.
        /// </summary>
        public void Clear()
        {
            lock (_lock)
            {
                // Dispose all available tensors
                while (_availableTensors.TryDequeue(out var pooledTensor))
                {
                    pooledTensor.Tensor.Dispose();
                }

                // Dispose all rented tensors (this might cause issues if they're still in use)
                foreach (var kvp in _rentedTensors)
                {
                    kvp.Value.Tensor.Dispose();
                }
                _rentedTensors.Clear();
            }
        }

        /// <summary>
        /// Gets statistics about the pool usage.
        /// </summary>
        /// <returns>A dictionary containing pool statistics.</returns>
        public Dictionary<string, object> GetStatistics()
        {
            return new Dictionary<string, object>
            {
                ["AvailableCount"] = AvailableCount,
                ["RentedCount"] = RentedCount,
                ["TotalCount"] = TotalCount,
                ["MaxPoolSize"] = _maxPoolSize,
                ["MaxIdleTime"] = _maxIdleTime
            };
        }

        /// <summary>
        /// Preheats the pool with commonly used tensor shapes and types.
        /// </summary>
        /// <param name="commonShapes">Dictionary of common shapes and their element types.</param>
        /// <param name="countPerShape">Number of tensors to pre-allocate per shape. Defaults to 2.</param>
        public void Preheat(Dictionary<int[], TensorElementType> commonShapes, int countPerShape = 2)
        {
            foreach (var kvp in commonShapes)
            {
                for (int i = 0; i < countPerShape; i++)
                {
                    var tensor = CreateTensor(kvp.Key, kvp.Value);
                    var pooledTensor = new PooledTensor(tensor, kvp.Key, kvp.Value);
                    _availableTensors.Enqueue(pooledTensor);
                }
            }
        }

        /// <summary>
        /// Creates a new tensor with the specified shape and element type.
        /// </summary>
        /// <param name="shape">The tensor shape.</param>
        /// <param name="elementType">The element type.</param>
        /// <returns>A new OrtValue tensor.</returns>
        private static OrtValue CreateTensor(int[] shape, TensorElementType elementType)
        {
            var size = CalculateSize(shape);
            
            switch (elementType)
            {
                case TensorElementType.Float:
                    var floatData = new float[size];
                    return OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, floatData.AsMemory(), shape.Select(d => (long)d).ToArray());
                    
                case TensorElementType.Int32:
                    var intData = new int[size];
                    return OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, intData.AsMemory(), shape.Select(d => (long)d).ToArray());
                    
                case TensorElementType.Int64:
                    var longData = new long[size];
                    return OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, longData.AsMemory(), shape.Select(d => (long)d).ToArray());
                    
                default:
                    throw new NotSupportedException($"Element type {elementType} is not supported.");
            }
        }

        /// <summary>
        /// Calculates the total size of a tensor given its shape.
        /// </summary>
        /// <param name="shape">The tensor shape.</param>
        /// <returns>The total number of elements.</returns>
        private static int CalculateSize(int[] shape)
        {
            return shape.Aggregate(1, (a, b) => a * b);
        }

        /// <summary>
        /// Checks if two shapes are equal.
        /// </summary>
        /// <param name="shape1">The first shape.</param>
        /// <param name="shape2">The second shape.</param>
        /// <returns>True if the shapes are equal, false otherwise.</returns>
        private static bool ShapesEqual(int[] shape1, int[] shape2)
        {
            if (shape1.Length != shape2.Length)
                return false;

            for (int i = 0; i < shape1.Length; i++)
            {
                if (shape1[i] != shape2[i])
                    return false;
            }

            return true;
        }

        /// <summary>
        /// Cleanup timer callback that removes expired tensors from the pool.
        /// </summary>
        /// <param name="state">Timer state (unused).</param>
        private void CleanupExpiredTensors(object? state)
        {
            if (_disposed)
                return;

            var cutoffTime = DateTime.UtcNow - _maxIdleTime;
            var keepTensors = new List<PooledTensor>();
            var disposeTensors = new List<PooledTensor>();

            // Drain the queue and categorize tensors
            while (_availableTensors.TryDequeue(out var pooledTensor))
            {
                if (pooledTensor.LastUsed < cutoffTime)
                {
                    disposeTensors.Add(pooledTensor);
                }
                else
                {
                    keepTensors.Add(pooledTensor);
                }
            }

            // Return non-expired tensors to the queue
            foreach (var tensor in keepTensors)
            {
                _availableTensors.Enqueue(tensor);
            }

            // Dispose expired tensors
            foreach (var tensor in disposeTensors)
            {
                tensor.Tensor.Dispose();
            }
        }

        /// <summary>
        /// Disposes the tensor pool and all managed tensors.
        /// </summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                _cleanupTimer?.Dispose();
                Clear();
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }
    }

    /// <summary>
    /// Extension methods for convenient tensor pool usage.
    /// </summary>
    public static class TensorPoolExtensions
    {
        /// <summary>
        /// Creates a scoped tensor rental that automatically returns the tensor when disposed.
        /// </summary>
        /// <param name="pool">The tensor pool to rent from.</param>
        /// <param name="shape">The required tensor shape.</param>
        /// <param name="elementType">The required element type.</param>
        /// <returns>A disposable scope that manages the tensor rental.</returns>
        public static TensorRentalScope RentScoped(this OnnxTensorPool pool, int[] shape, TensorElementType elementType)
        {
            return new TensorRentalScope(pool, shape, elementType);
        }
    }

    /// <summary>
    /// Provides automatic tensor return to pool when disposed.
    /// </summary>
    public class TensorRentalScope : IDisposable
    {
        private readonly OnnxTensorPool _pool;
        private bool _disposed = false;

        /// <summary>
        /// Initializes a new instance of the <see cref="TensorRentalScope"/> class.
        /// </summary>
        /// <param name="pool">The tensor pool.</param>
        /// <param name="shape">The tensor shape.</param>
        /// <param name="elementType">The element type.</param>
        internal TensorRentalScope(OnnxTensorPool pool, int[] shape, TensorElementType elementType)
        {
            _pool = pool;
            Tensor = pool.RentTensor(shape, elementType);
        }

        /// <summary>
        /// Gets the rented tensor.
        /// </summary>
        public OrtValue Tensor { get; }

        /// <summary>
        /// Disposes the scope and returns the tensor to the pool.
        /// </summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                _pool.ReturnTensor(Tensor);
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }
    }
}
