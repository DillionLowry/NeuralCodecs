using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// High-performance utilities for OrtValue operations with zero-copy tensor creation,
/// buffer reuse, and efficient memory management patterns.
/// </summary>
public static class OrtValueUtils
{
    /// <summary>
    /// Creates an OrtValue tensor from a managed array with memory pinning for zero-copy access.
    /// The array is pinned until the OrtValue is disposed.
    /// </summary>
    /// <typeparam name="T">Element type (float, int64, etc.)</typeparam>
    /// <param name="data">Source data array - MUST remain alive and unmodified while OrtValue is in use</param>
    /// <param name="shape">Tensor shape</param>
    /// <returns>OrtValue that pins the managed array</returns>
    /// <remarks>
    /// WARNING: The source array is pinned, not copied. The array must:
    /// 1. Remain alive (not garbage collected) while the OrtValue exists
    /// 2. Not be modified after binding if modifications shouldn't be seen by inference
    /// 3. Be disposed BEFORE the array goes out of scope
    /// </remarks>
    public static OrtValue CreateTensorFromArray<T>(T[] data, long[] shape) where T : unmanaged
    {
        return OrtValue.CreateTensorValueFromMemory(data, shape);
    }

    /// <summary>
    /// Creates an OrtValue tensor from a Memory&lt;T&gt; with zero-copy access.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="memory">Source memory</param>
    /// <param name="shape">Tensor shape</param>
    /// <returns>OrtValue tensor</returns>
    public static OrtValue CreateTensorFromMemory<T>(Memory<T> memory, long[] shape) where T : unmanaged
    {
        return OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, memory, shape);
    }

    /// <summary>
    /// Creates an OrtValue tensor from a rented array pool buffer.
    /// Returns a disposable wrapper that returns the buffer to the pool on disposal.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="pool">Array pool to rent from</param>
    /// <param name="length">Required buffer length</param>
    /// <param name="shape">Tensor shape</param>
    /// <returns>Pooled OrtValue that returns buffer on disposal</returns>
    public static PooledOrtValue<T> CreatePooledTensor<T>(ArrayPool<T> pool, int length, long[] shape) where T : unmanaged
    {
        var buffer = pool.Rent(length);
        var ortValue = OrtValue.CreateTensorValueFromMemory(buffer, shape);
        return new PooledOrtValue<T>(ortValue, buffer, pool);
    }

    /// <summary>
    /// Extracts data from an OrtValue tensor as a ReadOnlySpan&lt;T&gt; with zero-copy access.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="ortValue">Source OrtValue</param>
    /// <returns>ReadOnlySpan view of tensor data</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ReadOnlySpan<T> GetTensorSpan<T>(this OrtValue ortValue) where T : unmanaged
    {
        return ortValue.GetTensorDataAsSpan<T>();
    }

    /// <summary>
    /// Extracts data from an OrtValue tensor as a Memory&lt;T&gt;.
    /// WARNING: This method COPIES the data. For zero-copy access, use GetTensorSpan instead.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="ortValue">Source OrtValue</param>
    /// <returns>Memory containing a COPY of tensor data</returns>
    /// <remarks>
    /// This method allocates a new array and copies data. Prefer GetTensorSpan or 
    /// GetTensorDataAsSpan for zero-copy read access, or GetTensorMutableDataAsSpan 
    /// for zero-copy write access.
    /// </remarks>
    public static Memory<T> GetTensorMemory<T>(this OrtValue ortValue) where T : unmanaged
    {
        var span = ortValue.GetTensorDataAsSpan<T>();
        return span.ToArray().AsMemory();
    }

    /// <summary>
    /// Copies data from an OrtValue tensor to a destination span.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="ortValue">Source OrtValue</param>
    /// <param name="destination">Destination span</param>
    public static void CopyTensorTo<T>(this OrtValue ortValue, Span<T> destination) where T : unmanaged
    {
        var source = ortValue.GetTensorDataAsSpan<T>();
        source.CopyTo(destination);
    }

    /// <summary>
    /// Copies data to an OrtValue tensor from a source span.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="ortValue">Destination OrtValue</param>
    /// <param name="source">Source span</param>
    public static void CopyToTensor<T>(this OrtValue ortValue, ReadOnlySpan<T> source) where T : unmanaged
    {
        var destination = ortValue.GetTensorMutableDataAsSpan<T>();
        source.CopyTo(destination);
    }

    /// <summary>
    /// Gets the shape of an OrtValue tensor.
    /// </summary>
    /// <param name="ortValue">OrtValue to inspect</param>
    /// <returns>Tensor shape dimensions</returns>
    public static long[] GetTensorShape(this OrtValue ortValue)
    {
        var typeInfo = ortValue.GetTensorTypeAndShape();
        return typeInfo.Shape;
    }

    /// <summary>
    /// Gets the element type of an OrtValue tensor.
    /// </summary>
    /// <param name="ortValue">OrtValue to inspect</param>
    /// <returns>Element type</returns>
    public static TensorElementType GetElementType(this OrtValue ortValue)
    {
        var typeInfo = ortValue.GetTensorTypeAndShape();
        return typeInfo.ElementDataType;
    }

    /// <summary>
    /// Converts an OrtValue tensor to a managed array (with copy).
    /// Use GetTensorSpan for zero-copy access when possible.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="ortValue">Source OrtValue</param>
    /// <returns>Array copy of tensor data</returns>
    public static T[] ToArray<T>(this OrtValue ortValue) where T : unmanaged
    {
        return ortValue.GetTensorDataAsSpan<T>().ToArray();
    }

    /// <summary>
    /// Creates an OrtValue over a tensor's data. A <see cref="DenseTensor{T}"/> buffer is pinned rather
    /// than copied, so it must stay alive and unchanged until the OrtValue is disposed. Other tensor
    /// types are copied.
    /// </summary>
    /// <typeparam name="T">Element type.</typeparam>
    /// <param name="tensor">Source tensor.</param>
    /// <returns>A CPU OrtValue with the tensor's shape.</returns>
    public static OrtValue CreateFromTensor<T>(Tensor<T> tensor) where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(tensor);
        var dimensions = tensor.Dimensions;
        var shape = new long[dimensions.Length];
        for (var i = 0; i < shape.Length; i++)
            shape[i] = dimensions[i];

        return tensor is DenseTensor<T> dense
            ? OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, dense.Buffer, shape)
            : OrtValue.CreateTensorValueFromMemory(tensor.ToArray(), shape);
    }

    /// <summary>
    /// Copies a CPU OrtValue tensor into a managed <see cref="DenseTensor{T}"/> that stays valid after the
    /// OrtValue is disposed.
    /// </summary>
    /// <typeparam name="T">Element type.</typeparam>
    /// <param name="ortValue">Source tensor in CPU memory.</param>
    /// <returns>A tensor that owns a copy of the data.</returns>
    public static DenseTensor<T> ToDenseTensor<T>(this OrtValue ortValue) where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(ortValue);
        var shape = ortValue.GetTensorTypeAndShape().Shape;
        var dimensions = new int[shape.Length];
        for (var i = 0; i < shape.Length; i++)
            dimensions[i] = checked((int)shape[i]);
        return new DenseTensor<T>(ortValue.GetTensorDataAsSpan<T>().ToArray(), dimensions);
    }

    /// <summary>
    /// Creates a dictionary of OrtValues suitable for InferenceSession.Run input.
    /// </summary>
    /// <param name="inputs">Named input tensors</param>
    /// <returns>Dictionary for inference</returns>
    public static Dictionary<string, OrtValue> CreateInputDict(params (string name, OrtValue value)[] inputs)
    {
        return inputs.ToDictionary(x => x.name, x => x.value);
    }

    /// <summary>
    /// Resizes an OrtValue tensor by creating a new one with the specified shape.
    /// Data from the original tensor is copied if possible.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="ortValue">Original OrtValue</param>
    /// <param name="newShape">New tensor shape</param>
    /// <returns>New resized OrtValue</returns>
    public static OrtValue Resize<T>(this OrtValue ortValue, long[] newShape) where T : unmanaged
    {
        var newElementCount = newShape.Aggregate(1L, (a, b) => a * b);
        var newData = new T[newElementCount];
        
        var sourceSpan = ortValue.GetTensorDataAsSpan<T>();
        var copyCount = Math.Min(sourceSpan.Length, newData.Length);
        sourceSpan.Slice(0, copyCount).CopyTo(newData.AsSpan(0, copyCount));
        
        return OrtValue.CreateTensorValueFromMemory(newData, newShape);
    }

    /// <summary>
    /// Validates that an OrtValue has the expected shape and element type.
    /// </summary>
    /// <param name="ortValue">OrtValue to validate</param>
    /// <param name="expectedShape">Expected shape (null to skip shape check)</param>
    /// <param name="expectedType">Expected element type</param>
    /// <exception cref="InvalidOperationException">If validation fails</exception>
    public static void ValidateTensor(this OrtValue ortValue, long[]? expectedShape, TensorElementType expectedType)
    {
        var actualType = ortValue.GetElementType();
        if (actualType != expectedType)
        {
            throw new InvalidOperationException($"Expected tensor type {expectedType}, got {actualType}");
        }

        if (expectedShape != null)
        {
            var actualShape = ortValue.GetTensorShape();
            if (!actualShape.SequenceEqual(expectedShape))
            {
                throw new InvalidOperationException(
                    $"Expected shape [{string.Join(", ", expectedShape)}], got [{string.Join(", ", actualShape)}]");
            }
        }
    }
}

/// <summary>
/// Pooled OrtValue that returns its underlying buffer to an ArrayPool on disposal.
/// </summary>
/// <typeparam name="T">Element type</typeparam>
public sealed class PooledOrtValue<T> : IDisposable where T : unmanaged
{
    private OrtValue? _ortValue;
    private T[]? _buffer;
    private ArrayPool<T>? _pool;

    internal PooledOrtValue(OrtValue ortValue, T[] buffer, ArrayPool<T> pool)
    {
        _ortValue = ortValue;
        _buffer = buffer;
        _pool = pool;
    }

    /// <summary>
    /// Gets the underlying OrtValue.
    /// </summary>
    public OrtValue Value => _ortValue ?? throw new ObjectDisposedException(nameof(PooledOrtValue<T>));

    /// <summary>
    /// Implicit conversion to OrtValue for convenience.
    /// </summary>
    public static implicit operator OrtValue(PooledOrtValue<T> pooled) => pooled.Value;

    public void Dispose()
    {
        if (_ortValue != null)
        {
            _ortValue.Dispose();
            _ortValue = null;
        }

        if (_buffer != null && _pool != null)
        {
            _pool.Return(_buffer);
            _buffer = null;
            _pool = null;
        }
    }
}

/// <summary>
/// Pool for reusing OrtValue instances to minimize allocation overhead in inference loops.
/// Particularly useful for fixed-shape models where input/output dimensions don't change.
/// </summary>
/// <typeparam name="T">Element type</typeparam>
public sealed class OrtValuePool<T> : IDisposable where T : unmanaged
{
    private readonly ConcurrentBag<OrtValue> _pool = new();
    private readonly long[] _shape;
    private readonly int _maxPoolSize;
    private int _totalAllocated;
    private bool _disposed;

    /// <summary>
    /// Creates an OrtValue pool for tensors with a fixed shape.
    /// </summary>
    /// <param name="shape">Fixed tensor shape</param>
    /// <param name="maxPoolSize">Maximum number of pooled instances</param>
    public OrtValuePool(long[] shape, int maxPoolSize = 16)
    {
        _shape = shape ?? throw new ArgumentNullException(nameof(shape));
        _maxPoolSize = maxPoolSize;
    }

    /// <summary>
    /// Rents an OrtValue from the pool or creates a new one if the pool is empty.
    /// </summary>
    /// <returns>Rented OrtValue (must be returned via Return)</returns>
    public OrtValue Rent()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_pool.TryTake(out var ortValue))
        {
            return ortValue;
        }

        var elementCount = _shape.Aggregate(1L, (a, b) => a * b);
        var data = new T[elementCount];
        Interlocked.Increment(ref _totalAllocated);
        
        return OrtValue.CreateTensorValueFromMemory(data, _shape);
    }

    /// <summary>
    /// Returns an OrtValue to the pool for reuse.
    /// </summary>
    /// <param name="ortValue">OrtValue to return</param>
    public void Return(OrtValue ortValue)
    {
        if (_disposed)
        {
            ortValue?.Dispose();
            return;
        }

        if (ortValue == null)
            return;

        // Validate shape matches pool shape
        var shape = ortValue.GetTensorShape();
        if (!shape.SequenceEqual(_shape))
        {
            ortValue.Dispose();
            return;
        }

        // Only pool if we haven't exceeded max size
        if (_pool.Count < _maxPoolSize)
        {
            // Note: We don't clear the tensor data as it will be overwritten before next use.
            // If security is a concern (e.g., sensitive data), add span.Clear() here.
            _pool.Add(ortValue);
        }
        else
        {
            ortValue.Dispose();
        }
    }

    /// <summary>
    /// Gets statistics about the pool.
    /// </summary>
    public (int Available, int TotalAllocated) GetStats()
    {
        return (_pool.Count, _totalAllocated);
    }

    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;

        while (_pool.TryTake(out var ortValue))
        {
            ortValue.Dispose();
        }
    }
}

/// <summary>
/// Wrapper for creating reusable OrtValue instances with automatic pooling.
/// Simplifies the rent/return pattern with using statements.
/// </summary>
/// <typeparam name="T">Element type</typeparam>
public sealed class RentedOrtValue<T> : IDisposable where T : unmanaged
{
    private readonly OrtValuePool<T> _pool;
    private OrtValue? _ortValue;

    internal RentedOrtValue(OrtValuePool<T> pool, OrtValue ortValue)
    {
        _pool = pool;
        _ortValue = ortValue;
    }

    /// <summary>
    /// Gets the rented OrtValue.
    /// </summary>
    public OrtValue Value => _ortValue ?? throw new ObjectDisposedException(nameof(RentedOrtValue<T>));

    /// <summary>
    /// Gets a mutable span view of the tensor data.
    /// </summary>
    public Span<T> Span
    {
        get
        {
            if (_ortValue == null)
                throw new ObjectDisposedException(nameof(RentedOrtValue<T>));
            return _ortValue.GetTensorMutableDataAsSpan<T>();
        }
    }

    /// <summary>
    /// Implicit conversion to OrtValue.
    /// </summary>
    public static implicit operator OrtValue(RentedOrtValue<T> rented) => rented.Value;

    public void Dispose()
    {
        if (_ortValue != null)
        {
            _pool.Return(_ortValue);
            _ortValue = null;
        }
    }
}

/// <summary>
/// Extension methods for OrtValuePool.
/// </summary>
public static class OrtValuePoolExtensions
{
    /// <summary>
    /// Rents an OrtValue from the pool with automatic return on disposal.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="pool">Pool to rent from</param>
    /// <returns>Rented OrtValue wrapper</returns>
    public static RentedOrtValue<T> RentScoped<T>(this OrtValuePool<T> pool) where T : unmanaged
    {
        var ortValue = pool.Rent();
        return new RentedOrtValue<T>(pool, ortValue);
    }
}
