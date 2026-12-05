using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// One allocation of <see cref="Rows"/> rows in host or device memory, with tensors over its first
/// rows or over a single row. The tensors do not own the memory, so dispose them before the buffer.
/// </summary>
/// <remarks>
/// Rows are contiguous, so the first n rows of a [rows, ...] tensor form a valid [n, ...] tensor.
/// A tensor over the same memory keeps its address, which lets a captured CUDA graph or an I/O
/// binding stay valid for every batch size up to <see cref="Rows"/>.
/// </remarks>
internal sealed class RowBuffer : IDisposable
{
    private readonly OrtValue _memory;
    private readonly OrtMemoryInfo _info;
    private readonly nint _pointer;
    private readonly long[] _rowShape;
    private readonly long _rowBytes;

    /// <summary>Allocates a buffer of equally shaped rows.</summary>
    /// <param name="allocator">Allocator of the memory, such as a session's CUDA allocator or the CPU allocator.</param>
    /// <param name="type">Element type.</param>
    /// <param name="rows">Number of rows.</param>
    /// <param name="rowShape">Shape of one row, without the row dimension.</param>
    /// <exception cref="NotSupportedException">The buffer would be larger than <see cref="MaxBytes"/>.</exception>
    public RowBuffer(OrtAllocator allocator, TensorElementType type, int rows, params long[] rowShape)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        Type = type;
        Rows = rows;
        _rowShape = rowShape;
        _rowBytes = RowBytes(type, rowShape);
        var bytes = checked(_rowBytes * rows);
        if (bytes > MaxBytes)
            throw new NotSupportedException($"A buffer of {bytes} bytes is larger than the {MaxBytes} bytes one buffer can hold.");
        _memory = OrtValue.CreateAllocatedTensorValue(allocator, type, [rows, .. rowShape]);
        _info = allocator.Info;
        _pointer = DataAddress(_memory);
    }

    /// <summary>
    /// Returns the address of a tensor's data. ORT-allocated tensors use native (unmanaged) memory
    /// that the GC never moves, so this pointer stays valid for the lifetime of the OrtValue.
    /// The <c>fixed</c> block satisfies the compiler. For native-backed spans it is a no-op.
    /// </summary>
    private static unsafe nint DataAddress(OrtValue value)
    {
        fixed (byte* data = value.GetTensorMutableRawData())
            return (nint)data;
    }

    /// <summary>
    /// Largest buffer size in bytes. The data address comes from a span, whose length is an int,
    /// and ONNX Runtime 1.32 has no other public way to get it.
    /// </summary>
    public const long MaxBytes = int.MaxValue;

    /// <summary>Returns the size in bytes of one row of the given shape.</summary>
    public static long RowBytes(TensorElementType type, params long[] rowShape) =>
        ElementSize(type) * rowShape.Aggregate(1L, (product, dimension) => checked(product * dimension));

    /// <summary>Gets the number of rows.</summary>
    public int Rows { get; }

    /// <summary>Gets the element type.</summary>
    public TensorElementType Type { get; }

    /// <summary>
    /// Creates a tensor over the first <paramref name="count"/> rows, with shape
    /// [count, ...] or, when <paramref name="shape"/> is given, that shape.
    /// </summary>
    public OrtValue First(int count, long[]? shape = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(count, Rows);
        return OrtValue.CreateTensorValueWithData(
            _info, Type, shape ?? [count, .. _rowShape], _pointer, count * _rowBytes);
    }

    /// <summary>Creates a tensor [1, ...] over row <paramref name="index"/>.</summary>
    public OrtValue Row(int index)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, Rows);
        return OrtValue.CreateTensorValueWithData(
            _info, Type, [1, .. _rowShape], _pointer + (nint)(index * _rowBytes), _rowBytes);
    }

    private static long ElementSize(TensorElementType type) => type switch
    {
        TensorElementType.Float or TensorElementType.Int32 => 4,
        TensorElementType.Float16 or TensorElementType.BFloat16 => 2,
        TensorElementType.Int64 => 8,
        TensorElementType.Bool => 1,
        _ => throw new NotSupportedException($"Element type {type} is not supported.")
    };

    public void Dispose() => _memory.Dispose();
}
