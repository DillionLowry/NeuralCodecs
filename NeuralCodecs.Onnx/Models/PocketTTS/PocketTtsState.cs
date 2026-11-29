using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models.PocketTTS;

/// <summary>
/// Holds the streaming state tensors for one ONNX graph. Tensors are allocated by ONNX Runtime so a
/// graph output that passes an input through remains valid after the input is released.
/// </summary>
internal sealed class PocketTtsState : IDisposable
{
    private readonly OrtValue[] _values;
    private readonly bool[] _owned;
    private readonly PocketTtsStateEntry[] _entries;
    private bool _disposed;

    private PocketTtsState(PocketTtsStateEntry[] entries, OrtValue[] values, bool[] owned)
    {
        _entries = entries;
        _values = values;
        _owned = owned;
    }

    public ReadOnlySpan<OrtValue> Values => _values;

    /// <summary>
    /// Cache positions already used: the first <c>step</c> counter. Zero without one.
    /// </summary>
    public long Position
    {
        get
        {
            for (var i = 0; i < _entries.Length; i++)
            {
                if (_entries[i] is { Key: "step", DataType: "int64" })
                {
                    var step = _values[i].GetTensorDataAsSpan<long>();
                    return step.IsEmpty ? 0 : step[0];
                }
            }
            return 0;
        }
    }

    public static PocketTtsState Create(PocketTtsStateEntry[] entries)
    {
        var values = new OrtValue[entries.Length];
        var owned = new bool[entries.Length];
        var state = new PocketTtsState(entries, values, owned);
        try
        {
            for (var i = 0; i < entries.Length; i++)
            {
                values[i] = Allocate(entries[i]);
                owned[i] = true;
            }
            return state;
        }
        catch
        {
            state.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Loads a saved model state, resizing tensors to the shapes in the bundle manifest.
    /// </summary>
    public static PocketTtsState FromSafeTensors(string path, PocketTtsStateEntry[] entries)
    {
        var modules = SafeTensorFile.ReadModules(path);
        var state = Create(entries);
        try
        {
            foreach (var entry in entries.Select((value, index) => (value, index)))
            {
                if (entry.value.Module is not { } moduleName || entry.value.Key is not { } key
                    || !modules.TryGetValue(moduleName, out var module))
                {
                    continue;
                }

                if (!module.TryGetValue(key, out var tensor))
                {
                    if (key != "step")
                        continue;
                    tensor = SafeTensor.FromInt64(DeriveStep(module));
                }

                Adapt(tensor, entry.value, state._values[entry.index]);
            }
            return state;
        }
        catch
        {
            state.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a view of this state. Tensors are shared until a run replaces them.
    /// </summary>
    public PocketTtsState Borrow() =>
        new(_entries, (OrtValue[])_values.Clone(), new bool[_values.Length]);

    /// <summary>
    /// Takes ownership of the state outputs and clears them from <paramref name="outputs"/>.
    /// </summary>
    public void Adopt(OrtValue?[] outputs, int outputOffset)
    {
        for (var i = 0; i < _entries.Length; i++)
        {
            var index = outputOffset + _entries[i].Index;
            if ((uint)index >= (uint)outputs.Length)
            { 
                throw new InvalidOperationException(
                    $"State output {index} is missing: the run returned {outputs.Length} outputs.");
            }
            var next = outputs[index] ?? throw new InvalidOperationException(
                $"The model did not return state output {index}.");
            if (_owned[i])
                _values[i].Dispose();
            _values[i] = next;
            _owned[i] = true;
            outputs[index] = null;
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        for (var i = 0; i < _values.Length; i++)
        {
            if (_owned[i])
                _values[i]?.Dispose();
        }
    }

    private static OrtValue Allocate(PocketTtsStateEntry entry)
    {
        var type = entry.DataType switch
        {
            "float32" => TensorElementType.Float,
            "int64" => TensorElementType.Int64,
            "bool" => TensorElementType.Bool,
            _ => throw new NotSupportedException($"Unsupported PocketTTS state type '{entry.DataType}'.")
        };

        var value = OrtValue.CreateAllocatedTensorValue(OrtAllocator.DefaultInstance, type, entry.Shape);
        switch (type)
        {
            case TensorElementType.Float:
                value.GetTensorMutableDataAsSpan<float>().Fill(entry.Fill switch
                {
                    "nan" => float.NaN,
                    "ones" => 1f,
                    _ => 0f
                });
                break;

            case TensorElementType.Int64:
                value.GetTensorMutableDataAsSpan<long>().Fill(entry.Fill == "ones" ? 1L : 0L);
                break;

            default:
                value.GetTensorMutableDataAsSpan<bool>().Fill(entry.Fill == "ones");
                break;
        }
        return value;
    }

    private static long DeriveStep(Dictionary<string, SafeTensor> module)
    {
        if (module.TryGetValue("offset", out var offset) && !module.ContainsKey("end_offset"))
            return offset.ToInt64()[0];
        if (module.TryGetValue("current_end", out var currentEnd))
            return currentEnd.Shape[0];
        return 0;
    }

    private static void Adapt(SafeTensor source, PocketTtsStateEntry entry, OrtValue target)
    {
        switch (entry.DataType)
        {
            case "float32":
                AdaptValues<float>(source.ToSingle(), source.Shape, target.GetTensorMutableDataAsSpan<float>(), entry.Shape);
                break;

            case "int64":
                AdaptValues<long>(source.ToInt64(), source.Shape, target.GetTensorMutableDataAsSpan<long>(), entry.Shape);
                break;

            default:
                AdaptValues<bool>(source.ToBoolean(), source.Shape, target.GetTensorMutableDataAsSpan<bool>(), entry.Shape);
                break;
        }
    }

    /// <summary>
    /// Copies equal-sized tensors directly, otherwise copies the overlapping region.
    /// </summary>
    private static void AdaptValues<T>(ReadOnlySpan<T> source, long[] sourceShape, Span<T> target, long[] targetShape)
    {
        if (source.Length == target.Length)
        {
            source.CopyTo(target);
            return;
        }

        if (sourceShape.Length != targetShape.Length || sourceShape.Length == 0)
            return;

        var lengths = new long[sourceShape.Length];
        for (var i = 0; i < lengths.Length; i++)
        {
            lengths[i] = Math.Min(sourceShape[i], targetShape[i]);
            if (lengths[i] == 0)
                return;
        }

        CopyOverlap(source, target, lengths, Strides(sourceShape), Strides(targetShape), 0, 0, 0);
    }

    private static long[] Strides(long[] shape)
    {
        var strides = new long[shape.Length];
        var stride = 1L;
        for (var i = shape.Length - 1; i >= 0; i--)
        {
            strides[i] = stride;
            stride *= shape[i];
        }
        return strides;
    }

    private static void CopyOverlap<T>(
        ReadOnlySpan<T> source, Span<T> target, long[] lengths, long[] sourceStrides, long[] targetStrides,
        int dimension, long sourceOffset, long targetOffset)
    {
        if (dimension == lengths.Length - 1)
        {
            source.Slice((int)sourceOffset, (int)lengths[dimension]).CopyTo(target[(int)targetOffset..]);
            return;
        }

        for (var i = 0L; i < lengths[dimension]; i++)
        {
            CopyOverlap(source, target, lengths, sourceStrides, targetStrides, dimension + 1,
                sourceOffset + i * sourceStrides[dimension], targetOffset + i * targetStrides[dimension]);
        }
    }
}

/// <summary>
/// One tensor read from a safetensors file.
/// </summary>
internal sealed class SafeTensor(string dataType, long[] shape, byte[] data)
{
    public long[] Shape { get; } = shape;

    public static SafeTensor FromInt64(long value)
    {
        var bytes = new byte[sizeof(long)];
        BinaryPrimitives.WriteInt64LittleEndian(bytes, value);
        return new SafeTensor("I64", [1], bytes);
    }

    public float[] ToSingle()
    {
        var result = new float[ElementCount];
        for (var i = 0; i < result.Length; i++)
        {
            result[i] = dataType switch
            {
                "F32" => BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(i * 4)),
                "F64" => (float)BinaryPrimitives.ReadDoubleLittleEndian(data.AsSpan(i * 8)),
                "I32" => BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(i * 4)),
                "I64" => BinaryPrimitives.ReadInt64LittleEndian(data.AsSpan(i * 8)),
                "BOOL" => data[i] != 0 ? 1f : 0f,
                _ => throw UnsupportedType()
            };
        }
        return result;
    }

    public long[] ToInt64()
    {
        var result = new long[ElementCount];
        for (var i = 0; i < result.Length; i++)
        {
            result[i] = dataType switch
            {
                "I64" => BinaryPrimitives.ReadInt64LittleEndian(data.AsSpan(i * 8)),
                "I32" => BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(i * 4)),
                "F32" => (long)BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(i * 4)),
                "F64" => (long)BinaryPrimitives.ReadDoubleLittleEndian(data.AsSpan(i * 8)),
                "BOOL" => data[i] != 0 ? 1L : 0L,
                _ => throw UnsupportedType()
            };
        }
        return result;
    }

    public bool[] ToBoolean()
    {
        var result = new bool[ElementCount];
        for (var i = 0; i < result.Length; i++)
        {
            result[i] = dataType switch
            {
                "BOOL" => data[i] != 0,
                "I64" => BinaryPrimitives.ReadInt64LittleEndian(data.AsSpan(i * 8)) != 0,
                "I32" => BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(i * 4)) != 0,
                "F32" => BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(i * 4)) != 0,
                "F64" => BinaryPrimitives.ReadDoubleLittleEndian(data.AsSpan(i * 8)) != 0,
                _ => throw UnsupportedType()
            };
        }
        return result;
    }

    private int ElementCount => checked((int)Shape.Aggregate(1L, (total, size) => total * size));

    private NotSupportedException UnsupportedType() => new($"Unsupported safetensors type '{dataType}'.");
}

/// <summary>
/// Reads PocketTTS voice state files, whose tensor names have the form module/key.
/// </summary>
internal static class SafeTensorFile
{
    public static Dictionary<string, Dictionary<string, SafeTensor>> ReadModules(string path)
    {
        using var stream = File.OpenRead(path);
        Span<byte> lengthBytes = stackalloc byte[sizeof(long)];
        stream.ReadExactly(lengthBytes);
        var headerLength = BinaryPrimitives.ReadInt64LittleEndian(lengthBytes);
        if (headerLength <= 0 || headerLength > stream.Length - sizeof(long))
            throw new InvalidDataException($"'{path}' is not a valid safetensors file.");

        var header = new byte[headerLength];
        stream.ReadExactly(header);
        using var document = JsonDocument.Parse(Encoding.UTF8.GetString(header));
        var dataStart = sizeof(long) + headerLength;
        var modules = new Dictionary<string, Dictionary<string, SafeTensor>>();

        foreach (var property in document.RootElement.EnumerateObject())
        {
            if (property.Name == "__metadata__")
                continue;

            var separator = property.Name.IndexOf('/');
            if (separator <= 0)
                throw new InvalidDataException($"'{path}' has a tensor without a module name: {property.Name}.");

            var offsets = property.Value.GetProperty("data_offsets");
            var start = offsets[0].GetInt64();
            var end = offsets[1].GetInt64();
            if (start < 0 || end < start || dataStart + end > stream.Length)
                throw new InvalidDataException($"'{path}' has invalid offsets for {property.Name}.");

            var data = new byte[end - start];
            stream.Seek(dataStart + start, SeekOrigin.Begin);
            stream.ReadExactly(data);

            var shape = property.Value.GetProperty("shape").EnumerateArray().Select(item => item.GetInt64()).ToArray();
            var moduleName = property.Name[..separator];
            if (!modules.TryGetValue(moduleName, out var module))
                modules[moduleName] = module = [];
            module[property.Name[(separator + 1)..]] =
                new SafeTensor(property.Value.GetProperty("dtype").GetString()!, shape, data);
        }
        return modules;
    }
}