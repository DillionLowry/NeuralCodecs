using System.Buffers.Binary;
using System.Text;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Parses NumPy .npy float arrays (float32 or float64, either byte order, C or Fortran order) into
/// row-major float32 data.
/// </summary>
internal static class NpyParser
{
    private static ReadOnlySpan<byte> Magic => [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];

    /// <summary>
    /// Parses an .npy file. A scalar array returns an empty shape and one element.
    /// </summary>
    /// <exception cref="InvalidDataException">The bytes are not a well-formed .npy file.</exception>
    /// <exception cref="NotSupportedException">The dtype is not float32 or float64.</exception>
    public static (int[] Shape, float[] Data) Parse(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 10 || !bytes[..6].SequenceEqual(Magic))
            throw new InvalidDataException("Not a valid .npy file.");

        byte major = bytes[6];
        int headerStart;
        long headerLength;
        switch (major)
        {
            case 1:
                headerLength = BinaryPrimitives.ReadUInt16LittleEndian(bytes[8..]);
                headerStart = 10;
                break;

            case 2 or 3:
                if (bytes.Length < 12)
                    throw new InvalidDataException("Truncated .npy header.");
                headerLength = BinaryPrimitives.ReadUInt32LittleEndian(bytes[8..]);
                headerStart = 12;
                break;

            default:
                throw new NotSupportedException($"Unsupported .npy format version {major}.");
        }

        if (headerStart + headerLength > bytes.Length)
            throw new InvalidDataException("The .npy header extends past the end of the file.");

        // Version 3 headers are UTF-8; ASCII is a subset, so UTF-8 decodes every version.
        var header = Encoding.UTF8.GetString(bytes.Slice(headerStart, (int)headerLength));
        int dataStart = headerStart + (int)headerLength;

        var descr = ReadQuotedValue(header, "descr");
        var shape = ReadShape(header);
        var fortranOrder = ReadFortranOrder(header);

        var (elementSize, isDouble) = descr[1..] switch
        {
            "f4" => (sizeof(float), false),
            "f8" => (sizeof(double), true),
            _ => throw new NotSupportedException($"Unsupported npy dtype: {descr}")
        };

        // NumPy writes '|' only for single-byte types, but some third-party writers use it for
        // floats; those are read in native order, as '=' is.
        bool bigEndian = descr[0] switch
        {
            '<' => false,
            '>' => true,
            '=' or '|' => !BitConverter.IsLittleEndian,
            _ => throw new NotSupportedException($"Unsupported npy byte order in dtype: {descr}")
        };

        long count = 1;
        foreach (var dim in shape)
            count *= dim;
        if (count > Array.MaxLength)
            throw new InvalidDataException($"The .npy array has {count} elements, which exceeds the supported size.");

        long byteCount = count * elementSize;
        if (dataStart + byteCount > bytes.Length)
            throw new InvalidDataException(
                $"The .npy data needs {byteCount} bytes, but only {bytes.Length - dataStart} follow the header.");

        var source = bytes.Slice(dataStart, (int)byteCount);
        var data = new float[count];
        for (int i = 0; i < data.Length; i++)
        {
            var element = source.Slice(i * elementSize, elementSize);
            data[i] = isDouble
                ? (float)(bigEndian ? BinaryPrimitives.ReadDoubleBigEndian(element) : BinaryPrimitives.ReadDoubleLittleEndian(element))
                : bigEndian ? BinaryPrimitives.ReadSingleBigEndian(element) : BinaryPrimitives.ReadSingleLittleEndian(element);
        }

        if (fortranOrder && shape.Length > 1)
            data = FortranToRowMajor(data, shape);

        return (shape, data);
    }

    private static float[] FortranToRowMajor(float[] source, int[] shape)
    {
        int rank = shape.Length;
        var result = new float[source.Length];
        var index = new int[rank];

        // Fortran strides: the first axis varies fastest.
        var strides = new long[rank];
        long stride = 1;
        for (int axis = 0; axis < rank; axis++)
        {
            strides[axis] = stride;
            stride *= shape[axis];
        }

        // Walk the destination in row-major order, keeping a multi-index of the current element.
        for (int i = 0; i < result.Length; i++)
        {
            long offset = 0;
            for (int axis = 0; axis < rank; axis++)
                offset += index[axis] * strides[axis];
            result[i] = source[offset];

            for (int axis = rank - 1; axis >= 0; axis--)
            {
                if (++index[axis] < shape[axis])
                    break;
                index[axis] = 0;
            }
        }

        return result;
    }

    private static int FindValueStart(string header, string key)
    {
        var keyIndex = header.IndexOf($"'{key}'", StringComparison.Ordinal);
        if (keyIndex < 0)
            throw new InvalidDataException($"The .npy header has no '{key}' entry.");

        var colon = header.IndexOf(':', keyIndex + key.Length + 2);
        if (colon < 0)
            throw new InvalidDataException($"The .npy header entry '{key}' has no value.");

        int start = colon + 1;
        while (start < header.Length && char.IsWhiteSpace(header[start]))
            start++;
        return start;
    }

    private static string ReadQuotedValue(string header, string key)
    {
        int start = FindValueStart(header, key);
        if (start >= header.Length || header[start] is not ('\'' or '"'))
            throw new InvalidDataException($"The .npy header entry '{key}' is not a string.");

        char quote = header[start];
        int end = header.IndexOf(quote, start + 1);
        if (end < 0)
            throw new InvalidDataException($"The .npy header entry '{key}' is not terminated.");

        var value = header[(start + 1)..end];
        if (value.Length < 2)
            throw new InvalidDataException($"The .npy header entry '{key}' is malformed: '{value}'.");
        return value;
    }

    private static int[] ReadShape(string header)
    {
        int start = FindValueStart(header, "shape");
        if (start >= header.Length || header[start] != '(')
            throw new InvalidDataException("The .npy header 'shape' entry is not a tuple.");

        int end = header.IndexOf(')', start);
        if (end < 0)
            throw new InvalidDataException("The .npy header 'shape' entry is not terminated.");

        var parts = header[(start + 1)..end].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var shape = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!int.TryParse(parts[i], System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out shape[i]))
                throw new InvalidDataException($"The .npy shape has an invalid dimension '{parts[i]}'.");
        }
        return shape;
    }

    private static bool ReadFortranOrder(string header)
    {
        // Absent means C order, which is what NumPy writes by default.
        if (header.IndexOf("'fortran_order'", StringComparison.Ordinal) < 0)
            return false;

        int start = FindValueStart(header, "fortran_order");
        var rest = header.AsSpan(start);
        if (rest.StartsWith("True", StringComparison.Ordinal))
            return true;
        if (rest.StartsWith("False", StringComparison.Ordinal))
            return false;
        throw new InvalidDataException("The .npy header 'fortran_order' entry is not True or False.");
    }
}
