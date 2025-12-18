using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Provides utility methods for ONNX tensor operations and conversions.
/// </summary>
/// <remarks>
/// <para>
/// <b>LEGACY API NOTICE:</b> This utility uses DenseTensor and NamedOnnxValue which are the older 
/// ONNX Runtime C# API. For new code, prefer using <see cref="OrtValueUtils"/> which provides:
/// </para>
/// <list type="bullet">
/// <item>Zero-copy tensor creation with OrtValue</item>
/// <item>Better performance through memory pinning</item>
/// <item>I/O binding support for GPU optimization</item>
/// <item>Buffer pooling for reduced allocations</item>
/// </list>
/// <para>
/// This class remains useful for interop with existing code that uses DenseTensor,
/// or when you need multi-dimensional array conversions.
/// </para>
/// </remarks>
public static class OnnxTensorUtils
{
    /// <summary>
    /// Creates a DenseTensor from a 1D array.
    /// </summary>
    public static DenseTensor<T> CreateTensor<T>(T[] data, int[] dimensions)
    {
        ArgumentNullException.ThrowIfNull(data);
        ArgumentNullException.ThrowIfNull(dimensions);

        var tensor = new DenseTensor<T>(dimensions);
        data.AsSpan().CopyTo(tensor.Buffer.Span);
        return tensor;
    }

    /// <summary>
    /// Creates a DenseTensor with specified shape and fills it from a flat array.
    /// </summary>
    public static DenseTensor<T> CreateTensorFromFlat<T>(T[] flatData, params int[] dimensions)
    {
        ArgumentNullException.ThrowIfNull(flatData);
        if (dimensions == null || dimensions.Length == 0)
            throw new ArgumentException("Dimensions must be specified", nameof(dimensions));

        var expectedSize = dimensions.Aggregate(1, (acc, dim) => acc * dim);
        if (flatData.Length != expectedSize)
            throw new ArgumentException(
                $"Flat data length ({flatData.Length}) doesn't match dimensions ({expectedSize})",
                nameof(flatData));

        var tensor = new DenseTensor<T>(dimensions);
        flatData.AsSpan().CopyTo(tensor.Buffer.Span);
        return tensor;
    }

    /// <summary>
    /// Creates a DenseTensor from a 2D array.
    /// </summary>
    public static DenseTensor<T> CreateTensor<T>(T[,] data)
    {
        ArgumentNullException.ThrowIfNull(data);

        var dim0 = data.GetLength(0);
        var dim1 = data.GetLength(1);
        var tensor = new DenseTensor<T>(new[] { dim0, dim1 });

        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                tensor[i, j] = data[i, j];
            }
        }

        return tensor;
    }

    /// <summary>
    /// Creates a DenseTensor from a 3D array.
    /// </summary>
    public static DenseTensor<T> CreateTensor<T>(T[,,] data)
    {
        ArgumentNullException.ThrowIfNull(data);

        var dim0 = data.GetLength(0);
        var dim1 = data.GetLength(1);
        var dim2 = data.GetLength(2);
        var tensor = new DenseTensor<T>(new[] { dim0, dim1, dim2 });

        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                for (int k = 0; k < dim2; k++)
                {
                    tensor[i, j, k] = data[i, j, k];
                }
            }
        }

        return tensor;
    }

    /// <summary>
    /// Converts a tensor to a 1D array.
    /// </summary>
    public static T[] ToArray<T>(Tensor<T> tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);

        var array = new T[tensor.Length];
        var span = array.AsSpan();
        
        if (tensor is DenseTensor<T> denseTensor)
        {
            denseTensor.Buffer.Span.CopyTo(span);
        }
        else
        {
            // Fallback for non-dense tensors
            int index = 0;
            foreach (var value in tensor)
            {
                array[index++] = value;
            }
        }

        return array;
    }

    /// <summary>
    /// Converts a tensor to a 2D array.
    /// </summary>
    public static T[,] ToArray2D<T>(Tensor<T> tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (tensor.Dimensions.Length != 2)
            throw new ArgumentException($"Tensor must be 2D, got {tensor.Dimensions.Length}D", nameof(tensor));

        var dim0 = tensor.Dimensions[0];
        var dim1 = tensor.Dimensions[1];
        var array = new T[dim0, dim1];

        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                array[i, j] = tensor[i, j];
            }
        }

        return array;
    }

    /// <summary>
    /// Converts a tensor to a 3D array.
    /// </summary>
    public static T[,,] ToArray3D<T>(Tensor<T> tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (tensor.Dimensions.Length != 3)
            throw new ArgumentException($"Tensor must be 3D, got {tensor.Dimensions.Length}D", nameof(tensor));

        var dim0 = tensor.Dimensions[0];
        var dim1 = tensor.Dimensions[1];
        var dim2 = tensor.Dimensions[2];
        var array = new T[dim0, dim1, dim2];

        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                for (int k = 0; k < dim2; k++)
                {
                    array[i, j, k] = tensor[i, j, k];
                }
            }
        }

        return array;
    }

    /// <summary>
    /// Creates an OrtValue from a memory span for efficient tensor creation.
    /// </summary>
    public static OrtValue CreateOrtValue<T>(Memory<T> memory, long[] shape) where T : unmanaged
    {
        return OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance,
            memory,
            shape);
    }

    /// <summary>
    /// Creates a list of NamedOnnxValue inputs from a dictionary.
    /// </summary>
    public static List<NamedOnnxValue> CreateInputs(Dictionary<string, Tensor<float>> inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);

        return inputs.Select(kvp => NamedOnnxValue.CreateFromTensor(kvp.Key, kvp.Value)).ToList();
    }

    /// <summary>
    /// Creates a list of NamedOnnxValue inputs from tensors.
    /// </summary>
    public static List<NamedOnnxValue> CreateInputs(params (string name, Tensor<float> tensor)[] inputs)
    {
        return inputs.Select(input => NamedOnnxValue.CreateFromTensor(input.name, input.tensor)).ToList();
    }

    /// <summary>
    /// Extracts tensor data as a span for efficient access.
    /// </summary>
    public static Span<T> GetTensorSpan<T>(Tensor<T> tensor)
    {
        if (tensor is DenseTensor<T> denseTensor)
        {
            return denseTensor.Buffer.Span;
        }

        throw new NotSupportedException("Span extraction only supported for DenseTensor");
    }

    /// <summary>
    /// Reshapes a flat array into specified dimensions.
    /// </summary>
    public static T[,] Reshape2D<T>(T[] flatArray, int dim0, int dim1)
    {
        ArgumentNullException.ThrowIfNull(flatArray);
        if (flatArray.Length != dim0 * dim1)
            throw new ArgumentException($"Array length {flatArray.Length} doesn't match dimensions {dim0}x{dim1}");

        var result = new T[dim0, dim1];
        int index = 0;
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                result[i, j] = flatArray[index++];
            }
        }

        return result;
    }

    /// <summary>
    /// Reshapes a flat array into specified 3D dimensions.
    /// </summary>
    public static T[,,] Reshape3D<T>(T[] flatArray, int dim0, int dim1, int dim2)
    {
        ArgumentNullException.ThrowIfNull(flatArray);
        if (flatArray.Length != dim0 * dim1 * dim2)
            throw new ArgumentException($"Array length {flatArray.Length} doesn't match dimensions {dim0}x{dim1}x{dim2}");

        var result = new T[dim0, dim1, dim2];
        int index = 0;
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                for (int k = 0; k < dim2; k++)
                {
                    result[i, j, k] = flatArray[index++];
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Flattens a 2D array to 1D.
    /// </summary>
    public static T[] Flatten<T>(T[,] array)
    {
        ArgumentNullException.ThrowIfNull(array);

        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var result = new T[dim0 * dim1];

        int index = 0;
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                result[index++] = array[i, j];
            }
        }

        return result;
    }

    /// <summary>
    /// Flattens a 3D array to 1D.
    /// </summary>
    public static T[] Flatten<T>(T[,,] array)
    {
        ArgumentNullException.ThrowIfNull(array);

        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var dim2 = array.GetLength(2);
        var result = new T[dim0 * dim1 * dim2];

        int index = 0;
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                for (int k = 0; k < dim2; k++)
                {
                    result[index++] = array[i, j, k];
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Gets the shape/dimensions of a tensor as an array.
    /// </summary>
    public static int[] GetShape<T>(Tensor<T> tensor)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        return tensor.Dimensions.ToArray();
    }

    /// <summary>
    /// Calculates the total number of elements in a tensor shape.
    /// </summary>
    public static int GetElementCount(int[] shape)
    {
        if (shape == null || shape.Length == 0) return 0;
        return shape.Aggregate(1, (acc, dim) => acc * dim);
    }
}
