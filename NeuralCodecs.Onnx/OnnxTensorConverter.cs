using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Numerics.Tensors;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Provides utilities for converting between .NET arrays and ONNX tensor formats.
    /// </summary>
    public static class OnnxTensorConverter
    {
        /// <summary>
        /// Converts a float array to a named ONNX value with the specified shape.
        /// </summary>
        /// <param name="name">The name of the input tensor.</param>
        /// <param name="data">The float data to convert.</param>
        /// <param name="shape">The tensor shape dimensions.</param>
        /// <returns>A named ONNX value containing the tensor data.</returns>
        public static NamedOnnxValue ToNamedOnnxValue(string name, float[] data, int[] shape)
        {
            var tensor = new DenseTensor<float>(data, shape);
            return NamedOnnxValue.CreateFromTensor(name, tensor);
        }

        /// <summary>
        /// Converts a float span to a named ONNX value with the specified shape.
        /// </summary>
        /// <param name="name">The name of the input tensor.</param>
        /// <param name="data">The float data to convert.</param>
        /// <param name="shape">The tensor shape dimensions.</param>
        /// <returns>A named ONNX value containing the tensor data.</returns>
        public static NamedOnnxValue ToNamedOnnxValue(string name, ReadOnlySpan<float> data, int[] shape)
        {
            var array = data.ToArray();
            return ToNamedOnnxValue(name, array, shape);
        }

        /// <summary>
        /// Converts a float memory span to a named ONNX value with the specified shape.
        /// </summary>
        /// <param name="name">The name of the input tensor.</param>
        /// <param name="data">The float data memory to convert.</param>
        /// <param name="shape">The tensor shape dimensions.</param>
        /// <returns>A named ONNX value containing the tensor data.</returns>
        public static NamedOnnxValue ToNamedOnnxValue(string name, Memory<float> data, int[] shape)
        {
            return ToNamedOnnxValue(name, data.Span, shape);
        }

        /// <summary>
        /// Converts a generic array to a named ONNX value with the specified shape.
        /// </summary>
        /// <typeparam name="T">The element type of the tensor.</typeparam>
        /// <param name="name">The name of the input tensor.</param>
        /// <param name="data">The data to convert.</param>
        /// <param name="shape">The tensor shape dimensions.</param>
        /// <returns>A named ONNX value containing the tensor data.</returns>
        public static NamedOnnxValue ToNamedOnnxValue<T>(string name, T[] data, int[] shape) where T : unmanaged
        {
            var tensor = new DenseTensor<T>(data, shape);
            return NamedOnnxValue.CreateFromTensor(name, tensor);
        }

        /// <summary>
        /// Extracts float data from an ONNX value.
        /// </summary>
        /// <param name="value">The ONNX value to extract data from.</param>
        /// <returns>A float array containing the tensor data.</returns>
        public static float[] FromOnnxValue(OrtValue value)
        {
            if (value.GetTensorTypeAndShape().ElementDataType != TensorElementType.Float)
            {
                throw new ArgumentException($"Expected Float tensor, got {value.GetTensorTypeAndShape().ElementDataType}");
            }

            var tensorInfo = value.GetTensorTypeAndShape();
            var data = new float[tensorInfo.ElementCount];
            value.GetTensorDataAsSpan<float>().CopyTo(data);
            return data;
        }

        /// <summary>
        /// Extracts typed data from an ONNX value.
        /// </summary>
        /// <typeparam name="T">The element type to extract.</typeparam>
        /// <param name="value">The ONNX value to extract data from.</param>
        /// <returns>An array containing the tensor data.</returns>
        public static T[] FromOnnxValue<T>(OrtValue value) where T : unmanaged
        {
            var tensorInfo = value.GetTensorTypeAndShape();
            var data = new T[tensorInfo.ElementCount];
            value.GetTensorDataAsSpan<T>().CopyTo(data);
            return data;
        }

        /// <summary>
        /// Extracts float data from an ONNX value as a memory span.
        /// </summary>
        /// <param name="value">The ONNX value to extract data from.</param>
        /// <returns>A memory span containing the tensor data.</returns>
        public static Memory<float> ToMemory(OrtValue value)
        {
            return new Memory<float>(FromOnnxValue(value));
        }

        /// <summary>
        /// Extracts float data from an ONNX value as a span.
        /// </summary>
        /// <param name="value">The ONNX value to extract data from.</param>
        /// <returns>A span containing the tensor data.</returns>
        public static Span<float> ToSpan(OrtValue value)
        {
            return value.GetTensorDataAsSpan<float>();
        }

        /// <summary>
        /// Gets the shape of an ONNX tensor value.
        /// </summary>
        /// <param name="value">The ONNX value to get the shape from.</param>
        /// <returns>An array representing the tensor shape.</returns>
        public static int[] GetShape(OrtValue value)
        {
            var tensorInfo = value.GetTensorTypeAndShape();
            return tensorInfo.Shape.Select(d => (int)d).ToArray();
        }

        /// <summary>
        /// Validates that a tensor has the expected shape.
        /// </summary>
        /// <param name="value">The ONNX value to validate.</param>
        /// <param name="expectedShape">The expected shape dimensions.</param>
        /// <returns>True if the shape matches, false otherwise.</returns>
        public static bool ValidateShape(OrtValue value, int[] expectedShape)
        {
            var actualShape = GetShape(value);
            if (actualShape.Length != expectedShape.Length)
                return false;

            for (int i = 0; i < actualShape.Length; i++)
            {
                if (expectedShape[i] != -1 && actualShape[i] != expectedShape[i])
                    return false;
            }

            return true;
        }

        /// <summary>
        /// Creates a dictionary of named ONNX values from a collection of tensors.
        /// </summary>
        /// <param name="tensors">Dictionary of tensor names to (data, shape) tuples.</param>
        /// <returns>A dictionary of named ONNX values.</returns>
        public static Dictionary<string, NamedOnnxValue> CreateInputDictionary(
            Dictionary<string, (float[] data, int[] shape)> tensors)
        {
            return tensors.ToDictionary(
                kvp => kvp.Key,
                kvp => ToNamedOnnxValue(kvp.Key, kvp.Value.data, kvp.Value.shape)
            );
        }

        /// <summary>
        /// Extracts float arrays from a collection of ONNX output values.
        /// </summary>
        /// <param name="outputs">Collection of ONNX output values.</param>
        /// <returns>A dictionary mapping output names to float arrays.</returns>
        public static Dictionary<string, float[]> ExtractOutputDictionary(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs)
        {
            var results = new Dictionary<string, float[]>();
            
            foreach (var output in outputs)
            {
                if (output.Value is Tensor<float> tensor)
                {
                    results[output.Name] = tensor.ToArray();
                }
                else
                {
                    results[output.Name] = FromOnnxValue(output.Value);
                }
            }
            
            return results;
        }

        /// <summary>
        /// Reshapes a flat array into the specified dimensions.
        /// </summary>
        /// <param name="data">The flat array to reshape.</param>
        /// <param name="shape">The target shape dimensions.</param>
        /// <returns>A named ONNX value with the reshaped data.</returns>
        public static NamedOnnxValue Reshape(string name, float[] data, int[] shape)
        {
            var expectedSize = shape.Aggregate(1, (a, b) => a * b);
            if (data.Length != expectedSize)
            {
                throw new ArgumentException($"Data length {data.Length} does not match expected size {expectedSize} for shape [{string.Join(", ", shape)}]");
            }

            return ToNamedOnnxValue(name, data, shape);
        }
    }
}
