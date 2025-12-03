using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Utils;
using System.Buffers;
using System.Collections.Concurrent;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models
{
    /// <summary>
        /// Model information structure.
        /// </summary>
        public readonly struct ModelInfo
        {
            public string ModelPath { get; init; }
            public string InputName { get; init; }
            public int[] InputShape { get; init; }
            public string InputType { get; init; }
            public string OutputName { get; init; }
            public int[] OutputShape { get; init; }
            public string OutputType { get; init; }
            public int SampleRate { get; init; }
            public int HopLength { get; init; }
        }
}