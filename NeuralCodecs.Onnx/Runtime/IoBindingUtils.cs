using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// High-performance utilities for OrtIoBinding to enable zero-copy inference,
/// GPU memory binding, and efficient model chaining.
/// </summary>
public static class IoBindingUtils
{
    /// <summary>
    /// Creates and configures an OrtIoBinding with the specified inputs and output allocations.
    /// </summary>
    /// <param name="session">Inference session</param>
    /// <param name="inputs">Named input tensors</param>
    /// <param name="outputNames">Names of outputs to bind</param>
    /// <param name="memoryInfo">Memory info for output allocation (null for default CPU)</param>
    /// <returns>Configured IoBinding</returns>
    public static OrtIoBinding CreateBinding(
        InferenceSession session,
        Dictionary<string, OrtValue> inputs,
        IEnumerable<string> outputNames,
        OrtMemoryInfo? memoryInfo = null)
    {
        var binding = session.CreateIoBinding();
        
        try
        {
            // Bind inputs
            foreach (var (name, value) in inputs)
            {
                binding.BindInput(name, value);
            }

            // Bind outputs
            memoryInfo ??= OrtMemoryInfo.DefaultInstance;
            foreach (var outputName in outputNames)
            {
                binding.BindOutputToDevice(outputName, memoryInfo);
            }

            return binding;
        }
        catch
        {
            binding.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Runs a session with IoBinding, letting ONNX Runtime allocate outputs of any shape.
    /// </summary>
    /// <param name="session">Inference session.</param>
    /// <param name="inputs">Named inputs, in any memory the session accepts.</param>
    /// <param name="outputNames">Outputs to compute, in the order they are returned.</param>
    /// <param name="outputMemory">Memory for every output, or null to use each output's own device as the
    /// session reports it (device memory for a CUDA session).</param>
    /// <returns>The outputs. The caller disposes them.</returns>
    public static IDisposableReadOnlyCollection<OrtValue> Run(
        InferenceSession session,
        IReadOnlyList<KeyValuePair<string, OrtValue>> inputs,
        IReadOnlyList<string> outputNames,
        OrtMemoryInfo? outputMemory = null)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(outputNames);

        using var binding = session.CreateIoBinding();
        foreach (var (name, value) in inputs)
            binding.BindInput(name, value);

        if (outputMemory is not null)
        {
            foreach (var name in outputNames)
                binding.BindOutputToDevice(name, outputMemory);
        }
        else
        {
            using var memoryInfos = session.GetMemoryInfosForOutputs();
            var allOutputs = session.OutputNames;
            foreach (var name in outputNames)
            {
                var index = -1;
                for (var i = 0; i < allOutputs.Count; i++)
                {
                    if (allOutputs[i] == name)
                    {
                        index = i;
                        break;
                    }
                }
                if (index < 0)
                    throw new ArgumentException($"The session has no output named '{name}'.", nameof(outputNames));
                binding.BindOutputToDevice(name, memoryInfos[index]);
            }
        }

        using var runOptions = new RunOptions();
        session.RunWithBinding(runOptions, binding);
        return binding.GetOutputValues();
    }

    /// <summary>
    /// Creates an IoBinding that reuses pre-allocated output buffers for maximum efficiency.
    /// </summary>
    /// <param name="session">Inference session</param>
    /// <param name="inputs">Named input tensors</param>
    /// <param name="outputs">Named pre-allocated output tensors</param>
    /// <returns>Configured IoBinding</returns>
    public static OrtIoBinding CreateBindingWithOutputs(
        InferenceSession session,
        Dictionary<string, OrtValue> inputs,
        Dictionary<string, OrtValue> outputs)
    {
        var binding = session.CreateIoBinding();
        
        try
        {
            // Bind inputs
            foreach (var (name, value) in inputs)
            {
                binding.BindInput(name, value);
            }

            // Bind pre-allocated outputs
            foreach (var (name, value) in outputs)
            {
                binding.BindOutput(name, value);
            }

            return binding;
        }
        catch
        {
            binding.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Runs inference using IoBinding and extracts output values.
    /// Includes synchronization calls for proper GPU execution provider support.
    /// </summary>
    /// <param name="session">Inference session</param>
    /// <param name="binding">Configured IoBinding</param>
    /// <param name="runOptions">Optional run options</param>
    /// <returns>Named output tensors</returns>
    public static IDisposableReadOnlyCollection<OrtValue> RunWithBinding(
        InferenceSession session,
        OrtIoBinding binding,
        RunOptions? runOptions = null)
    {
        // Synchronize inputs before running (ensures data is on device for GPU providers)
        binding.SynchronizeBoundInputs();

        if (runOptions != null)
        {
            session.RunWithBinding(runOptions, binding);
        }
        else
        {
            using var defaultRunOptions = new RunOptions();
            session.RunWithBinding(defaultRunOptions, binding);
        }

        // Synchronize outputs after running (ensures data is available for reading)
        binding.SynchronizeBoundOutputs();

        return binding.GetOutputValues();
    }

    /// <summary>
    /// Extracts outputs from IoBinding as a dictionary by output name.
    /// IMPORTANT: Caller is responsible for disposing both the returned dictionary values
    /// and the IDisposableReadOnlyCollection returned as the out parameter.
    /// </summary>
    /// <param name="session">Inference session</param>
    /// <param name="binding">IoBinding after inference</param>
    /// <param name="outputCollection">The disposable output collection - caller must dispose this</param>
    /// <returns>Dictionary mapping output names to OrtValues (do not dispose individually, dispose outputCollection)</returns>
    public static Dictionary<string, OrtValue> GetOutputDict(
        InferenceSession session,
        OrtIoBinding binding,
        out IDisposableReadOnlyCollection<OrtValue> outputCollection)
    {
        var outputNames = session.OutputNames;
        outputCollection = binding.GetOutputValues();
        
        var result = new Dictionary<string, OrtValue>();
        for (int i = 0; i < outputNames.Count && i < outputCollection.Count; i++)
        {
            result[outputNames[i]] = outputCollection[i];
        }
        
        return result;
    }

    /// <summary>
    /// Extracts outputs from IoBinding as a dictionary by output name.
    /// This overload copies the output data, making the returned dictionary safe to use
    /// after the binding is cleared or disposed.
    /// </summary>
    /// <param name="session">Inference session</param>
    /// <param name="binding">IoBinding after inference</param>
    /// <returns>Dictionary mapping output names to copied output arrays</returns>
    public static Dictionary<string, (TensorElementType Type, long[] Shape, Array Data)> GetOutputDictCopy(
        InferenceSession session,
        OrtIoBinding binding)
    {
        var outputNames = session.OutputNames;
        using var outputs = binding.GetOutputValues();
        
        var result = new Dictionary<string, (TensorElementType, long[], Array)>();
        for (int i = 0; i < outputNames.Count && i < outputs.Count; i++)
        {
            var output = outputs[i];
            var typeAndShape = output.GetTensorTypeAndShape();
            var shape = typeAndShape.Shape;
            var elementType = typeAndShape.ElementDataType;
            
            // Copy data based on element type
            Array data = elementType switch
            {
                TensorElementType.Float => output.GetTensorDataAsSpan<float>().ToArray(),
                TensorElementType.Double => output.GetTensorDataAsSpan<double>().ToArray(),
                TensorElementType.Int32 => output.GetTensorDataAsSpan<int>().ToArray(),
                TensorElementType.Int64 => output.GetTensorDataAsSpan<long>().ToArray(),
                TensorElementType.Int16 => output.GetTensorDataAsSpan<short>().ToArray(),
                TensorElementType.Int8 => output.GetTensorDataAsSpan<sbyte>().ToArray(),
                TensorElementType.UInt8 => output.GetTensorDataAsSpan<byte>().ToArray(),
                TensorElementType.UInt16 => output.GetTensorDataAsSpan<ushort>().ToArray(),
                TensorElementType.UInt32 => output.GetTensorDataAsSpan<uint>().ToArray(),
                TensorElementType.UInt64 => output.GetTensorDataAsSpan<ulong>().ToArray(),
                TensorElementType.Bool => output.GetTensorDataAsSpan<bool>().ToArray(),
                _ => throw new NotSupportedException($"Element type {elementType} not supported for copy")
            };
            
            result[outputNames[i]] = (elementType, shape, data);
        }
        
        return result;
    }

    /// <summary>
    /// Clears all input and output bindings to prepare for reuse.
    /// </summary>
    /// <param name="binding">IoBinding to clear</param>
    public static void ClearBindings(OrtIoBinding binding)
    {
        binding.ClearBoundInputs();
        binding.ClearBoundOutputs();
    }

    /// <summary>
    /// Rebinds inputs on an existing IoBinding for efficient reuse.
    /// </summary>
    /// <param name="binding">IoBinding to update</param>
    /// <param name="inputs">New input tensors</param>
    public static void RebindInputs(OrtIoBinding binding, Dictionary<string, OrtValue> inputs)
    {
        binding.ClearBoundInputs();
        foreach (var (name, value) in inputs)
        {
            binding.BindInput(name, value);
        }
    }

    /// <summary>
    /// Rebinds outputs on an existing IoBinding for efficient reuse.
    /// </summary>
    /// <param name="binding">IoBinding to update</param>
    /// <param name="outputs">New output tensors or memory allocations</param>
    public static void RebindOutputs(OrtIoBinding binding, Dictionary<string, OrtValue> outputs)
    {
        binding.ClearBoundOutputs();
        foreach (var (name, value) in outputs)
        {
            binding.BindOutput(name, value);
        }
    }
}

/// <summary>
/// Reusable IoBinding wrapper that manages binding lifecycle and provides convenient methods
/// for high-performance inference with pre-allocated buffers.
/// </summary>
public sealed class ReusableIoBinding : IDisposable
{
    private readonly InferenceSession _session;
    private OrtIoBinding? _binding;
    private readonly Dictionary<string, OrtValue> _inputBuffers = new();
    private readonly Dictionary<string, OrtValue> _outputBuffers = new();
    private bool _disposed;

    /// <summary>
    /// Creates a reusable IoBinding for the specified session.
    /// </summary>
    /// <param name="session">Inference session</param>
    public ReusableIoBinding(InferenceSession session)
    {
        _session = session ?? throw new ArgumentNullException(nameof(session));
        _binding = session.CreateIoBinding();
    }

    /// <summary>
    /// Allocates or replaces an input buffer with the specified name and shape.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="name">Input name</param>
    /// <param name="shape">Tensor shape</param>
    /// <returns>The allocated OrtValue for the input</returns>
    public OrtValue AllocateInput<T>(string name, long[] shape) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_inputBuffers.TryGetValue(name, out var existing))
        {
            existing.Dispose();
        }

        var elementCount = shape.Aggregate(1L, (a, b) => a * b);
        var data = new T[elementCount];
        var ortValue = OrtValue.CreateTensorValueFromMemory(data, shape);
        _inputBuffers[name] = ortValue;

        return ortValue;
    }

    /// <summary>
    /// Allocates or replaces an output buffer with the specified name and shape.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="name">Output name</param>
    /// <param name="shape">Tensor shape</param>
    /// <returns>The allocated OrtValue for the output</returns>
    public OrtValue AllocateOutput<T>(string name, long[] shape) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_outputBuffers.TryGetValue(name, out var existing))
        {
            existing.Dispose();
        }

        var elementCount = shape.Aggregate(1L, (a, b) => a * b);
        var data = new T[elementCount];
        var ortValue = OrtValue.CreateTensorValueFromMemory(data, shape);
        _outputBuffers[name] = ortValue;

        return ortValue;
    }

    /// <summary>
    /// Gets an input buffer by name.
    /// </summary>
    /// <param name="name">Input name</param>
    /// <returns>Input OrtValue</returns>
    /// <exception cref="KeyNotFoundException">If input not found</exception>
    public OrtValue GetInput(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _inputBuffers[name];
    }

    /// <summary>
    /// Gets an output buffer by name.
    /// </summary>
    /// <param name="name">Output name</param>
    /// <returns>Output OrtValue</returns>
    /// <exception cref="KeyNotFoundException">If output not found</exception>
    public OrtValue GetOutput(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _outputBuffers[name];
    }

    /// <summary>
    /// Sets the data for an input buffer from a source span.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="name">Input name</param>
    /// <param name="data">Source data</param>
    public void SetInputData<T>(string name, ReadOnlySpan<T> data) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        var ortValue = _inputBuffers[name];
        var span = ortValue.GetTensorMutableDataAsSpan<T>();
        data.CopyTo(span);
    }

    /// <summary>
    /// Gets the data from an output buffer as a span.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="name">Output name</param>
    /// <returns>Output data span</returns>
    public ReadOnlySpan<T> GetOutputData<T>(string name) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        var ortValue = _outputBuffers[name];
        return ortValue.GetTensorDataAsSpan<T>();
    }

    /// <summary>
    /// Updates the IoBinding with current input/output buffers.
    /// </summary>
    public void UpdateBindings()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_binding == null)
        {
            _binding = _session.CreateIoBinding();
        }
        else
        {
            _binding.ClearBoundInputs();
            _binding.ClearBoundOutputs();
        }

        foreach (var (name, value) in _inputBuffers)
        {
            _binding.BindInput(name, value);
        }

        foreach (var (name, value) in _outputBuffers)
        {
            _binding.BindOutput(name, value);
        }
    }

    /// <summary>
    /// Runs inference with the current bindings.
    /// Includes synchronization calls for proper GPU execution provider support.
    /// </summary>
    /// <param name="runOptions">Optional run options</param>
    public void Run(RunOptions? runOptions = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_binding == null)
        {
            throw new InvalidOperationException("IoBinding not configured. Call UpdateBindings first.");
        }

        // Synchronize inputs before running (ensures data is on device for GPU providers)
        _binding.SynchronizeBoundInputs();

        if (runOptions != null)
        {
            _session.RunWithBinding(runOptions, _binding);
        }
        else
        {
            using var defaultRunOptions = new RunOptions();
            _session.RunWithBinding(defaultRunOptions, _binding);
        }

        // Synchronize outputs after running (ensures data is available for reading)
        _binding.SynchronizeBoundOutputs();
    }

    /// <summary>
    /// Convenience method to update bindings and run inference in one call.
    /// </summary>
    /// <param name="runOptions">Optional run options</param>
    public void UpdateAndRun(RunOptions? runOptions = null)
    {
        UpdateBindings();
        Run(runOptions);
    }

    /// <summary>
    /// Gets statistics about allocated buffers.
    /// </summary>
    /// <returns>Number of input and output buffers</returns>
    public (int InputCount, int OutputCount) GetBufferStats()
    {
        return (_inputBuffers.Count, _outputBuffers.Count);
    }

    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;

        _binding?.Dispose();
        _binding = null;

        foreach (var ortValue in _inputBuffers.Values)
        {
            ortValue.Dispose();
        }
        _inputBuffers.Clear();

        foreach (var ortValue in _outputBuffers.Values)
        {
            ortValue.Dispose();
        }
        _outputBuffers.Clear();
    }
}

/// <summary>
/// Helper for chaining models together by feeding outputs from one model as inputs to another.
/// Enables efficient multi-model pipelines (e.g., Encoder → Decoder, ASR → TTS).
/// </summary>
public sealed class ModelChain : IDisposable
{
    private readonly List<(InferenceSession session, string name)> _stages = new();
    private readonly Dictionary<string, Dictionary<string, OrtValue>> _intermediateOutputs = new();
    private bool _disposed;

    /// <summary>
    /// Adds a model stage to the chain.
    /// </summary>
    /// <param name="session">Inference session for this stage</param>
    /// <param name="stageName">Unique name for this stage</param>
    /// <returns>This ModelChain for fluent API</returns>
    public ModelChain AddStage(InferenceSession session, string stageName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        _stages.Add((session, stageName));
        return this;
    }

    /// <summary>
    /// Runs the model chain with the specified initial inputs.
    /// </summary>
    /// <param name="initialInputs">Inputs for the first stage</param>
    /// <param name="outputMapping">Optional mapping of output names between stages. 
    /// Format: ["stage1:output1->stage2:input1", "stage1:output2->stage2:input2"]</param>
    /// <param name="runOptions">Optional run options</param>
    /// <returns>Outputs from the final stage</returns>
    public IDisposableReadOnlyCollection<OrtValue> Run(
        Dictionary<string, OrtValue> initialInputs,
        string[]? outputMapping = null,
        RunOptions? runOptions = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_stages.Count == 0)
        {
            throw new InvalidOperationException("No stages added to model chain");
        }

        // Clear previous intermediate outputs
        foreach (var outputs in _intermediateOutputs.Values)
        {
            foreach (var value in outputs.Values)
            {
                value.Dispose();
            }
            outputs.Clear();
        }
        _intermediateOutputs.Clear();

        var currentInputs = initialInputs;
        IDisposableReadOnlyCollection<OrtValue>? finalOutputs = null;

        for (int i = 0; i < _stages.Count; i++)
        {
            var (session, stageName) = _stages[i];

            // Run current stage
            finalOutputs?.Dispose();
            
            using var defaultRO = runOptions ?? new RunOptions();
            finalOutputs = session.Run(defaultRO, currentInputs, session.OutputNames);

            // Store intermediate outputs
            if (i < _stages.Count - 1)
            {
                var stageOutputs = new Dictionary<string, OrtValue>();
                for (int j = 0; j < session.OutputNames.Count; j++)
                {
                    stageOutputs[session.OutputNames[j]] = finalOutputs[j];
                }
                _intermediateOutputs[stageName] = stageOutputs;

                // Prepare inputs for next stage (by default, use outputs as inputs with same names)
                currentInputs = stageOutputs;
            }
        }

        return finalOutputs ?? throw new InvalidOperationException("Chain execution failed");
    }

    /// <summary>
    /// Gets intermediate outputs from a specific stage.
    /// </summary>
    /// <param name="stageName">Name of the stage</param>
    /// <returns>Outputs from that stage</returns>
    public Dictionary<string, OrtValue> GetStageOutputs(string stageName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        return _intermediateOutputs.TryGetValue(stageName, out var outputs)
            ? outputs
            : throw new KeyNotFoundException($"Stage '{stageName}' not found or not yet executed");
    }

    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;

        foreach (var outputs in _intermediateOutputs.Values)
        {
            foreach (var value in outputs.Values)
            {
                value.Dispose();
            }
        }
        _intermediateOutputs.Clear();
    }
}
