using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System;
using System.Collections.Generic;
using System.Linq;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Utilities for OrtIoBinding, GPU memory binding, and model chaining.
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
            foreach (var (name, value) in inputs)
            {
                binding.BindInput(name, value);
            }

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
            foreach (var (name, value) in inputs)
            {
                binding.BindInput(name, value);
            }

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

        binding.SynchronizeBoundOutputs();

        return binding.GetOutputValues();
    }

    /// <summary>
    /// Extracts outputs from IoBinding as a dictionary by output name.
    /// The caller must dispose both the returned dictionary values and the
    /// IDisposableReadOnlyCollection returned as the out parameter.
    /// </summary>
    /// <param name="session">Inference session</param>
    /// <param name="binding">IoBinding after inference</param>
    /// <param name="outputCollection">The disposable output collection. Caller must dispose this.</param>
    /// <returns>Dictionary mapping output names to OrtValues. Dispose outputCollection instead of each OrtValue individually.</returns>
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
/// Reusable IoBinding wrapper that manages binding lifecycle and pre-allocated buffers.
/// </summary>
public sealed class ReusableIoBinding : IDisposable
{
    private readonly InferenceSession _session;
    private OrtIoBinding? _binding;
    private readonly Dictionary<string, OrtValue> _inputBuffers = [];
    private readonly Dictionary<string, OrtValue> _outputBuffers = [];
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

    /// <summary>
    /// Releases the binding and the buffers it allocated.
    /// </summary>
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
/// Supports multi-model pipelines, such as encoder to decoder or ASR to TTS.
/// </summary>
/// <remarks>
/// Each stage after the first receives the outputs of the previous stage whose names match its own
/// input names. An output mapping adds or replaces inputs with outputs of any earlier stage. The
/// chain owns the outputs of every stage except the last until the next <see cref="Run"/> or
/// <see cref="Dispose"/>. The caller owns the collection that <see cref="Run"/> returns.
/// </remarks>
public sealed class ModelChain : IDisposable
{
    private readonly List<(InferenceSession session, string name)> _stages = [];
    private readonly Dictionary<string, Dictionary<string, OrtValue>> _intermediateOutputs = [];
    private readonly List<IDisposableReadOnlyCollection<OrtValue>> _intermediateResults = [];
    private bool _disposed;

    /// <summary>
    /// Adds a model stage to the chain.
    /// </summary>
    /// <param name="session">Inference session for this stage</param>
    /// <param name="stageName">Unique name for this stage</param>
    /// <returns>This ModelChain for fluent API</returns>
    /// <exception cref="ArgumentException">Another stage already has <paramref name="stageName"/>.</exception>
    public ModelChain AddStage(InferenceSession session, string stageName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(session);
        ArgumentException.ThrowIfNullOrEmpty(stageName);
        if (_stages.Exists(stage => stage.name == stageName))
            throw new ArgumentException($"A stage named '{stageName}' was already added.", nameof(stageName));

        _stages.Add((session, stageName));
        return this;
    }

    /// <summary>
    /// Runs the model chain with the specified initial inputs.
    /// </summary>
    /// <param name="initialInputs">Inputs for the first stage</param>
    /// <param name="outputMapping">Optional mapping of outputs of earlier stages to inputs of
    /// later stages. Format: ["stage1:output1->stage2:input1", "stage1:output2->stage3:input2"]</param>
    /// <param name="runOptions">Optional run options. The chain does not dispose them.</param>
    /// <returns>Outputs from the final stage. The caller disposes them.</returns>
    /// <exception cref="InvalidOperationException">No stages were added.</exception>
    /// <exception cref="ArgumentException">A mapping is malformed, names an unknown stage, output or
    /// input, or reads from a stage that does not run before its target stage.</exception>
    public IDisposableReadOnlyCollection<OrtValue> Run(
        Dictionary<string, OrtValue> initialInputs,
        string[]? outputMapping = null,
        RunOptions? runOptions = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(initialInputs);

        if (_stages.Count == 0)
        {
            throw new InvalidOperationException("No stages added to model chain");
        }

        var mappings = ParseMappings(outputMapping);
        ReleaseIntermediates();

        RunOptions? ownedRunOptions = runOptions is null ? new RunOptions() : null;
        var effectiveRunOptions = runOptions ?? ownedRunOptions!;
        try
        {
            IReadOnlyDictionary<string, OrtValue> currentInputs = initialInputs;
            for (int i = 0; i < _stages.Count; i++)
            {
                var (session, stageName) = _stages[i];
                if (i > 0)
                    currentInputs = BuildStageInputs(i, mappings);

                var results = session.Run(effectiveRunOptions, currentInputs, session.OutputNames);
                if (i == _stages.Count - 1)
                    return results;

                _intermediateResults.Add(results);
                var stageOutputs = new Dictionary<string, OrtValue>(session.OutputNames.Count);
                for (int j = 0; j < session.OutputNames.Count; j++)
                {
                    stageOutputs[session.OutputNames[j]] = results[j];
                }
                _intermediateOutputs[stageName] = stageOutputs;
            }

            throw new InvalidOperationException("Chain execution failed");
        }
        finally
        {
            ownedRunOptions?.Dispose();
        }
    }

    private Dictionary<string, OrtValue> BuildStageInputs(
        int stageIndex, List<(string SourceStage, string Output, string TargetStage, string Input)> mappings)
    {
        var (session, stageName) = _stages[stageIndex];
        var previousOutputs = _intermediateOutputs[_stages[stageIndex - 1].name];

        var inputs = new Dictionary<string, OrtValue>();
        foreach (var inputName in session.InputMetadata.Keys)
        {
            if (previousOutputs.TryGetValue(inputName, out var value))
                inputs[inputName] = value;
        }

        foreach (var mapping in mappings)
        {
            if (mapping.TargetStage == stageName)
                inputs[mapping.Input] = _intermediateOutputs[mapping.SourceStage][mapping.Output];
        }

        return inputs;
    }

    private List<(string SourceStage, string Output, string TargetStage, string Input)> ParseMappings(string[]? outputMapping)
    {
        var mappings = new List<(string, string, string, string)>();
        if (outputMapping is null)
            return mappings;

        foreach (var entry in outputMapping)
        {
            var sides = entry?.Split("->") ?? [];
            var source = sides.Length == 2 ? sides[0].Split(':') : [];
            var target = sides.Length == 2 ? sides[1].Split(':') : [];
            if (source.Length != 2 || target.Length != 2 ||
                Array.Exists(source, string.IsNullOrWhiteSpace) || Array.Exists(target, string.IsNullOrWhiteSpace))
            {
                throw new ArgumentException(
                    $"Mapping '{entry}' must have the form 'stage:output->stage:input'.", nameof(outputMapping));
            }

            var (sourceStage, output) = (source[0].Trim(), source[1].Trim());
            var (targetStage, input) = (target[0].Trim(), target[1].Trim());
            int sourceIndex = _stages.FindIndex(stage => stage.name == sourceStage);
            int targetIndex = _stages.FindIndex(stage => stage.name == targetStage);
            if (sourceIndex < 0 || targetIndex < 0)
                throw new ArgumentException($"Mapping '{entry}' names a stage that was not added.", nameof(outputMapping));
            if (sourceIndex >= targetIndex)
            {
                throw new ArgumentException(
                    $"Mapping '{entry}' must read from a stage that runs before '{targetStage}'.", nameof(outputMapping));
            }

            if (!_stages[sourceIndex].session.OutputMetadata.ContainsKey(output))
                throw new ArgumentException($"Stage '{sourceStage}' has no output '{output}'.", nameof(outputMapping));
            if (!_stages[targetIndex].session.InputMetadata.ContainsKey(input))
                throw new ArgumentException($"Stage '{targetStage}' has no input '{input}'.", nameof(outputMapping));

            mappings.Add((sourceStage, output, targetStage, input));
        }

        return mappings;
    }

    /// <summary>
    /// Gets intermediate outputs from a specific stage. They stay valid until the next
    /// <see cref="Run"/> or <see cref="Dispose"/>. The last stage's outputs are not kept here.
    /// </summary>
    /// <param name="stageName">Name of the stage</param>
    /// <returns>Outputs from that stage</returns>
    /// <exception cref="KeyNotFoundException">The stage does not exist, has not run, or is the last stage.</exception>
    public Dictionary<string, OrtValue> GetStageOutputs(string stageName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        return _intermediateOutputs.TryGetValue(stageName, out var outputs)
            ? outputs
            : throw new KeyNotFoundException($"Stage '{stageName}' not found or not yet executed");
    }

    private void ReleaseIntermediates()
    {
        foreach (var results in _intermediateResults)
        {
            results.Dispose();
        }
        _intermediateResults.Clear();
        _intermediateOutputs.Clear();
    }

    /// <summary>
    /// Releases the intermediate outputs. The sessions belong to the caller and are not disposed.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;
        ReleaseIntermediates();
    }
}
