using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;
using System.Globalization;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs a talker with a fixed-capacity KV cache: <c>talker.onnx</c> of a NeuralCodecs export or
/// <c>talker_static.onnx</c> of a mixed-precision onnx-community folder.
/// </summary>
/// <remarks>
/// Each layer's key and value buffer [1, KV, capacity, D] is bound as both past input and present
/// output, and the GroupQueryAttention operator writes each new position in place. Positions are
/// cache indices, as in <see cref="CommunityTalker"/>.
/// On CUDA with <see cref="OrtDeviceCopy"/>, decode steps read and write fixed GPU buffers and
/// replay a captured CUDA graph, which stays valid until the buffers are reallocated for a larger
/// capacity. Otherwise, on CPU or when CUDA graphs are unavailable, every call runs normally with
/// the cache in the session's device memory.
/// </remarks>
internal sealed class StaticTalker : IDisposable
{
    public const string SubModel = "talker_static";
    private const string EmbedsInput = "inputs_embeds";
    private const string LengthInput = "seqlens_k";
    private const string CapacityInput = "total_sequence_length";
    private const string LogitsOutput = "logits";
    private const string HiddenOutput = "hidden_states";
    private const int CapacityStep = 1024;

    private readonly OrtSession _session;
    private readonly OrtMemoryInfo? _deviceMemory;
    private readonly OrtAllocator? _deviceAllocator;
    private readonly RunOptions _plainOptions = new();
    private readonly string[] _pastNames;
    private readonly TensorElementType _kvType;
    private readonly int _kvHeads;
    private readonly int _headDim;
    private readonly int _hiddenSize;
    private readonly int _vocabulary;
    private readonly int _maxCapacity;

    // Step buffers. With CUDA graphs, host values are staged through OrtDeviceCopy into fixed
    // device buffers. Without, the host buffers are bound directly.
    private readonly OrtValue _stepLengthHost = OrtTensor.AllocInt([1]);
    private readonly OrtValue _logitsHost;
    private readonly OrtValue _hiddenHost;
    private readonly OrtValue? _stepEmbeds;
    private readonly OrtValue? _stepLength;
    private readonly OrtValue? _stepLogits;
    private readonly OrtValue? _stepHidden;

    private OrtValue[] _cache = [];
    private OrtValue? _capacityHost;
    private OrtIoBinding? _stepBinding;
    private RunOptions? _graphOptions;
    private int _graphId;

    private StaticTalker(OrtSession session, bool useCudaGraph, int hiddenSize, int vocabulary, int maxCapacity)
    {
        _session = session;
        UsesCudaGraph = useCudaGraph;
        RunsOnCuda = OnnxSessionFactory.RunsOnCuda(session.Session);
        _hiddenSize = hiddenSize;
        _vocabulary = vocabulary;
        _maxCapacity = maxCapacity;
        _pastNames = [.. session.InputNames.Where(n => n.StartsWith("past_key_values.", StringComparison.Ordinal))];
        var past = session.InputMetadata[_pastNames[0]];
        _kvType = past.ElementDataType;
        _kvHeads = past.Dimensions[1];
        _headDim = past.Dimensions[3];
        if (useCudaGraph)
            _plainOptions.AddRunConfigEntry("gpu_graph_id", "-1");

        try
        {
            _logitsHost = OrtTensor.AllocFloat([1, 1, vocabulary]);
            _hiddenHost = OrtTensor.AllocFloat([1, 1, hiddenSize]);
            if (RunsOnCuda)
            {
                _deviceMemory = OnnxSessionFactory.CreateDeviceMemoryInfo(session.Session);
                _deviceAllocator = new OrtAllocator(session.Session, _deviceMemory);
            }
            if (useCudaGraph)
            {
                _stepEmbeds = OrtValue.CreateAllocatedTensorValue(_deviceAllocator!, TensorElementType.Float, [1, 1, hiddenSize]);
                _stepLength = OrtValue.CreateAllocatedTensorValue(_deviceAllocator!, TensorElementType.Int32, [1]);
                _stepLogits = OrtValue.CreateAllocatedTensorValue(_deviceAllocator!, TensorElementType.Float, [1, 1, vocabulary]);
                _stepHidden = OrtValue.CreateAllocatedTensorValue(_deviceAllocator!, TensorElementType.Float, [1, 1, hiddenSize]);
            }
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned, and disposes the session.
            Dispose();
            throw;
        }
    }

    /// <summary>Gets whether decode steps replay a captured CUDA graph.</summary>
    public bool UsesCudaGraph { get; }

    /// <summary>Gets whether the session runs on CUDA.</summary>
    public bool RunsOnCuda { get; }

    /// <summary>
    /// Opens the static talker, or returns null when the export does not list it.
    /// </summary>
    /// <remarks>
    /// On CUDA with <see cref="OrtDeviceCopy"/> the session captures CUDA graphs. Without them, a
    /// NeuralCodecs export runs the talker without CUDA graphs, while a mixed-precision
    /// onnx-community folder returns null so the caller uses <c>talker_cache</c>.
    /// </remarks>
    public static StaticTalker? TryOpen(
        Qwen3ExportManifest manifest, OnnxRuntimeOptions runtimeOptions, int hiddenSize, int vocabulary)
    {
        if (!manifest.Has(SubModel) || manifest.StaticTalkerPositions <= 0)
            return null;

        var fallback = manifest.IsNative ? "runs without CUDA graphs" : "is skipped for talker_cache";
        if (runtimeOptions.Device?.Type == DeviceType.CUDA && OrtDeviceCopy.IsAvailable)
        {
            var graphOptions = runtimeOptions with
            {
                ProviderOptions = new Dictionary<string, string>(runtimeOptions.ProviderOptions ?? new Dictionary<string, string>())
                {
                    ["enable_cuda_graph"] = "1"
                }
            };
            OrtSession? session = null;
            try
            {
                session = manifest.Open(SubModel, graphOptions);
                if (OnnxSessionFactory.RunsOnCuda(session.Session))
                    return new StaticTalker(session, useCudaGraph: true, hiddenSize, vocabulary, manifest.StaticTalkerPositions);
                Trace.TraceWarning($"The Qwen3 static talker did not start on CUDA, so it {fallback}.");
            }
            catch (OnnxRuntimeException ex)
            {
                Trace.TraceWarning($"The Qwen3 static talker cannot use CUDA graphs, so it {fallback}: {ex.Message}");
            }
            session?.Dispose();
        }

        if (!manifest.IsNative)
            return null;

        var plain = manifest.Open(SubModel, runtimeOptions);
        return new StaticTalker(plain, useCudaGraph: false, hiddenSize, vocabulary, manifest.StaticTalkerPositions);
    }

    /// <summary>
    /// Makes room for <paramref name="positions"/> cache positions. Growing reallocates the KV
    /// buffers, and with CUDA graphs moves decode steps to a new graph.
    /// </summary>
    /// <exception cref="NotSupportedException">The rotary tables of the export are shorter.</exception>
    public void Reserve(int positions)
    {
        if (positions > _maxCapacity)
        {
            throw new NotSupportedException(
                $"The prompt and frame limit need {positions} positions, but this talker supports {_maxCapacity}.");
        }
        if (_cache.Length > 0 && _cache[0].GetTensorTypeAndShape().Shape[2] >= positions)
            return;

        var capacity = Math.Min(_maxCapacity, (positions + CapacityStep - 1) / CapacityStep * CapacityStep);
        ReleaseCache();
        _cache = new OrtValue[_pastNames.Length];
        var allocator = _deviceAllocator ?? OrtAllocator.DefaultInstance;
        for (var i = 0; i < _cache.Length; i++)
            _cache[i] = OrtValue.CreateAllocatedTensorValue(allocator, _kvType, [1, _kvHeads, capacity, _headDim]);
        _capacityHost = OrtTensor.AllocInt([]);
        _capacityHost.GetTensorMutableDataAsSpan<int>()[0] = capacity;

        _stepBinding = _session.CreateIoBinding();
        BindCache(_stepBinding);
        if (UsesCudaGraph)
        {
            _graphId++;
            _graphOptions = new RunOptions();
            _graphOptions.AddRunConfigEntry("gpu_graph_id", _graphId.ToString(CultureInfo.InvariantCulture));
            _stepBinding.BindInput(EmbedsInput, _stepEmbeds!);
            _stepBinding.BindInput(LengthInput, _stepLength!);
            _stepBinding.BindOutput(LogitsOutput, _stepLogits!);
            _stepBinding.BindOutput(HiddenOutput, _stepHidden!);
        }
        else
        {
            _stepBinding.BindInput(LengthInput, _stepLengthHost);
            _stepBinding.BindOutput(LogitsOutput, _logitsHost);
            _stepBinding.BindOutput(HiddenOutput, _hiddenHost);
        }
    }

    /// <summary>
    /// Runs the prompt [1, length, H] and writes the logits and hidden state of its last position.
    /// <see cref="Reserve"/> must have made room for the prompt.
    /// </summary>
    public void Prefill(OrtValue inputsEmbeds, int length, Span<float> logits, Span<float> hidden)
    {
        using var lengthHost = OrtTensor.AllocInt([1]);
        lengthHost.GetTensorMutableDataAsSpan<int>()[0] = length - 1;
        using var cpuMemory = new OrtMemoryInfo("Cpu", OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);
        using var binding = _session.CreateIoBinding();
        binding.BindInput(EmbedsInput, inputsEmbeds);
        binding.BindInput(LengthInput, lengthHost);
        binding.BindOutputToDevice(LogitsOutput, cpuMemory);
        binding.BindOutputToDevice(HiddenOutput, cpuMemory);
        BindCache(binding);
        binding.SynchronizeBoundInputs();
        using var outputs = _session.RunWithBoundResults(_plainOptions, binding);
        binding.SynchronizeBoundOutputs();
        outputs[0].GetTensorDataAsSpan<float>().Slice((length - 1) * _vocabulary, _vocabulary).CopyTo(logits);
        outputs[1].GetTensorDataAsSpan<float>().Slice((length - 1) * _hiddenSize, _hiddenSize).CopyTo(hidden);
    }

    /// <summary>
    /// Runs one decode step with the embedding [1,1,H], in host or GPU memory, as position
    /// <paramref name="position"/>, and writes its logits and hidden state.
    /// </summary>
    public void Step(OrtValue embedding, int position, Span<float> logits, Span<float> hidden)
    {
        _stepLengthHost.GetTensorMutableDataAsSpan<int>()[0] = position;
        if (UsesCudaGraph)
        {
            // One copy call needs all sources in one memory location, and the embedding may be on the GPU.
            OrtDeviceCopy.Copy([embedding], [_stepEmbeds!]);
            OrtDeviceCopy.Copy([_stepLengthHost], [_stepLength!]);
            _session.RunWithBinding(_graphOptions!, _stepBinding!);
            OrtDeviceCopy.Copy([_stepLogits!, _stepHidden!], [_logitsHost, _hiddenHost]);
        }
        else
        {
            _stepBinding!.BindInput(EmbedsInput, embedding);
            _stepBinding.SynchronizeBoundInputs();
            _session.RunWithBinding(_plainOptions, _stepBinding);
            _stepBinding.SynchronizeBoundOutputs();
        }
        _logitsHost.GetTensorDataAsSpan<float>().CopyTo(logits);
        _hiddenHost.GetTensorDataAsSpan<float>().CopyTo(hidden);
    }

    private void BindCache(OrtIoBinding binding)
    {
        binding.BindInput(CapacityInput, _capacityHost!);
        for (var i = 0; i < _pastNames.Length; i++)
        {
            binding.BindInput(_pastNames[i], _cache[i]);
            binding.BindOutput(_pastNames[i].Replace("past_key_values.", "present.", StringComparison.Ordinal), _cache[i]);
        }
    }

    private void ReleaseCache()
    {
        _stepBinding?.Dispose();
        _graphOptions?.Dispose();
        foreach (var value in _cache)
            value.Dispose();
        _capacityHost?.Dispose();
        _cache = [];
        _stepBinding = null;
        _graphOptions = null;
    }

    public void Dispose()
    {
        ReleaseCache();
        foreach (var value in new[] { _stepEmbeds, _stepLength, _stepLengthHost, _stepLogits, _stepHidden, _logitsHost, _hiddenHost })
            value?.Dispose();
        _deviceAllocator?.Dispose();
        _deviceMemory?.Dispose();
        _plainOptions.Dispose();
        _session?.Dispose();
    }
}
