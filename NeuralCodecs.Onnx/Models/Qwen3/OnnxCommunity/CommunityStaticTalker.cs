using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;
using System.Globalization;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs <c>talker_static.onnx</c>, a talker with a fixed-capacity KV cache that replays a
/// captured CUDA graph for each decode step.
/// </summary>
/// <remarks>
/// Each layer's key and value buffer [1, KV, capacity, D] is bound as both past input and present
/// output, and the GroupQueryAttention operator writes each new position in place. The prefill
/// runs without a CUDA graph. Decode steps read and write fixed GPU buffers, so a captured graph
/// stays valid until the buffers are reallocated for a larger capacity, which starts a new graph.
/// Positions are cache indices, as in <see cref="CommunityTalker"/>.
/// </remarks>
internal sealed class CommunityStaticTalker : IDisposable
{
    public const string SubModel = "talker_static";
    private const string EmbedsInput = "inputs_embeds";
    private const string LengthInput = "seqlens_k";
    private const string CapacityInput = "total_sequence_length";
    private const int CapacityStep = 1024;

    private readonly OrtSession _session;
    private readonly OrtMemoryInfo _deviceMemory;
    private readonly OrtAllocator _deviceAllocator;
    private readonly RunOptions _prefillOptions = new();
    private readonly string[] _pastNames;
    private readonly int _kvHeads;
    private readonly int _headDim;
    private readonly int _hiddenSize;
    private readonly int _vocabulary;
    private readonly int _maxCapacity;

    // Fixed step buffers. Host copies are staged through OrtDeviceCopy.
    private readonly OrtValue _stepEmbeds;
    private readonly OrtValue _stepLength;
    private readonly OrtValue _stepLengthHost = OrtTensor.AllocInt([1]);
    private readonly OrtValue _stepLogits;
    private readonly OrtValue _stepHidden;
    private readonly OrtValue _logitsHost;
    private readonly OrtValue _hiddenHost;

    private OrtValue[] _cache = [];
    private OrtValue? _capacityHost;
    private OrtIoBinding? _stepBinding;
    private RunOptions? _stepOptions;
    private int _graphId;

    private CommunityStaticTalker(OrtSession session, int hiddenSize, int vocabulary, int maxCapacity)
    {
        _session = session;
        _hiddenSize = hiddenSize;
        _vocabulary = vocabulary;
        _maxCapacity = maxCapacity;
        _pastNames = [.. session.InputNames.Where(n => n.StartsWith("past_key_values.", StringComparison.Ordinal))];
        var pastShape = session.InputMetadata[_pastNames[0]].Dimensions;
        _kvHeads = pastShape[1];
        _headDim = pastShape[3];
        _prefillOptions.AddRunConfigEntry("gpu_graph_id", "-1");

        try
        {
            _deviceMemory = OnnxSessionFactory.CreateDeviceMemoryInfo(session.Session);
            _deviceAllocator = new OrtAllocator(session.Session, _deviceMemory);
            _stepEmbeds = OrtValue.CreateAllocatedTensorValue(_deviceAllocator, TensorElementType.Float, [1, 1, hiddenSize]);
            _stepLength = OrtValue.CreateAllocatedTensorValue(_deviceAllocator, TensorElementType.Int32, [1]);
            _stepLogits = OrtValue.CreateAllocatedTensorValue(_deviceAllocator, TensorElementType.Float, [1, 1, vocabulary]);
            _stepHidden = OrtValue.CreateAllocatedTensorValue(_deviceAllocator, TensorElementType.Float, [1, 1, hiddenSize]);
            _logitsHost = OrtTensor.AllocFloat([1, 1, vocabulary]);
            _hiddenHost = OrtTensor.AllocFloat([1, 1, hiddenSize]);
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned, and disposes the session.
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Opens the static talker of a mixed-precision export with CUDA graphs, or returns null when
    /// the export does not list it, the options do not select CUDA, GPU tensor copies are not
    /// available, or the session cannot run on CUDA with CUDA graphs.
    /// </summary>
    public static CommunityStaticTalker? TryOpen(
        CommunityManifest manifest, OnnxRuntimeOptions runtimeOptions, int hiddenSize, int vocabulary)
    {
        if (!manifest.Has(SubModel) || manifest.StaticTalkerPositions <= 0
            || runtimeOptions.Device?.Type != DeviceType.CUDA || !OrtDeviceCopy.IsAvailable)
            return null;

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
                return new CommunityStaticTalker(session, hiddenSize, vocabulary, manifest.StaticTalkerPositions);
            Trace.TraceWarning("The Qwen3 static talker did not start on CUDA, so talker_cache is used.");
        }
        catch (OnnxRuntimeException ex)
        {
            Trace.TraceWarning($"The Qwen3 static talker cannot use CUDA graphs, so talker_cache is used: {ex.Message}");
        }
        session?.Dispose();
        return null;
    }

    /// <summary>
    /// Makes room for <paramref name="positions"/> cache positions. Growing reallocates the KV
    /// buffers and moves decode steps to a new CUDA graph.
    /// </summary>
    /// <exception cref="NotSupportedException">The rotary tables of the export are shorter.</exception>
    public void Reserve(int positions)
    {
        if (positions > _maxCapacity)
        {
            throw new NotSupportedException(
                $"The prompt and frame limit need {positions} positions, but this talker_static export supports {_maxCapacity}.");
        }
        if (_cache.Length > 0 && _cache[0].GetTensorTypeAndShape().Shape[2] >= positions)
            return;

        var capacity = Math.Min(_maxCapacity, (positions + CapacityStep - 1) / CapacityStep * CapacityStep);
        ReleaseCache();
        _cache = new OrtValue[_pastNames.Length];
        for (var i = 0; i < _cache.Length; i++)
            _cache[i] = OrtValue.CreateAllocatedTensorValue(
                _deviceAllocator, TensorElementType.Float16, [1, _kvHeads, capacity, _headDim]);
        _capacityHost = OrtTensor.AllocInt([]);
        _capacityHost.GetTensorMutableDataAsSpan<int>()[0] = capacity;

        _graphId++;
        _stepOptions = new RunOptions();
        _stepOptions.AddRunConfigEntry("gpu_graph_id", _graphId.ToString(CultureInfo.InvariantCulture));
        _stepBinding = _session.CreateIoBinding();
        _stepBinding.BindInput(EmbedsInput, _stepEmbeds);
        _stepBinding.BindInput(LengthInput, _stepLength);
        _stepBinding.BindOutput("logits", _stepLogits);
        _stepBinding.BindOutput("hidden_states", _stepHidden);
        BindCache(_stepBinding);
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
        binding.BindOutputToDevice("logits", cpuMemory);
        binding.BindOutputToDevice("hidden_states", cpuMemory);
        BindCache(binding);
        binding.SynchronizeBoundInputs();
        using var outputs = _session.RunWithBoundResults(_prefillOptions, binding);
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
        // One copy call needs all sources in one memory location, and the embedding may be on the GPU.
        OrtDeviceCopy.Copy([embedding], [_stepEmbeds]);
        OrtDeviceCopy.Copy([_stepLengthHost], [_stepLength]);
        _session.RunWithBinding(_stepOptions!, _stepBinding!);
        OrtDeviceCopy.Copy([_stepLogits, _stepHidden], [_logitsHost, _hiddenHost]);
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
        _stepOptions?.Dispose();
        foreach (var value in _cache)
            value.Dispose();
        _capacityHost?.Dispose();
        _cache = [];
    }

    public void Dispose()
    {
        ReleaseCache();
        foreach (var value in new[] { _stepEmbeds, _stepLength, _stepLengthHost, _stepLogits, _stepHidden, _logitsHost, _hiddenHost })
            value?.Dispose();
        _deviceAllocator?.Dispose();
        _deviceMemory?.Dispose();
        _prefillOptions.Dispose();
        _session?.Dispose();
    }
}
