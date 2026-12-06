using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;
using System.Globalization;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs the Qwen3 talker graph, <c>talker.onnx</c>, with a fixed-capacity KV cache for one or more
/// sequences. Static refers to that cache, which is allocated once and written in place.
/// </summary>
/// <remarks>
/// Each layer's key and value buffer [rows, KV, capacity, D] is bound as both past input and
/// present output, and the GroupQueryAttention operator writes each new position in place.
/// Positions are cache indices. <see cref="Prefill"/> runs one row's prompt through tensors over
/// that row, so rows can have prompts of different lengths. <see cref="Step"/> runs the first n
/// rows together, each at its own position.
/// <para>
/// On CUDA with <see cref="OrtDeviceCopy"/>, decode steps read and write fixed GPU buffers and
/// replay a captured CUDA graph, one per batch size. The buffers only grow, so the graphs stay
/// valid until a request needs more rows or positions than any before. Otherwise, on CPU or when
/// CUDA graphs are unavailable, every call runs normally with the cache in the session's memory.
/// </para>
/// </remarks>
internal sealed class Qwen3StaticTalker : IDisposable
{
    private const string EmbedsInput = "inputs_embeds";
    private const string LengthInput = "seqlens_k";
    private const string CapacityInput = "total_sequence_length";
    private const string LogitsOutput = "logits";
    private const string HiddenOutput = "hidden_states";
    private const string PastPrefix = "past_key_values.";
    private const int CapacityStep = 1024;

    private readonly OrtSession _session;
    private readonly OrtMemoryInfo? _deviceMemory;
    private readonly OrtAllocator? _deviceAllocator;
    private readonly RunOptions _plainOptions = new();
    private readonly string[] _pastNames;
    private readonly string[] _presentNames;
    private readonly TensorElementType _kvType;
    private readonly int _kvHeads;
    private readonly int _headDim;
    private readonly int _hiddenSize;
    private readonly int _vocabulary;
    private readonly int _maxCapacity;

    // Sized by Reserve. With CUDA graphs, host values are staged through OrtDeviceCopy into fixed
    // device buffers. Without, the host buffers are bound directly.
    private RowBuffer[] _cache = [];
    private RowBuffer? _lengthsHost, _logitsHost, _hiddenHost;
    private RowBuffer? _embedsDevice, _lengthsDevice, _logitsDevice, _hiddenDevice;
    private OrtValue? _lengthsHostAll, _logitsHostAll, _hiddenHostAll;
    private OrtValue? _capacityHost;
    private int _rows;
    private int _capacity;
    private readonly Dictionary<int, StepBinding> _steps = [];
    private int _graphId;

    private Qwen3StaticTalker(OrtSession session, bool useCudaGraph, int hiddenSize, int vocabulary, int maxCapacity, int maxBatch)
    {
        _session = session;
        UsesCudaGraph = useCudaGraph;
        RunsOnCuda = OnnxSessionFactory.RunsOnCuda(session.Session);
        _hiddenSize = hiddenSize;
        _vocabulary = vocabulary;
        _maxCapacity = maxCapacity;
        _pastNames = [.. session.InputNames.Where(n => n.StartsWith(PastPrefix, StringComparison.Ordinal))];
        _presentNames = [.. _pastNames.Select(n => "present." + n[PastPrefix.Length..])];
        var past = session.InputMetadata[_pastNames[0]];
        _kvType = past.ElementDataType;
        _kvHeads = past.Dimensions[1];
        _headDim = past.Dimensions[3];
        // Format version 1 graphs have a fixed batch of 1.
        MaxBatch = session.InputMetadata[EmbedsInput].Dimensions[0] < 0 ? maxBatch : 1;
        if (useCudaGraph)
            _plainOptions.AddRunConfigEntry("gpu_graph_id", "-1");

        try
        {
            if (RunsOnCuda)
            {
                _deviceMemory = OnnxSessionFactory.CreateDeviceMemoryInfo(session.Session);
                _deviceAllocator = new OrtAllocator(session.Session, _deviceMemory);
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

    /// <summary>Gets the largest number of rows the graph accepts.</summary>
    public int MaxBatch { get; }

    /// <summary>Gets the most cache positions one row can use, from the graph's rotary tables.</summary>
    public int MaxPositions => _maxCapacity;

    /// <summary>
    /// Returns how many rows of <paramref name="positions"/> positions fit in the KV buffers, at
    /// most <see cref="MaxBatch"/>. Each layer's buffer is one allocation of at most
    /// <see cref="RowBuffer.MaxBytes"/>, which limits fp32 caches with many rows and positions.
    /// </summary>
    public int RowsThatFit(int positions) =>
        (int)Math.Min(MaxBatch, RowBuffer.MaxBytes / CacheRowBytes(RoundCapacity(positions)));

    private long CacheRowBytes(int capacity) => RowBuffer.RowBytes(_kvType, _kvHeads, capacity, _headDim);

    /// <summary>Rounds a number of positions up to the capacity step, at most the graph's limit.</summary>
    private int RoundCapacity(int positions) =>
        Math.Min(_maxCapacity, (positions + CapacityStep - 1) / CapacityStep * CapacityStep);

    /// <summary>
    /// Gets the positions of the rows for the next <see cref="Step"/>, one per row. A position is
    /// the cache index the step writes, which is the row's length before the step.
    /// </summary>
    public Span<int> Positions => _lengthsHostAll!.GetTensorMutableDataAsSpan<int>();

    /// <summary>Gets the logits [V] of a row from the last <see cref="Prefill"/> or <see cref="Step"/>.</summary>
    public ReadOnlySpan<float> Logits(int row) => _logitsHostAll!.GetTensorDataAsSpan<float>().Slice(row * _vocabulary, _vocabulary);

    /// <summary>Gets the hidden state [H] of a row from the last <see cref="Prefill"/> or <see cref="Step"/>.</summary>
    public ReadOnlySpan<float> Hidden(int row) => _hiddenHostAll!.GetTensorDataAsSpan<float>().Slice(row * _hiddenSize, _hiddenSize);

    /// <summary>
    /// Opens the talker graph.
    /// </summary>
    /// <remarks>
    /// On CUDA with <see cref="OrtDeviceCopy"/> the session captures CUDA graphs. If that session
    /// cannot be created on CUDA, the talker runs without CUDA graphs.
    /// </remarks>
    /// <param name="path">The talker graph file.</param>
    /// <param name="runtimeOptions">Resolved runtime options.</param>
    /// <param name="hiddenSize">Hidden size of the talker.</param>
    /// <param name="vocabulary">Codec vocabulary size of the talker's logits.</param>
    /// <param name="maxPositions">Largest KV capacity the graph's rotary tables cover.</param>
    /// <param name="maxBatch">Largest batch of graphs with a batch dimension.</param>
    public static Qwen3StaticTalker Open(
        string path, OnnxRuntimeOptions runtimeOptions, int hiddenSize, int vocabulary, int maxPositions, int maxBatch)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxPositions);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxBatch);

        if (runtimeOptions.Device?.Type == DeviceType.CUDA && OnnxSessionFactory.IsCudaAvailable && OrtDeviceCopy.IsAvailable)
        {
            OrtSession? session = null;
            try
            {
                session = new OrtSession(path, WithCudaGraph(runtimeOptions));
                if (OnnxSessionFactory.RunsOnCuda(session.Session))
                    return new Qwen3StaticTalker(session, useCudaGraph: true, hiddenSize, vocabulary, maxPositions, maxBatch);
                Trace.TraceWarning("The Qwen3 talker did not start on CUDA, so it runs without CUDA graphs.");
            }
            catch (OnnxRuntimeException ex)
            {
                Trace.TraceWarning($"The Qwen3 talker cannot use CUDA graphs and runs without them: {ex.Message}");
            }
            session?.Dispose();
        }

        var plain = new OrtSession(path, runtimeOptions);
        return new Qwen3StaticTalker(plain, useCudaGraph: false, hiddenSize, vocabulary, maxPositions, maxBatch);
    }

    /// <summary>Returns <paramref name="runtimeOptions"/> with CUDA graph capture enabled.</summary>
    internal static OnnxRuntimeOptions WithCudaGraph(OnnxRuntimeOptions runtimeOptions) => runtimeOptions with
    {
        ProviderOptions = new Dictionary<string, string>(runtimeOptions.ProviderOptions ?? new Dictionary<string, string>())
        {
            ["enable_cuda_graph"] = "1"
        }
    };

    /// <summary>
    /// Makes room for <paramref name="rows"/> rows of <paramref name="positions"/> cache positions.
    /// Growing reallocates the buffers, and with CUDA graphs moves decode steps to new graphs. The
    /// buffers keep the larger of the old and new rows and positions, unless that does not fit.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="rows"/> exceeds <see cref="MaxBatch"/> or <see cref="RowsThatFit"/>.
    /// </exception>
    /// <exception cref="NotSupportedException">The rotary tables of the graph are shorter than <paramref name="positions"/>.</exception>
    public void Reserve(int rows, int positions)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(rows, MaxBatch);
        if (positions > _maxCapacity)
        {
            throw new NotSupportedException(
                $"The prompt and frame limit need {positions} positions, but this talker supports {_maxCapacity}.");
        }
        if (_cache.Length > 0 && rows <= _rows && positions <= _capacity)
            return;

        ArgumentOutOfRangeException.ThrowIfGreaterThan(rows, RowsThatFit(positions));

        var newRows = Math.Max(rows, _rows);
        var capacity = RoundCapacity(Math.Max(positions, _capacity));
        if (newRows * CacheRowBytes(capacity) > RowBuffer.MaxBytes)
        {
            newRows = rows;
            capacity = RoundCapacity(positions);
        }
        ReleaseBuffers();
        try
        {
            var deviceAllocator = _deviceAllocator ?? OrtAllocator.DefaultInstance;
            var host = OrtAllocator.DefaultInstance;
            _cache = new RowBuffer[_pastNames.Length];
            for (var i = 0; i < _cache.Length; i++)
                _cache[i] = new RowBuffer(deviceAllocator, _kvType, newRows, _kvHeads, capacity, _headDim);
            _lengthsHost = new RowBuffer(host, TensorElementType.Int32, newRows);
            _logitsHost = new RowBuffer(host, TensorElementType.Float, newRows, 1, _vocabulary);
            _hiddenHost = new RowBuffer(host, TensorElementType.Float, newRows, 1, _hiddenSize);
            _lengthsHostAll = _lengthsHost.First(newRows);
            _logitsHostAll = _logitsHost.First(newRows);
            _hiddenHostAll = _hiddenHost.First(newRows);
            if (UsesCudaGraph)
            {
                _embedsDevice = new RowBuffer(_deviceAllocator!, TensorElementType.Float, newRows, 1, _hiddenSize);
                _lengthsDevice = new RowBuffer(_deviceAllocator!, TensorElementType.Int32, newRows);
                _logitsDevice = new RowBuffer(_deviceAllocator!, TensorElementType.Float, newRows, 1, _vocabulary);
                _hiddenDevice = new RowBuffer(_deviceAllocator!, TensorElementType.Float, newRows, 1, _hiddenSize);
            }
            _capacityHost = OrtTensor.AllocInt([]);
            _capacityHost.GetTensorMutableDataAsSpan<int>()[0] = capacity;
            _rows = newRows;
            _capacity = capacity;
        }
        catch
        {
            ReleaseBuffers();
            throw;
        }
    }

    /// <summary>
    /// Runs the prompt [1, length, H] of row <paramref name="row"/> from position 0, and keeps the
    /// logits and hidden state of its last position for <see cref="Logits"/> and <see cref="Hidden"/>.
    /// <see cref="Reserve"/> must have made room for the row and the prompt.
    /// </summary>
    public void Prefill(int row, OrtValue inputsEmbeds, int length)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(row, _rows);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(length, _capacity);
        var views = new List<OrtValue>(_cache.Length);
        try
        {
            using var lengthHost = OrtTensor.AllocInt([1]);
            lengthHost.GetTensorMutableDataAsSpan<int>()[0] = length - 1;
            using var cpuMemory = new OrtMemoryInfo("Cpu", OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);
            using var binding = _session.CreateIoBinding();
            binding.BindInput(EmbedsInput, inputsEmbeds);
            binding.BindInput(LengthInput, lengthHost);
            binding.BindInput(CapacityInput, _capacityHost!);
            binding.BindOutputToDevice(LogitsOutput, cpuMemory);
            binding.BindOutputToDevice(HiddenOutput, cpuMemory);
            for (var i = 0; i < _cache.Length; i++)
            {
                var view = _cache[i].Row(row);
                views.Add(view);
                binding.BindInput(_pastNames[i], view);
                binding.BindOutput(_presentNames[i], view);
            }
            binding.SynchronizeBoundInputs();
            using var outputs = _session.RunWithBoundResults(_plainOptions, binding);
            binding.SynchronizeBoundOutputs();
            outputs[0].GetTensorDataAsSpan<float>().Slice((length - 1) * _vocabulary, _vocabulary)
                .CopyTo(_logitsHostAll!.GetTensorMutableDataAsSpan<float>().Slice(row * _vocabulary, _vocabulary));
            outputs[1].GetTensorDataAsSpan<float>().Slice((length - 1) * _hiddenSize, _hiddenSize)
                .CopyTo(_hiddenHostAll!.GetTensorMutableDataAsSpan<float>().Slice(row * _hiddenSize, _hiddenSize));
        }
        finally
        {
            foreach (var view in views)
                view.Dispose();
        }
    }

    /// <summary>
    /// Runs one decode step for the first <paramref name="rows"/> rows, with the embeddings
    /// [rows, 1, H] in host or GPU memory, at the positions in <see cref="Positions"/>. Afterwards
    /// <see cref="Logits"/> and <see cref="Hidden"/> return each row's output.
    /// </summary>
    /// <param name="rows">Rows to run.</param>
    /// <param name="embeddings">Input embeddings [rows, 1, H].</param>
    /// <param name="gate">Held exclusively while the step's graph may be captured.</param>
    public void Step(int rows, OrtValue embeddings, CudaGraphCaptureGate gate)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(rows, _rows);
        var step = GetStep(rows);
        if (UsesCudaGraph)
        {
            // One copy call needs all sources in one memory location, and the embeddings may be on the GPU.
            OrtDeviceCopy.Copy([embeddings], [step.DeviceEmbeds!]);
            OrtDeviceCopy.Copy([step.HostLengths], [step.DeviceLengths!]);
            using (step.Runs++ < CudaGraphCaptureGate.CaptureRuns ? gate.EnterCapture() : default)
                _session.RunWithBinding(step.Options, step.Binding);
            OrtDeviceCopy.Copy([step.DeviceLogits!, step.DeviceHidden!], [step.HostLogits, step.HostHidden]);
        }
        else
        {
            step.Binding.BindInput(EmbedsInput, embeddings);
            step.Binding.SynchronizeBoundInputs();
            _session.RunWithBinding(step.Options, step.Binding);
            step.Binding.SynchronizeBoundOutputs();
        }
    }

    /// <summary>Returns the binding for steps of <paramref name="rows"/> rows, creating it on first use.</summary>
    private StepBinding GetStep(int rows)
    {
        if (_steps.TryGetValue(rows, out var existing))
            return existing;

        var step = new StepBinding(_session.CreateIoBinding());
        try
        {
            var binding = step.Binding;
            binding.BindInput(CapacityInput, _capacityHost!);
            for (var i = 0; i < _cache.Length; i++)
            {
                var view = step.Own(_cache[i].First(rows));
                binding.BindInput(_pastNames[i], view);
                binding.BindOutput(_presentNames[i], view);
            }
            step.HostLengths = step.Own(_lengthsHost!.First(rows));
            step.HostLogits = step.Own(_logitsHost!.First(rows));
            step.HostHidden = step.Own(_hiddenHost!.First(rows));
            if (UsesCudaGraph)
            {
                // A captured graph keeps the addresses it was captured with, so every set of
                // buffers needs its own graph ID.
                step.Options = new RunOptions();
                step.Options.AddRunConfigEntry("gpu_graph_id", (++_graphId).ToString(CultureInfo.InvariantCulture));
                step.DeviceEmbeds = step.Own(_embedsDevice!.First(rows));
                step.DeviceLengths = step.Own(_lengthsDevice!.First(rows));
                step.DeviceLogits = step.Own(_logitsDevice!.First(rows));
                step.DeviceHidden = step.Own(_hiddenDevice!.First(rows));
                binding.BindInput(EmbedsInput, step.DeviceEmbeds);
                binding.BindInput(LengthInput, step.DeviceLengths);
                binding.BindOutput(LogitsOutput, step.DeviceLogits);
                binding.BindOutput(HiddenOutput, step.DeviceHidden);
            }
            else
            {
                step.Options = _plainOptions;
                binding.BindInput(LengthInput, step.HostLengths);
                binding.BindOutput(LogitsOutput, step.HostLogits);
                binding.BindOutput(HiddenOutput, step.HostHidden);
            }
        }
        catch
        {
            step.Release(_plainOptions);
            throw;
        }
        _steps[rows] = step;
        return step;
    }

    private void ReleaseBuffers()
    {
        foreach (var step in _steps.Values)
            step.Release(_plainOptions);
        _steps.Clear();
        foreach (var value in new[] { _lengthsHostAll, _logitsHostAll, _hiddenHostAll, _capacityHost })
            value?.Dispose();
        foreach (var buffer in _cache.Concat([_lengthsHost, _logitsHost, _hiddenHost, _embedsDevice, _lengthsDevice, _logitsDevice, _hiddenDevice]))
            buffer?.Dispose();
        _cache = [];
        _lengthsHostAll = _logitsHostAll = _hiddenHostAll = _capacityHost = null;
        _lengthsHost = _logitsHost = _hiddenHost = _embedsDevice = _lengthsDevice = _logitsDevice = _hiddenDevice = null;
        _rows = _capacity = 0;
    }

    public void Dispose()
    {
        ReleaseBuffers();
        _deviceAllocator?.Dispose();
        _deviceMemory?.Dispose();
        _plainOptions.Dispose();
        _session?.Dispose();
    }

    /// <summary>The binding and tensors of decode steps for one batch size.</summary>
    private sealed class StepBinding(OrtIoBinding binding)
    {
        private readonly List<OrtValue> _owned = [];

        public OrtIoBinding Binding { get; } = binding;
        public RunOptions Options { get; set; } = null!;
        public OrtValue HostLengths { get; set; } = null!;
        public OrtValue HostLogits { get; set; } = null!;
        public OrtValue HostHidden { get; set; } = null!;
        public OrtValue? DeviceEmbeds { get; set; }
        public OrtValue? DeviceLengths { get; set; }
        public OrtValue? DeviceLogits { get; set; }
        public OrtValue? DeviceHidden { get; set; }

        /// <summary>Runs of this binding so far, to tell when its graph may be captured.</summary>
        public int Runs { get; set; }

        public OrtValue Own(OrtValue value)
        {
            _owned.Add(value);
            return value;
        }

        /// <summary>Releases the binding, the tensors and the run options unless they are <paramref name="shared"/>.</summary>
        public void Release(RunOptions shared)
        {
            Binding.Dispose();
            foreach (var value in _owned)
                value.Dispose();
            if (Options is not null && !ReferenceEquals(Options, shared))
                Options.Dispose();
        }
    }
}
