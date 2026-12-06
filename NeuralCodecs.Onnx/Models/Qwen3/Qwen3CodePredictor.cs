using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;
using System.Globalization;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs the Qwen3 code predictor graph, <c>code_predictor.onnx</c>, which predicts and samples the
/// residual codes of one frame per row in a single call and returns the next talker input
/// embedding of each row.
/// </summary>
/// <remarks>
/// The graph samples the same way as <see cref="Sampling.SamplingUtils.SampleNextToken"/> without
/// penalties, using uniforms drawn here from each row's <see cref="Random"/>. Uniforms are drawn
/// only when the row samples, like the host sampler. Each row has its own sampling settings.
/// On CUDA the session replays a captured CUDA graph per batch size, which needs every input and
/// output in fixed GPU buffers. Inputs are copied into them with <see cref="OrtDeviceCopy"/>.
/// Without it, or on CPU, the graph runs with host tensors. Buffers only grow, like those of
/// <see cref="Qwen3StaticTalker"/>.
/// </remarks>
internal sealed class Qwen3CodePredictor : IDisposable
{
    private const int Hidden = 0, FirstCode = 1, Text = 2, DoSample = 3, Temperature = 4, TopK = 5, TopP = 6, Uniforms = 7;
    private static readonly string[] InputNames =
        ["talker_hidden", "first_code", "text_embed", "do_sample", "temperature", "top_k", "top_p", "uniforms"];
    private static readonly string[] OutputNames = ["codes", "next_embeds"];

    private readonly OrtSession _session;
    private readonly RunOptions _plainOptions = new();
    private readonly OrtAllocator? _deviceAllocator;
    private readonly OrtMemoryInfo? _deviceMemory;
    private readonly int _hiddenSize;
    private readonly int _groups;
    // Input shapes with -1 for the batch dimension. Format version 1 graphs have none.
    private readonly long[][] _inputShapes;

    private RowBuffer[] _hostInputs = [];
    private RowBuffer[] _deviceInputs = [];
    private OrtValue[] _hostInputsAll = [];
    private RowBuffer? _hostCodes, _deviceCodes, _nextEmbeds;
    private OrtValue? _hostCodesAll;
    private int _rows;
    private readonly Dictionary<int, FrameBinding> _frames = [];
    private int _graphId;

    private Qwen3CodePredictor(OrtSession session, bool useCudaGraph, int hiddenSize, int groups)
    {
        _session = session;
        _hiddenSize = hiddenSize;
        _groups = groups;
        UsesCudaGraph = useCudaGraph;
        _inputShapes = [.. InputNames.Select(name => session.InputMetadata[name].Dimensions.Select(d => (long)d).ToArray())];
        MaxBatch = _inputShapes[Hidden][0] < 0 ? int.MaxValue : 1;
        if (useCudaGraph)
        {
            _plainOptions.AddRunConfigEntry("gpu_graph_id", "-1");
            try
            {
                _deviceMemory = OnnxSessionFactory.CreateDeviceMemoryInfo(session.Session);
                _deviceAllocator = new OrtAllocator(session.Session, _deviceMemory);
            }
            catch
            {
                Dispose();
                throw;
            }
        }
    }

    /// <summary>Gets whether runs replay a captured CUDA graph.</summary>
    public bool UsesCudaGraph { get; }

    /// <summary>Gets the largest number of rows the graph accepts, or <see cref="int.MaxValue"/> when the batch is dynamic.</summary>
    public int MaxBatch { get; }

    /// <summary>
    /// Opens the code predictor graph. On CUDA with <see cref="OrtDeviceCopy"/> it captures CUDA
    /// graphs when <paramref name="talkerOnGpu"/> is true.
    /// </summary>
    /// <param name="path">The code predictor graph file.</param>
    /// <param name="runtimeOptions">Resolved runtime options.</param>
    /// <param name="talkerOnGpu">Whether the talker session runs on CUDA.</param>
    /// <param name="hiddenSize">Hidden size of the talker.</param>
    /// <param name="groups">Codes per frame.</param>
    public static Qwen3CodePredictor Open(
        string path, OnnxRuntimeOptions runtimeOptions, bool talkerOnGpu, int hiddenSize, int groups)
    {
        if (talkerOnGpu && OrtDeviceCopy.IsAvailable)
        {
            OrtSession? session = null;
            try
            {
                session = new OrtSession(path, Qwen3StaticTalker.WithCudaGraph(runtimeOptions));
                if (OnnxSessionFactory.RunsOnCuda(session.Session))
                    return new Qwen3CodePredictor(session, useCudaGraph: true, hiddenSize, groups);
            }
            catch (OnnxRuntimeException ex)
            {
                Trace.TraceWarning($"The Qwen3 code predictor cannot use CUDA graphs and runs without them: {ex.Message}");
            }
            session?.Dispose();
        }

        var plain = new OrtSession(path, runtimeOptions);
        try
        {
            return new Qwen3CodePredictor(plain, useCudaGraph: false, hiddenSize, groups);
        }
        catch
        {
            plain.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Makes room for <paramref name="rows"/> rows. Growing reallocates the buffers, and with CUDA
    /// graphs moves runs to new graphs.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="rows"/> exceeds <see cref="MaxBatch"/>.</exception>
    public void Reserve(int rows)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(rows, MaxBatch);
        if (rows <= _rows)
            return;

        ReleaseBuffers();
        try
        {
            var host = OrtAllocator.DefaultInstance;
            var types = InputNames.Select(name => _session.InputMetadata[name].ElementDataType).ToArray();
            _hostInputs = [.. InputNames.Select((_, i) => new RowBuffer(host, types[i], rows, RowShape(i)))];
            _hostInputsAll = [.. _hostInputs.Select((buffer, i) => buffer.First(rows, ShapeFor(i, rows)))];
            _hostCodes = new RowBuffer(host, TensorElementType.Int64, rows, _groups);
            _hostCodesAll = _hostCodes.First(rows);
            var embedsAllocator = UsesCudaGraph ? _deviceAllocator! : host;
            _nextEmbeds = new RowBuffer(embedsAllocator, TensorElementType.Float, rows, 1, _hiddenSize);
            if (UsesCudaGraph)
            {
                _deviceInputs = [.. InputNames.Select((_, i) => new RowBuffer(_deviceAllocator!, types[i], rows, RowShape(i)))];
                _deviceCodes = new RowBuffer(_deviceAllocator!, TensorElementType.Int64, rows, _groups);
            }
            _rows = rows;
        }
        catch
        {
            ReleaseBuffers();
            throw;
        }
    }

    /// <summary>
    /// Writes the residual code sampling settings of a row. They apply to every later <see cref="Run"/>.
    /// </summary>
    public void Configure(int row, bool doSample, int topK, float topP, float temperature)
    {
        _hostInputsAll[DoSample].GetTensorMutableDataAsSpan<bool>()[row] = doSample;
        _hostInputsAll[Temperature].GetTensorMutableDataAsSpan<float>()[row] = temperature;
        _hostInputsAll[TopK].GetTensorMutableDataAsSpan<long>()[row] = topK;
        _hostInputsAll[TopP].GetTensorMutableDataAsSpan<float>()[row] = topP;
    }

    /// <summary>
    /// Sets the inputs of a row for the next <see cref="Run"/>: the talker hidden state and first
    /// code of the frame, and the text embedding added to the next talker input. A null
    /// <paramref name="random"/> leaves the row's uniforms at 0, for a row whose output is not used.
    /// </summary>
    public void SetRow(int row, ReadOnlySpan<float> hidden, long firstCode, ReadOnlySpan<float> text, Random? random)
    {
        hidden.CopyTo(_hostInputsAll[Hidden].GetTensorMutableDataAsSpan<float>().Slice(row * _hiddenSize, _hiddenSize));
        _hostInputsAll[FirstCode].GetTensorMutableDataAsSpan<long>()[row] = firstCode;
        text.CopyTo(_hostInputsAll[Text].GetTensorMutableDataAsSpan<float>().Slice(row * _hiddenSize, _hiddenSize));
        var uniforms = _hostInputsAll[Uniforms].GetTensorMutableDataAsSpan<float>().Slice(row * (_groups - 1), _groups - 1);
        if (random is not null && _hostInputsAll[DoSample].GetTensorDataAsSpan<bool>()[row])
        {
            for (var i = 0; i < uniforms.Length; i++)
                uniforms[i] = (float)random.NextDouble();
        }
        else
        {
            uniforms.Clear();
        }
    }

    /// <summary>
    /// Predicts the codes of the first <paramref name="rows"/> rows from the inputs set with
    /// <see cref="SetRow"/>. Returns the next talker input embeddings [rows, 1, H], in GPU memory
    /// when <see cref="UsesCudaGraph"/> is true and in host memory otherwise. They stay valid until
    /// the next call. <see cref="Codes"/> then returns each row's codes.
    /// </summary>
    /// <param name="rows">Rows to run.</param>
    /// <param name="gate">Held exclusively while the run's graph may be captured.</param>
    public OrtValue Run(int rows, CudaGraphCaptureGate gate)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThan(rows, _rows);
        var frame = GetFrame(rows);
        if (UsesCudaGraph)
            OrtDeviceCopy.Copy(frame.HostInputs, frame.DeviceInputs!);
        frame.Binding.SynchronizeBoundInputs();
        using (UsesCudaGraph && frame.Runs++ < CudaGraphCaptureGate.CaptureRuns ? gate.EnterCapture() : default)
            _session.RunWithBinding(frame.Options, frame.Binding);
        frame.Binding.SynchronizeBoundOutputs();
        if (UsesCudaGraph)
            OrtDeviceCopy.Copy([frame.DeviceCodes!], [frame.HostCodes]);
        return frame.NextEmbeds;
    }

    /// <summary>Gets the codes [G] of a row from the last <see cref="Run"/>, starting with its first code.</summary>
    public ReadOnlySpan<long> Codes(int row) => _hostCodesAll!.GetTensorDataAsSpan<long>().Slice(row * _groups, _groups);

    private FrameBinding GetFrame(int rows)
    {
        if (_frames.TryGetValue(rows, out var existing))
            return existing;

        var frame = new FrameBinding(_session.CreateIoBinding());
        try
        {
            frame.HostInputs = [.. _hostInputs.Select((buffer, i) => frame.Own(buffer.First(rows, ShapeFor(i, rows))))];
            frame.HostCodes = frame.Own(_hostCodes!.First(rows));
            frame.NextEmbeds = frame.Own(_nextEmbeds!.First(rows));
            OrtValue[] bound;
            if (UsesCudaGraph)
            {
                frame.DeviceInputs = [.. _deviceInputs.Select((buffer, i) => frame.Own(buffer.First(rows, ShapeFor(i, rows))))];
                frame.DeviceCodes = frame.Own(_deviceCodes!.First(rows));
                frame.Options = new RunOptions();
                frame.Options.AddRunConfigEntry("gpu_graph_id", (++_graphId).ToString(CultureInfo.InvariantCulture));
                bound = frame.DeviceInputs;
                frame.Binding.BindOutput(OutputNames[0], frame.DeviceCodes);
            }
            else
            {
                frame.Options = _plainOptions;
                bound = frame.HostInputs;
                frame.Binding.BindOutput(OutputNames[0], frame.HostCodes);
            }
            for (var i = 0; i < InputNames.Length; i++)
                frame.Binding.BindInput(InputNames[i], bound[i]);
            frame.Binding.BindOutput(OutputNames[1], frame.NextEmbeds);
        }
        catch
        {
            frame.Release(_plainOptions);
            throw;
        }
        _frames[rows] = frame;
        return frame;
    }

    /// <summary>Shape of input <paramref name="input"/> for <paramref name="rows"/> rows.</summary>
    private long[] ShapeFor(int input, int rows) => [.. _inputShapes[input].Select(d => d < 0 ? rows : d)];

    /// <summary>Shape of one row of input <paramref name="input"/>, which is the whole input of a batch-1 graph.</summary>
    private long[] RowShape(int input) =>
        _inputShapes[input][0] < 0 ? _inputShapes[input][1..] : _inputShapes[input];

    private void ReleaseBuffers()
    {
        foreach (var frame in _frames.Values)
            frame.Release(_plainOptions);
        _frames.Clear();
        foreach (var value in _hostInputsAll)
            value.Dispose();
        _hostCodesAll?.Dispose();
        foreach (var buffer in _hostInputs.Concat(_deviceInputs).Concat([_hostCodes, _deviceCodes, _nextEmbeds]))
            buffer?.Dispose();
        _hostInputs = _deviceInputs = [];
        _hostInputsAll = [];
        _hostCodesAll = null;
        _hostCodes = _deviceCodes = _nextEmbeds = null;
        _rows = 0;
    }

    public void Dispose()
    {
        ReleaseBuffers();
        _deviceAllocator?.Dispose();
        _deviceMemory?.Dispose();
        _session?.Dispose();
        _plainOptions.Dispose();
    }

    /// <summary>The binding and tensors of runs for one batch size.</summary>
    private sealed class FrameBinding(OrtIoBinding binding)
    {
        private readonly List<OrtValue> _owned = [];

        public OrtIoBinding Binding { get; } = binding;
        public RunOptions Options { get; set; } = null!;
        public OrtValue[] HostInputs { get; set; } = [];
        public OrtValue[]? DeviceInputs { get; set; }
        public OrtValue HostCodes { get; set; } = null!;
        public OrtValue? DeviceCodes { get; set; }
        public OrtValue NextEmbeds { get; set; } = null!;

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
