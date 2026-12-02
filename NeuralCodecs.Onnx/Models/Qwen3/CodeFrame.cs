using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs the frame predictor (<c>code_predictor.onnx</c> of a NeuralCodecs export or
/// <c>code_frame.onnx</c> of a mixed-precision folder), which predicts and samples the residual
/// codes of one frame in a single call and returns the next talker input embedding.
/// </summary>
/// <remarks>
/// The graph samples the same way as <see cref="Sampling.SamplingUtils.SampleNextToken"/> without
/// penalties, using uniforms drawn here from the caller's <see cref="Random"/>. Uniforms are drawn
/// only when sampling, like the host sampler. On CUDA the session replays a captured CUDA graph,
/// which needs every input and output in fixed GPU buffers. Inputs are copied into them with
/// <see cref="OrtDeviceCopy"/>. Without it, or on CPU, the graph runs with host tensors.
/// </remarks>
internal sealed class CodeFrame : IDisposable
{
    public const string SubModel = "code_frame";
    private static readonly string[] InputNames =
        ["talker_hidden", "first_code", "text_embed", "do_sample", "temperature", "top_k", "top_p", "uniforms"];
    private static readonly string[] OutputNames = ["codes", "next_embeds"];

    private readonly OrtSession _session;
    private readonly RunOptions _runOptions = new();
    private readonly List<OrtValue> _owned = [];
    private readonly OrtValue[] _hostInputs;
    private readonly OrtValue[]? _deviceInputs;
    private readonly OrtValue _hostCodes;
    private readonly OrtValue? _deviceCodes;
    private readonly OrtIoBinding _binding;
    private readonly OrtAllocator? _deviceAllocator;
    private readonly OrtMemoryInfo? _deviceMemory;
    private readonly int _groups;

    private CodeFrame(OrtSession session, bool useCudaGraph, int hiddenSize, int groups)
    {
        _session = session;
        _groups = groups;
        UsesCudaGraph = useCudaGraph;
        try
        {
            var shapes = InputShapes(hiddenSize, groups);
            _hostInputs = [.. shapes.Select(s => Own(OrtValue.CreateAllocatedTensorValue(OrtAllocator.DefaultInstance, s.Type, s.Shape)))];
            _hostCodes = Own(OrtTensor.AllocLong([1, groups]));
            var nextHost = Own(OrtTensor.AllocFloat([1, 1, hiddenSize]));
            _binding = session.CreateIoBinding();

            if (useCudaGraph)
            {
                _deviceMemory = OnnxSessionFactory.CreateDeviceMemoryInfo(session.Session);
                _deviceAllocator = new OrtAllocator(session.Session, _deviceMemory);
                _deviceInputs = [.. shapes.Select(s => Own(OrtValue.CreateAllocatedTensorValue(_deviceAllocator, s.Type, s.Shape)))];
                _deviceCodes = Own(OrtValue.CreateAllocatedTensorValue(_deviceAllocator, TensorElementType.Int64, [1, groups]));
                NextEmbeds = Own(OrtValue.CreateAllocatedTensorValue(_deviceAllocator, TensorElementType.Float, [1, 1, hiddenSize]));
                for (var i = 0; i < InputNames.Length; i++)
                    _binding.BindInput(InputNames[i], _deviceInputs[i]);
                _binding.BindOutput(OutputNames[0], _deviceCodes);
            }
            else
            {
                NextEmbeds = nextHost;
                for (var i = 0; i < InputNames.Length; i++)
                    _binding.BindInput(InputNames[i], _hostInputs[i]);
                _binding.BindOutput(OutputNames[0], _hostCodes);
            }
            _binding.BindOutput(OutputNames[1], NextEmbeds);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Gets the next talker input embedding [1,1,H] written by <see cref="Run"/>. It is in GPU
    /// memory when <see cref="UsesCudaGraph"/> is true and in host memory otherwise.
    /// </summary>
    public OrtValue NextEmbeds { get; }

    /// <summary>Gets whether runs replay a captured CUDA graph.</summary>
    public bool UsesCudaGraph { get; }

    /// <summary>
    /// Opens the frame predictor (<c>code_predictor.onnx</c> of a NeuralCodecs export or
    /// <c>code_frame.onnx</c> of a mixed-precision folder), or returns null when the export does
    /// not list it.
    /// </summary>
    public static CodeFrame? TryOpen(
        Qwen3ExportManifest manifest, OnnxRuntimeOptions runtimeOptions, bool talkerOnGpu, int hiddenSize, int groups)
    {
        if (!manifest.Has(SubModel))
            return null;

        if (talkerOnGpu && OrtDeviceCopy.IsAvailable)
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
                    return new CodeFrame(session, useCudaGraph: true, hiddenSize, groups);
            }
            catch (OnnxRuntimeException ex)
            {
                Trace.TraceWarning($"The Qwen3 code frame graph cannot use CUDA graphs and runs without them: {ex.Message}");
            }
            session?.Dispose();
        }

        var plain = manifest.Open(SubModel, runtimeOptions);
        try
        {
            return new CodeFrame(plain, useCudaGraph: false, hiddenSize, groups);
        }
        catch
        {
            plain.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Writes the residual code sampling settings. They apply to every later <see cref="Run"/>.
    /// </summary>
    public void Configure(bool doSample, int topK, float topP, float temperature)
    {
        _hostInputs[3].GetTensorMutableDataAsSpan<bool>()[0] = doSample;
        _hostInputs[4].GetTensorMutableDataAsSpan<float>()[0] = temperature;
        _hostInputs[5].GetTensorMutableDataAsSpan<long>()[0] = topK;
        _hostInputs[6].GetTensorMutableDataAsSpan<float>()[0] = topP;
    }

    /// <summary>
    /// Predicts the residual codes of one frame. <paramref name="codes"/> receives all codes of the
    /// frame, starting with <paramref name="firstCode"/>, and <see cref="NextEmbeds"/> receives the
    /// sum of their embeddings plus <paramref name="text"/>.
    /// </summary>
    public void Run(ReadOnlySpan<float> hidden, long firstCode, ReadOnlySpan<float> text, Random random, Span<long> codes)
    {
        hidden.CopyTo(_hostInputs[0].GetTensorMutableDataAsSpan<float>());
        _hostInputs[1].GetTensorMutableDataAsSpan<long>()[0] = firstCode;
        text.CopyTo(_hostInputs[2].GetTensorMutableDataAsSpan<float>());
        var uniforms = _hostInputs[7].GetTensorMutableDataAsSpan<float>();
        if (_hostInputs[3].GetTensorDataAsSpan<bool>()[0])
        {
            for (var i = 0; i < uniforms.Length; i++)
                uniforms[i] = (float)random.NextDouble();
        }
        else
        {
            uniforms.Clear();
        }

        if (_deviceInputs is not null)
            OrtDeviceCopy.Copy(_hostInputs, _deviceInputs);
        _binding.SynchronizeBoundInputs();
        _session.RunWithBinding(_runOptions, _binding);
        _binding.SynchronizeBoundOutputs();
        if (_deviceCodes is not null)
            OrtDeviceCopy.Copy([_deviceCodes], [_hostCodes]);
        _hostCodes.GetTensorDataAsSpan<long>()[.._groups].CopyTo(codes);
    }

    private OrtValue Own(OrtValue value)
    {
        _owned.Add(value);
        return value;
    }

    /// <summary>Element types and shapes of the inputs, in <see cref="InputNames"/> order.</summary>
    private static (TensorElementType Type, long[] Shape)[] InputShapes(int hiddenSize, int groups) =>
    [
        (TensorElementType.Float, [1, hiddenSize]),
        (TensorElementType.Int64, [1, 1]),
        (TensorElementType.Float, [1, hiddenSize]),
        (TensorElementType.Bool, [1]),
        (TensorElementType.Float, [1]),
        (TensorElementType.Int64, [1]),
        (TensorElementType.Float, [1]),
        (TensorElementType.Float, [groups - 1])
    ];

    public void Dispose()
    {
        _binding?.Dispose();
        foreach (var value in _owned)
            value.Dispose();
        _owned.Clear();
        _deviceAllocator?.Dispose();
        _deviceMemory?.Dispose();
        _session?.Dispose();
        _runOptions.Dispose();
    }
}
