using Microsoft.ML.OnnxRuntime;
using System.Collections;
using System.Net;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Configuration options for ONNX Runtime session.
    /// </summary>
    public class OrtSessionConfig
    {
        /// <summary>Graph optimization level. Default: ALL.</summary>
        public GraphOptimizationLevel OptimizationLevel { get; set; } = GraphOptimizationLevel.ORT_ENABLE_ALL;
        /// <summary>Number of intra-operation threads (0 = auto). Default: 0.</summary>
        public int IntraOpNumThreads { get; set; } = 0;
        /// <summary>Number of inter-operation threads (0 = auto). Default: 0.</summary>
        public int InterOpNumThreads { get; set; } = 0;
        /// <summary>Execution mode: sequential or parallel. Default: SEQUENTIAL.</summary>
        public ExecutionMode ExecutionMode { get; set; } = ExecutionMode.ORT_SEQUENTIAL;
        /// <summary>Enable memory pattern optimization. Default: true.</summary>
        public bool EnableMemoryPattern { get; set; } = true;
        /// <summary>Enable CPU memory arena. Default: true.</summary>
        public bool EnableCpuMemArena { get; set; } = true;
        /// <summary>Log severity level. Default: 2 (WARNING).</summary>
        public int LogSeverityLevel { get; set; } = 2;
        /// <summary>Optional path to save optimized model.</summary>
        public string OptimizedModelFilePath { get; set; }
        /// <summary>Enable CUDA graph capture for reduced kernel launch overhead. Default: false.</summary>
        public bool EnableCudaGraph { get; set; } = false;
    }

    /// <summary>
    /// Wrapper around ONNX Runtime InferenceSession with simplified configuration.
    /// </summary>
    public class OrtSession : IDisposable
    {
        private readonly InferenceSession _session;
        private static OrtSessionConfig _defaultConfig = new OrtSessionConfig();

        /// <summary>Gets model metadata.</summary>
        public ModelMetadata ModelMetadata => _session.ModelMetadata;
        /// <summary>Gets input node metadata dictionary.</summary>
        public IReadOnlyDictionary<string, NodeMetadata> InputMetadata => _session.InputMetadata;
        /// <summary>Gets output node metadata dictionary.</summary>
        public IReadOnlyDictionary<string, NodeMetadata> OutputMetadata => _session.OutputMetadata;

        /// <summary>Gets the underlying InferenceSession.</summary>
        public InferenceSession Session => _session;
        /// <summary>Gets array of input names.</summary>
        public string[] InputNames { get; }
        /// <summary>Gets array of output names.</summary>
        public string[] OutputNames { get; }

        public static OrtSessionConfig DefaultConfig
        {
            get => _defaultConfig;
            set => _defaultConfig = value ?? new OrtSessionConfig();
        }

        /// <summary>
        /// Creates an ONNX Runtime session from a model file with execution providers.
        /// </summary>
        /// <param name="path">Path to ONNX model file.</param>
        /// <param name="providers">Execution providers (e.g., "CUDAExecutionProvider", "CPUExecutionProvider").</param>
        public OrtSession(string path, params string[] providers) : this(path, null, providers)
        {
        }

        /// <summary>
        /// Creates an ONNX Runtime session with full configuration.
        /// </summary>
        /// <param name="path">Path to ONNX model file.</param>
        /// <param name="config">Session configuration (null uses default).</param>
        /// <param name="providers">Execution providers.</param>
        public OrtSession(string path, OrtSessionConfig config, params string[] providers)
        {
            config ??= _defaultConfig;
            _session = new InferenceSession(path, BuildOptions(config, providers));
            InputNames = _session.InputMetadata.Keys.ToArray();
            OutputNames = _session.OutputMetadata.Keys.ToArray();
        }

        private static SessionOptions BuildOptions(OrtSessionConfig cfg, string[] providers)
        {
            var opts = new SessionOptions
            {
                GraphOptimizationLevel = cfg.OptimizationLevel,
                ExecutionMode = cfg.ExecutionMode,
                EnableMemoryPattern = cfg.EnableMemoryPattern,
                EnableCpuMemArena = cfg.EnableCpuMemArena,
                LogSeverityLevel = (OrtLoggingLevel)cfg.LogSeverityLevel
            };
            if (cfg.IntraOpNumThreads > 0) opts.IntraOpNumThreads = cfg.IntraOpNumThreads;
            if (cfg.InterOpNumThreads > 0) opts.InterOpNumThreads = cfg.InterOpNumThreads;
            if (!string.IsNullOrEmpty(cfg.OptimizedModelFilePath))
                opts.OptimizedModelFilePath = cfg.OptimizedModelFilePath;
            
            foreach (var p in providers)
            {
                switch (p)
                {
                    case "CUDAExecutionProvider":
                        var cudaOpts = new OrtCUDAProviderOptions();
                        if (cfg.EnableCudaGraph)
                            cudaOpts.UpdateOptions(new Dictionary<string, string>(){ { "enable_cuda_graph", "1" } });
                        opts.AppendExecutionProvider_CUDA(cudaOpts);
                        break;
                    case "CPUExecutionProvider": opts.AppendExecutionProvider_CPU(); break;
                }
            }
            return opts;
        }

        /// <summary>
        /// Runs inference with specified outputs.
        /// </summary>
        /// <param name="runOptions">Execution options.</param>
        /// <param name="inputs">Input dictionary.</param>
        /// <param name="outputNames">Names of outputs to compute.</param>
        /// <returns>Collection of output OrtValues.</returns>
        public IDisposableReadOnlyCollection<OrtValue> Run(
            RunOptions runOptions,
            IReadOnlyDictionary<string, OrtValue> inputs,
            IReadOnlyCollection<string> outputNames)
            => _session.Run(runOptions, inputs, outputNames);

        /// <summary>
        /// Runs inference with all output nodes.
        /// </summary>
        /// <param name="runOptions">Execution options.</param>
        /// <param name="inputs">Input dictionary.</param>
        /// <returns>Collection of all output OrtValues.</returns>
        public IDisposableReadOnlyCollection<OrtValue> Run(
            RunOptions runOptions,
            IReadOnlyDictionary<string, OrtValue> inputs)
            => _session.Run(runOptions, inputs, OutputNames);

        public OrtIoBinding CreateIoBinding() => _session.CreateIoBinding();

        public IDisposableReadOnlyCollection<OrtValue> RunWithBoundResults(RunOptions opts, OrtIoBinding binding)
            => _session.RunWithBoundResults(opts, binding);

        /// <summary>Runs with IO binding, writing into pre-bound outputs. No result collection to dispose.</summary>
        public void RunWithBinding(RunOptions opts, OrtIoBinding binding)
            => _session.RunWithBinding(opts, binding);

        /// <summary>Runs inference writing directly into pre-allocated output OrtValues (zero-copy output).</summary>
        public void RunPreAllocated(RunOptions runOptions,
            IReadOnlyCollection<string> inputNames, IReadOnlyCollection<OrtValue> inputValues,
            IReadOnlyCollection<string> outputNames, IReadOnlyCollection<OrtValue> outputValues)
            => _session.Run(runOptions, inputNames, inputValues, outputNames, outputValues);

        public void Dispose() => _session?.Dispose();
    }
}

public static class InferenceSessionExtensions
{
    public static IDisposableReadOnlyCollection<OrtValue> Run(
        this InferenceSession session,
        IReadOnlyDictionary<string, OrtValue> inputs,
        IReadOnlyCollection<string>? outputNames = null)
    {
        var runOptions = new RunOptions();
        return session.Run(runOptions, inputs, outputNames ?? [.. session.OutputMetadata.Keys]);
    }
    public static IDisposableReadOnlyCollection<OrtValue> Run(
        this InferenceSession session,
        RunOptions runOptions,
        IReadOnlyDictionary<string, OrtValue> inputs,
        IReadOnlyCollection<string>? outputNames = null)
    {
        return session.Run(runOptions, inputs, outputNames ?? [.. session.OutputMetadata.Keys]);
    }


}