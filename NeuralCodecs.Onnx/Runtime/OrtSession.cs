using NeuralCodecs.Onnx.Config;
using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Runtime
{
    /// <summary>
    /// Wrapper around an <see cref="InferenceSession"/> created by <see cref="OnnxSessionFactory"/>,
    /// with cached input and output names and pass-through run methods.
    /// </summary>
    public class OrtSession : IDisposable
    {
        private readonly InferenceSession _session;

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

        /// <summary>Creates an ONNX Runtime session.</summary>
        /// <param name="path">Path to ONNX model file.</param>
        /// <param name="runtimeOptions">Resolved runtime options, as for <see cref="OnnxSessionFactory.Create"/>.</param>
        public OrtSession(string path, OnnxRuntimeOptions runtimeOptions)
        {
            _session = OnnxSessionFactory.Create(path, runtimeOptions);
            InputNames = _session.InputMetadata.Keys.ToArray();
            OutputNames = _session.OutputMetadata.Keys.ToArray();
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