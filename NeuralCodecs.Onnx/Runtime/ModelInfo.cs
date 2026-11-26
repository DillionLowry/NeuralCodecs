using Microsoft.ML.OnnxRuntime;
using System.Text;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Name, shape and element type of one model input or output. A dimension of -1 is dynamic.
/// </summary>
/// <param name="Name">Tensor name in the ONNX graph.</param>
/// <param name="Shape">Dimensions. A value of -1 marks a dynamic dimension.</param>
/// <param name="ElementType">.NET name of the element type, such as <c>Single</c> or <c>Int64</c>.</param>
public sealed record TensorInfo(string Name, IReadOnlyList<int> Shape, string ElementType)
{
    /// <inheritdoc />
    public override string ToString() => $"{Name} [{string.Join(", ", Shape)}] {ElementType}";
}

/// <summary>
/// Describes a loaded model: its file, audio rates, and the inputs and outputs of its ONNX graph.
/// <see cref="ToString"/> formats it for display.
/// </summary>
public sealed record ModelInfo
{
    /// <summary>Model name, such as <c>NeuCodec</c> or <c>Parakeet CTC</c>.</summary>
    public required string ModelName { get; init; }

    /// <summary>Path of the ONNX file the session was created from, when known.</summary>
    public string? ModelPath { get; init; }

    /// <summary>Audio sample rate in Hz.</summary>
    public int SampleRate { get; init; }

    /// <summary>Samples per frame, for models with a fixed hop length.</summary>
    public int? HopLength { get; init; }

    /// <summary>Architecture identifier from the model configuration, when it has one.</summary>
    public string? Architecture { get; init; }

    /// <summary>Configuration version, when it has one.</summary>
    public string? Version { get; init; }

    /// <summary>Graph inputs, in session order.</summary>
    public IReadOnlyList<TensorInfo> Inputs { get; init; } = [];

    /// <summary>Graph outputs, in session order.</summary>
    public IReadOnlyList<TensorInfo> Outputs { get; init; } = [];

    /// <summary>Additional configuration metadata.</summary>
    public IReadOnlyDictionary<string, string> Metadata { get; init; } = new Dictionary<string, string>();

    /// <summary>Reads the inputs and outputs of a session.</summary>
    internal static (IReadOnlyList<TensorInfo> Inputs, IReadOnlyList<TensorInfo> Outputs) Describe(InferenceSession session) =>
        (Describe(session.InputMetadata), Describe(session.OutputMetadata));

    private static IReadOnlyList<TensorInfo> Describe(IReadOnlyDictionary<string, NodeMetadata> metadata) =>
        [.. metadata.Select(m => new TensorInfo(m.Key, m.Value.Dimensions.ToArray(), m.Value.ElementType.Name))];

    /// <summary>Formats the model information as multi-line text.</summary>
    public override string ToString()
    {
        var sb = new StringBuilder();
        sb.AppendLine($"{ModelName} Model Information:");
        if (!string.IsNullOrEmpty(ModelPath))
            sb.AppendLine($"Path: {ModelPath}");
        if (!string.IsNullOrEmpty(Architecture))
            sb.AppendLine($"Architecture: {Architecture}");
        sb.AppendLine($"Sample Rate: {SampleRate}Hz");
        if (HopLength is { } hop)
            sb.AppendLine($"Hop Length: {hop}");
        if (!string.IsNullOrEmpty(Version))
            sb.AppendLine($"Version: {Version}");

        if (Metadata.Count > 0)
        {
            sb.AppendLine("Metadata:");
            foreach (var (key, value) in Metadata)
                sb.AppendLine($"  {key}: {value}");
        }

        sb.AppendLine($"Inputs: {string.Join("; ", Inputs)}");
        sb.AppendLine($"Outputs: {string.Join("; ", Outputs)}");
        return sb.ToString();
    }
}
