using NeuralCodecs.Core.Exceptions;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Gives every model the same failure type: a constructor that cannot load its files throws
/// <see cref="LoadException"/> with the cause as its inner exception.
/// </summary>
internal static class ModelLoad
{
    /// <summary>
    /// Whether <paramref name="ex"/> should be reported as a load failure. Bad arguments, unsupported
    /// or conflicting options and cancellation keep their own types.
    /// </summary>
    public static bool IsLoadFailure(Exception ex) =>
        ex is not (LoadException or ArgumentException or NotSupportedException or ConfigurationException
            or OperationCanceledException);

    /// <summary>
    /// Wraps <paramref name="ex"/> for the model at <paramref name="path"/>.
    /// </summary>
    public static LoadException Wrap(string model, string path, Exception ex) =>
        new($"Failed to load {model}: {ex.Message}", ex, model, path);
}
