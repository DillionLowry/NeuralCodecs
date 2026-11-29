namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Reports an unusable voice config, a model that is not a Piper voice, or a failed synthesis run.
/// The constructor reports load problems as <see cref="global::NeuralCodecs.Core.Exceptions.LoadException"/>,
/// with this exception as the cause for an unusable config or model.
/// </summary>
public sealed class PiperException : Exception
{
    /// <summary>
    /// Creates the exception with a message.
    /// </summary>
    public PiperException(string message) : base(message)
    {
    }

    /// <summary>
    /// Creates the exception with a message and the exception that caused it.
    /// </summary>
    public PiperException(string message, Exception innerException) : base(message, innerException)
    {
    }
}