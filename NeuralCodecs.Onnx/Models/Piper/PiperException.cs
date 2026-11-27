namespace NeuralCodecs.Onnx.Models.Piper;

/// <summary>
/// Reports a Piper voice or synthesis error.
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