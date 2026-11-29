namespace NeuralCodecs.Onnx.Models.Piper;

/// <summary>
/// Reports an unusable voice config, a model that is not a Piper voice, or a failed synthesis run.
/// A missing file is a <see cref="FileNotFoundException"/> or the session factory's error.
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