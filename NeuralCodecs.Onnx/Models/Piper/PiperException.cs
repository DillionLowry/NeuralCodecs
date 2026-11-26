namespace NeuralCodecs.Onnx.Models.Piper;

public sealed class PiperException : Exception
{
    public PiperException(string message) : base(message)
    {
    }

    public PiperException(string message, Exception innerException) : base(message, innerException)
    {
    }
}