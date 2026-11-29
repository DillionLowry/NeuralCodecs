namespace NeuralCodecs.Onnx.Models;

public readonly record struct PiperSynthesizeOptions(
    long SpeakerId,
    float LengthScale,
    float NoiseScale,
    float NoiseWScale);