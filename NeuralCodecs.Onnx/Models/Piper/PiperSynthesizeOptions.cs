namespace NeuralCodecs.Onnx.Models.Piper;

public readonly record struct PiperSynthesizeOptions(
    long SpeakerId,
    float LengthScale,
    float NoiseScale,
    float NoiseWScale);
