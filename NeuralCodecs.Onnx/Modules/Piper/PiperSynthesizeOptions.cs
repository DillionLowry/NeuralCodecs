namespace NeuralCodecs.Onnx.Modules.Piper;

public readonly record struct PiperSynthesizeOptions(
    long SpeakerId,
    float LengthScale,
    float NoiseScale,
    float NoiseWScale);
