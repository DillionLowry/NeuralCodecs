namespace NeuralCodecs.Onnx.Modules.Qwen3TTS;

public class AddedToken
{
    public string Content { get; set; }
    public bool Special { get; set; }
    public bool Lstrip { get; set; }
    public bool Rstrip { get; set; }
    public bool SingleWord { get; set; }
}