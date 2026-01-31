using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Modules.Qwen3TTS;

public class AddedTokenInfo
{
    [JsonPropertyName("content")]
    public string Content { get; set; }

    [JsonPropertyName("special")]
    public bool Special { get; set; }

    [JsonPropertyName("lstrip")]
    public bool Lstrip { get; set; }

    [JsonPropertyName("rstrip")]
    public bool Rstrip { get; set; }

    [JsonPropertyName("single_word")]
    public bool SingleWord { get; set; }
}