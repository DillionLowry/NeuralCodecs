using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Word-level information for OuteTTS speaker profiles.
/// </summary>
public class OuteTTSWord
{
    /// <summary>
    /// The word, as it appears in the transcript.
    /// </summary>
    [JsonPropertyName("word")]
    public string Word { get; set; } = string.Empty;

    /// <summary>
    /// Length of the word in the reference audio, in seconds.
    /// </summary>
    [JsonPropertyName("duration")]
    public double Duration { get; set; }

    /// <summary>
    /// DAC codes of the first codebook for this word.
    /// </summary>
    [JsonPropertyName("c1")]
    public List<int> C1 { get; set; } = [];

    /// <summary>
    /// DAC codes of the second codebook for this word.
    /// </summary>
    [JsonPropertyName("c2")]
    public List<int> C2 { get; set; } = [];

    /// <summary>
    /// Audio features of this word.
    /// </summary>
    [JsonPropertyName("features")]
    public OuteTTSAudioFeatures Features { get; set; }
}
