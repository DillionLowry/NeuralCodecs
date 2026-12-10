using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Audio features for OuteTTS voice synthesis. Values are in the 0 to 100 range.
/// </summary>
public struct OuteTtsAudioFeatures
{
    /// <summary>
    /// Loudness, from 0 to 100.
    /// </summary>
    [JsonPropertyName("energy")]
    public int Energy { get; set; }

    /// <summary>
    /// Spectral centroid (brightness), from 0 to 100.
    /// </summary>
    [JsonPropertyName("spectral_centroid")]
    public int SpectralCentroid { get; set; }

    /// <summary>
    /// Pitch, from 0 to 100.
    /// </summary>
    [JsonPropertyName("pitch")]
    public int Pitch { get; set; }

    /// <summary>
    /// Creates features from values from 0 to 100.
    /// </summary>
    public OuteTtsAudioFeatures(int energy, int spectralCentroid, int pitch)
    {
        Energy = energy;
        SpectralCentroid = spectralCentroid;
        Pitch = pitch;
    }
}
