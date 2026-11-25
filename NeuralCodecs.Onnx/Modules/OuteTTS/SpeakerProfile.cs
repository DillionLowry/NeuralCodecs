using System.Reflection;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Modules.OuteTTS;

/// <summary>
/// Audio features for OuteTTS voice synthesis.
/// Values are normalized to 0-100 range.
/// </summary>
public struct AudioFeatures
{
    [JsonPropertyName("energy")]
    public int Energy { get; set; }

    [JsonPropertyName("spectral_centroid")]
    public int SpectralCentroid { get; set; }

    [JsonPropertyName("pitch")]
    public int Pitch { get; set; }

    public AudioFeatures(int energy, int spectralCentroid, int pitch)
    {
        Energy = energy;
        SpectralCentroid = spectralCentroid;
        Pitch = pitch;
    }
}

/// <summary>
/// Word-level information for OuteTTS speaker profiles.
/// </summary>
public class WordInfo
{
    [JsonPropertyName("word")]
    public string Word { get; set; } = string.Empty;

    [JsonPropertyName("duration")]
    public double Duration { get; set; }

    [JsonPropertyName("c1")]
    public List<int> C1 { get; set; } = [];

    [JsonPropertyName("c2")]
    public List<int> C2 { get; set; } = [];

    [JsonPropertyName("features")]
    public AudioFeatures Features { get; set; }
}

/// <summary>
/// Speaker profile for OuteTTS voice cloning.
/// Matches the JSON format used by the Python implementation.
/// </summary>
public class SpeakerProfile
{
    [JsonPropertyName("text")]
    public string Text { get; set; } = string.Empty;

    [JsonPropertyName("words")]
    public List<WordInfo> Words { get; set; } = [];

    [JsonPropertyName("global_features")]
    public AudioFeatures GlobalFeatures { get; set; }

    [JsonPropertyName("interface_version")]
    public int InterfaceVersion { get; set; } = 3;

    private static readonly System.Text.Json.JsonSerializerOptions _jsonOptions = new()
    {
        WriteIndented = true
    };

    /// <summary>
    /// Saves the speaker profile to a JSON file.
    /// </summary>
    public async Task SaveToFileAsync(string filePath)
    {
        var json = System.Text.Json.JsonSerializer.Serialize(this, _jsonOptions);
        await File.WriteAllTextAsync(filePath, json).ConfigureAwait(false);
    }

    /// <summary>
    /// Loads a speaker profile from a JSON file.
    /// </summary>
    public static async Task<SpeakerProfile> LoadFromFileAsync(string filePath)
    {
        var json = await File.ReadAllTextAsync(filePath).ConfigureAwait(false);
        var profile = System.Text.Json.JsonSerializer.Deserialize<SpeakerProfile>(json);
        return profile ?? throw new InvalidOperationException($"Failed to deserialize speaker profile from {filePath}");
    }

    public static SpeakerProfile FromJson(string json)
    {
        var profile = System.Text.Json.JsonSerializer.Deserialize<SpeakerProfile>(json);
        return profile ?? throw new InvalidOperationException("Failed to deserialize speaker profile from JSON string");
    }

    /// <summary>
    /// Gets the total duration of the speaker audio in seconds.
    /// </summary>
    public double GetTotalDuration()
    {
        return Words.Sum(w => w.Duration);
    }

    /// <summary>
    /// Gets the total number of audio codes.
    /// </summary>
    public int GetTotalCodeCount()
    {
        return Words.Sum(w => Math.Min(w.C1.Count, w.C2.Count));
    }

    private static SpeakerProfile? _default;
    private const string DefaultProfileResourceName = "NeuralCodecs.Onnx.Modules.OuteTTS.default-speaker.json";
    
    /// <summary>
    /// Gets the default speaker profile. Loaded lazily from embedded resource on first access.
    /// </summary>
    public static SpeakerProfile Default
    {
        get
        {
            if (_default == null)
            {
                try
                {
                    var assembly = Assembly.GetExecutingAssembly();
                    using var stream = assembly.GetManifestResourceStream(DefaultProfileResourceName);
                    
                    if (stream == null)
                    {
                        throw new InvalidOperationException($"Embedded resource '{DefaultProfileResourceName}' not found in assembly");
                    }
                    
                    using var reader = new StreamReader(stream);
                    var json = reader.ReadToEnd();
                    _default = FromJson(json);
                }
                catch (Exception ex) when (ex is not InvalidOperationException)
                {
                    throw new InvalidOperationException("Failed to load default speaker profile from embedded resource", ex);
                }
            }
            return _default;
        }
    }

    public static SpeakerProfile None => new SpeakerProfile
    {
        Text = string.Empty,
        Words = [],
        GlobalFeatures = new AudioFeatures(50, 50, 50),
        InterfaceVersion = 3
    };
}