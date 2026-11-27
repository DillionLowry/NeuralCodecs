using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Models.OuteTTS;

/// <summary>
/// Audio features for OuteTTS voice synthesis. Values are normalized to 0-100 range.
/// </summary>
public struct AudioFeatures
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
    public AudioFeatures Features { get; set; }
}

/// <summary>
/// Speaker profile for OuteTTS voice cloning.
/// </summary>
public class SpeakerProfile
{
    /// <summary>
    /// Transcript of the reference audio.
    /// </summary>
    [JsonPropertyName("text")]
    public string Text { get; set; } = string.Empty;

    /// <summary>
    /// Words of the transcript, in order, with their codes and features.
    /// </summary>
    [JsonPropertyName("words")]
    public List<WordInfo> Words { get; set; } = [];

    /// <summary>
    /// Audio features of the whole reference audio.
    /// </summary>
    [JsonPropertyName("global_features")]
    public AudioFeatures GlobalFeatures { get; set; }

    /// <summary>
    /// Version of the outetts interface the profile was made for. 3 is the OuteTTS 1.0 interface.
    /// It is not checked.
    /// </summary>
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

    /// <summary>
    /// Parses a speaker profile from JSON in the format <see cref="SaveToFileAsync"/> writes.
    /// </summary>
    /// <exception cref="System.Text.Json.JsonException">The JSON is not a valid profile.</exception>
    /// <exception cref="InvalidOperationException">The JSON is the literal null.</exception>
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

    private const string DefaultProfileResourceName = "NeuralCodecs.Onnx.Models.OuteTTS.default-speaker.json";
    private static readonly Lazy<SpeakerProfile> _default = new(LoadDefault, LazyThreadSafetyMode.ExecutionAndPublication);

    /// <summary>
    /// Gets the default speaker profile. Loaded from the embedded resource on first access.
    /// </summary>
    public static SpeakerProfile Default => _default.Value;

    private static SpeakerProfile LoadDefault()
    {
        try
        {
            using var stream = typeof(SpeakerProfile).Assembly.GetManifestResourceStream(DefaultProfileResourceName)
                ?? throw new InvalidOperationException($"Embedded resource '{DefaultProfileResourceName}' not found in assembly");
            using var reader = new StreamReader(stream);
            return FromJson(reader.ReadToEnd());
        }
        catch (Exception ex) when (ex is not InvalidOperationException)
        {
            throw new InvalidOperationException("Failed to load default speaker profile from embedded resource", ex);
        }
    }

    /// <summary>
    /// An empty profile. OuteTTS uses the model's own voice for it.
    /// </summary>
    public static SpeakerProfile None => new SpeakerProfile
    {
        Text = string.Empty,
        Words = [],
        GlobalFeatures = new AudioFeatures(50, 50, 50),
        InterfaceVersion = 3
    };
}