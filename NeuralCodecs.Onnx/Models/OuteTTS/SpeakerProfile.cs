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
    /// Version of the outetts interface the profile was made for. Only 3, the OuteTTS 1.0
    /// interface, is accepted.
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
    /// <exception cref="InvalidDataException">The file does not hold a usable profile.</exception>
    public static async Task<SpeakerProfile> LoadFromFileAsync(string filePath)
    {
        var json = await File.ReadAllTextAsync(filePath).ConfigureAwait(false);
        return Parse(json, filePath);
    }

    /// <summary>
    /// Parses a speaker profile from JSON in the format <see cref="SaveToFileAsync"/> writes.
    /// </summary>
    /// <exception cref="InvalidDataException">The JSON does not hold a usable profile.</exception>
    public static SpeakerProfile FromJson(string json) => Parse(json, "The speaker profile JSON");

    private static SpeakerProfile Parse(string json, string source)
    {
        SpeakerProfile? profile;
        try
        {
            profile = System.Text.Json.JsonSerializer.Deserialize<SpeakerProfile>(json);
        }
        catch (System.Text.Json.JsonException ex)
        {
            throw new InvalidDataException($"{source} is not a speaker profile: {ex.Message}", ex);
        }

        if (profile is null)
            throw new InvalidDataException($"{source} is not a speaker profile: it is null.");
        if (profile.FindProblem() is { } problem)
            throw new InvalidDataException($"{source} is not a usable speaker profile: {problem}");
        return profile;
    }

    private const int CodebookSize = 1024;

    /// <summary>
    /// Checks that the profile can be used in a prompt: interface version 3, a transcript and words
    /// (or neither, as in <see cref="None"/>), the same number of codes in both codebooks of each
    /// word, codes from 0 to 1023 and features from 0 to 100.
    /// </summary>
    /// <exception cref="ArgumentException">The profile is not usable. The message says why.</exception>
    public void Validate()
    {
        if (FindProblem() is { } problem)
            throw new ArgumentException($"Invalid speaker profile: {problem}");
    }

    private string? FindProblem()
    {
        if (InterfaceVersion != 3)
            return $"interface_version is {InterfaceVersion}. Only version 3 profiles work with OuteTTS 1.0.";
        if (Text is null)
            return "text is null.";
        if (Words is null)
            return "words is null.";
        if (Words.Count == 0)
            return string.IsNullOrWhiteSpace(Text) ? null : "it has a transcript but no words.";
        if (string.IsNullOrWhiteSpace(Text))
            return "it has words but no transcript.";
        if (!InRange(GlobalFeatures))
            return "a global feature is outside 0 to 100.";

        var codes = 0;
        for (int i = 0; i < Words.Count; i++)
        {
            var word = Words[i];
            if (word is null)
                return $"word {i} is null.";
            if (string.IsNullOrWhiteSpace(word.Word))
                return $"word {i} has no text.";
            if (word.C1 is null || word.C2 is null)
                return $"word {i} ('{word.Word}') has a null code list.";
            if (word.C1.Count != word.C2.Count)
                return $"word {i} ('{word.Word}') has {word.C1.Count} c1 codes and {word.C2.Count} c2 codes.";
            if (!double.IsFinite(word.Duration) || word.Duration < 0)
                return $"word {i} ('{word.Word}') has duration {word.Duration}.";
            if (!InRange(word.Features))
                return $"word {i} ('{word.Word}') has a feature outside 0 to 100.";
            for (int c = 0; c < word.C1.Count; c++)
            {
                if (word.C1[c] is < 0 or >= CodebookSize || word.C2[c] is < 0 or >= CodebookSize)
                    return $"word {i} ('{word.Word}') has a code outside 0 to {CodebookSize - 1}.";
            }
            codes += word.C1.Count;
        }

        return codes == 0 ? "no word has audio codes." : null;
    }

    private static bool InRange(AudioFeatures features) =>
        features.Energy is >= 0 and <= 100 &&
        features.SpectralCentroid is >= 0 and <= 100 &&
        features.Pitch is >= 0 and <= 100;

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
        catch (Exception ex) when (ex is not InvalidOperationException and not InvalidDataException)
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