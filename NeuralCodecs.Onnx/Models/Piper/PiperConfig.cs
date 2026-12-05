using System.Text.Json.Serialization;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Settings of a Piper voice, read from the JSON file that ships next to the voice's ONNX file.
/// The properties follow upstream Piper's <c>PiperConfig</c>, which flattens the file's
/// <c>espeak</c>, <c>audio</c> and <c>inference</c> sections.
/// </summary>
public sealed record PiperConfig
{
    /// <summary>espeak-ng voice used to phonemize text (<c>espeak.voice</c>). Default: en-us.</summary>
    public string EspeakVoice { get; init; } = "en-us";

    /// <summary>Sample rate in Hz of the generated audio (<c>audio.sample_rate</c>). Default: 22050.</summary>
    public int SampleRate { get; init; } = 22050;

    /// <summary>Number of speakers of a multi-speaker voice (<c>num_speakers</c>). Default: 1.</summary>
    public int NumSpeakers { get; init; } = 1;

    /// <summary>Audio samples per decoder frame (<c>hop_length</c>). Default: 256.</summary>
    public int HopLength { get; init; } = 256;

    /// <summary>
    /// Phoneme ids of each phoneme (<c>phoneme_id_map</c>). A key is a phoneme character and its
    /// value the ids it is written as. Required.
    /// </summary>
    public IReadOnlyDictionary<string, long[]> PhonemeIdMap { get; init; } = new Dictionary<string, long[]>();

    /// <summary>Default speaking rate scale (<c>inference.length_scale</c>). Default: 1.0.</summary>
    public float LengthScale { get; init; } = 1.0f;

    /// <summary>Default generator noise scale (<c>inference.noise_scale</c>). Default: 0.667.</summary>
    public float NoiseScale { get; init; } = 0.667f;

    /// <summary>Default phoneme duration noise scale (<c>inference.noise_w</c>). Default: 0.8.</summary>
    public float NoiseWScale { get; init; } = 0.8f;

    /// <summary>Reads a Piper voice JSON file. Values missing from the file keep their defaults.</summary>
    /// <exception cref="ConfigurationException">The file cannot be read or parsed, or its values are invalid.</exception>
    public static PiperConfig FromFile(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        var file = ModelConfigFile.Read<VoiceFile>(path);
        var defaults = new PiperConfig();
        var config = new PiperConfig
        {
            EspeakVoice = file.Espeak?.Voice ?? defaults.EspeakVoice,
            SampleRate = file.Audio?.SampleRate ?? defaults.SampleRate,
            NumSpeakers = file.NumSpeakers ?? defaults.NumSpeakers,
            HopLength = file.HopLength ?? defaults.HopLength,
            PhonemeIdMap = file.PhonemeIdMap ?? defaults.PhonemeIdMap,
            LengthScale = file.Inference?.LengthScale ?? defaults.LengthScale,
            NoiseScale = file.Inference?.NoiseScale ?? defaults.NoiseScale,
            NoiseWScale = file.Inference?.NoiseW ?? defaults.NoiseWScale
        };
        config.Validate();
        return config;
    }

    /// <summary>Checks that every value is usable.</summary>
    /// <exception cref="ConfigurationException">A value is missing or out of range.</exception>
    public void Validate()
    {
        if (string.IsNullOrWhiteSpace(EspeakVoice))
            throw Invalid(nameof(EspeakVoice), "EspeakVoice must not be empty.");
        if (SampleRate <= 0)
            throw Invalid(nameof(SampleRate), $"SampleRate must be positive, but is {SampleRate}.");
        if (NumSpeakers <= 0)
            throw Invalid(nameof(NumSpeakers), $"NumSpeakers must be positive, but is {NumSpeakers}.");
        if (HopLength <= 0)
            throw Invalid(nameof(HopLength), $"HopLength must be positive, but is {HopLength}.");
        if (PhonemeIdMap is not { Count: > 0 })
            throw Invalid(nameof(PhonemeIdMap), "PhonemeIdMap is empty.");
        if (PhonemeIdMap.Values.Any(ids => ids is null))
            throw Invalid(nameof(PhonemeIdMap), "PhonemeIdMap has a null entry.");
        if (!(LengthScale > 0f) || !float.IsFinite(LengthScale))
            throw Invalid(nameof(LengthScale), $"LengthScale must be positive, but is {LengthScale}.");
        if (!(NoiseScale >= 0f) || !float.IsFinite(NoiseScale))
            throw Invalid(nameof(NoiseScale), $"NoiseScale must be 0 or more, but is {NoiseScale}.");
        if (!(NoiseWScale >= 0f) || !float.IsFinite(NoiseWScale))
            throw Invalid(nameof(NoiseWScale), $"NoiseWScale must be 0 or more, but is {NoiseWScale}.");
    }

    private static ConfigurationException Invalid(string property, string message) =>
        new($"Piper {message}", property);

    /// <summary>Layout of the voice JSON file.</summary>
    private sealed class VoiceFile
    {
        [JsonPropertyName("espeak")]
        public EspeakSection? Espeak { get; set; }

        [JsonPropertyName("audio")]
        public AudioSection? Audio { get; set; }

        [JsonPropertyName("num_speakers")]
        public int? NumSpeakers { get; set; }

        [JsonPropertyName("hop_length")]
        public int? HopLength { get; set; }

        [JsonPropertyName("phoneme_id_map")]
        public Dictionary<string, long[]>? PhonemeIdMap { get; set; }

        [JsonPropertyName("inference")]
        public InferenceSection? Inference { get; set; }
    }

    private sealed class EspeakSection
    {
        [JsonPropertyName("voice")]
        public string? Voice { get; set; }
    }

    private sealed class AudioSection
    {
        [JsonPropertyName("sample_rate")]
        public int? SampleRate { get; set; }
    }

    private sealed class InferenceSection
    {
        [JsonPropertyName("noise_scale")]
        public float? NoiseScale { get; set; }

        [JsonPropertyName("length_scale")]
        public float? LengthScale { get; set; }

        [JsonPropertyName("noise_w")]
        public float? NoiseW { get; set; }
    }
}
