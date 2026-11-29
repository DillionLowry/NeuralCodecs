using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Models.Piper;

internal sealed class PiperVoiceConfigDto
{
    [JsonPropertyName("espeak")]
    public EspeakSectionDto? Espeak { get; set; }

    [JsonPropertyName("audio")]
    public AudioSectionDto? Audio { get; set; }

    [JsonPropertyName("num_speakers")]
    public int NumSpeakers { get; set; } = 1;

    [JsonPropertyName("hop_length")]
    public int? HopLength { get; set; }

    [JsonPropertyName("phoneme_id_map")]
    public Dictionary<string, long[]>? PhonemeIdMap { get; set; }

    [JsonPropertyName("inference")]
    public InferenceSectionDto? Inference { get; set; }
}

internal sealed class EspeakSectionDto
{
    [JsonPropertyName("voice")]
    public string? Voice { get; set; }
}

internal sealed class AudioSectionDto
{
    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; } = 22050;
}

internal sealed class InferenceSectionDto
{
    [JsonPropertyName("noise_scale")]
    public float? NoiseScale { get; set; }

    [JsonPropertyName("length_scale")]
    public float? LengthScale { get; set; }

    [JsonPropertyName("noise_w")]
    public float? NoiseW { get; set; }
}

[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(PiperVoiceConfigDto))]
internal sealed partial class PiperJsonContext : JsonSerializerContext
{
}