using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the NeuCodec decoder.
/// NeuCodec is an FSQ-based audio codec operating at 24kHz with 50Hz frame rate.
/// </summary>
[method: JsonConstructor]
public class NeuCodecConfig() : IModelConfig
{
    /// <summary>
    /// Gets or sets the compute device configuration for the model.
    /// </summary>
    [JsonIgnore]
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <summary>
    /// Gets or sets the architecture identifier.
    /// </summary>
    [JsonIgnore]
    public string Architecture { get; set; } = "neucodec";

    /// <summary>
    /// Gets or sets the version of the model configuration.
    /// </summary>
    [JsonIgnore]
    public string Version { get; set; } = "1.0.0";

    /// <summary>
    /// Gets or sets additional metadata associated with the model configuration.
    /// </summary>
    [JsonIgnore]
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>
    {
        { "model_type", "audio_codec" },
        { "quantization", "FSQ" },
        { "framework", "onnx" }
    };

    /// <summary>
    /// Gets or sets the audio sampling rate in Hz. NeuCodec operates at 24kHz.
    /// </summary>
    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; } = 24000;

    /// <summary>
    /// Gets or sets the hop length between frames (in samples).
    /// NeuCodec uses 480 samples per hop at 24kHz = 50Hz frame rate.
    /// </summary>
    [JsonPropertyName("hop_length")]
    public int HopLength { get; set; } = 480;

    /// <summary>
    /// Gets or sets the frame rate in Hz.
    /// </summary>
    [JsonIgnore]
    public float FrameRate => SampleRate / (float)HopLength; // 50Hz

    /// <summary>
    /// Gets or sets the FSQ codebook levels.
    /// NeuCodec uses 8 levels per dimension: [4,4,4,4,4,4,4,4].
    /// </summary>
    [JsonPropertyName("fsq_levels")]
    public int[] FSQLevels { get; set; } = [4, 4, 4, 4, 4, 4, 4, 4];

    /// <summary>
    /// Gets or sets the total number of possible FSQ codes.
    /// For levels [4,4,4,4,4,4,4,4], this is 4^8 = 65536.
    /// </summary>
    [JsonIgnore]
    public int TotalCodes => FSQLevels.Aggregate(1, (acc, level) => acc * level);

    /// <summary>
    /// Gets or sets the minimum valid FSQ code value.
    /// </summary>
    [JsonPropertyName("min_code")]
    public int MinCode { get; set; } = 0;

    /// <summary>
    /// Gets or sets the maximum valid FSQ code value.
    /// </summary>
    [JsonPropertyName("max_code")]
    public int MaxCode { get; set; } = 65535;

    /// <summary>
    /// Gets or sets the model path.
    /// </summary>
    [JsonIgnore]
    public string? ModelPath { get; set; } = "neuphonic/neucodec-onnx-decoder";

    /// <summary>
    /// Gets a predefined configuration for NeuCodec 24kHz.
    /// </summary>
    [JsonIgnore]
    public static NeuCodecConfig Default => new();

    [JsonIgnore]
    public static NeuCodecConfig Int8 => new()
    {
        ModelPath = "neuphonic/neucodec-onnx-decoder-int8"
    };

    /// <summary>
    /// Validates FSQ codes to ensure they are within the expected range.
    /// </summary>
    /// <param name="codes">Codes to validate</param>
    /// <returns>True if all codes are valid</returns>
    public bool ValidateCodes(int[] codes)
    {
        if (codes == null || codes.Length == 0)
            return false;

        return codes.All(code => code >= MinCode && code <= MaxCode);
    }

    /// <summary>
    /// Validates FSQ codes to ensure they are within the expected range.
    /// </summary>
    /// <param name="codes">Codes to validate</param>
    /// <returns>True if all codes are valid</returns>
    public bool ValidateCodes(long[] codes)
    {
        if (codes == null || codes.Length == 0)
            return false;

        return codes.All(code => code >= MinCode && code <= MaxCode);
    }

    /// <summary>
    /// Calculates the expected audio length from the number of FSQ codes.
    /// </summary>
    /// <param name="codeLength">Number of FSQ codes</param>
    /// <returns>Expected audio sample length</returns>
    public int CalculateAudioLength(int codeLength)
    {
        return codeLength * HopLength;
    }

    /// <summary>
    /// Gets a string representation of the configuration.
    /// </summary>
    public override string ToString()
    {
        return $"NeuCodec Config: {SampleRate}Hz, {FrameRate}Hz frame rate, " +
               $"{HopLength} samples/hop, FSQ levels: [{string.Join(",", FSQLevels)}], " +
               $"{TotalCodes} total codes";
    }
}
