using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the NeuCodec decoder. NeuCodec is an FSQ-based audio codec operating at
/// 24kHz with 50Hz frame rate.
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
    /// Output sample rate in Hz. The published decoders produce 24 kHz audio, and
    /// <see cref="Models.NeuCodec.NeuCodecDecoder"/> rejects any other value.
    /// </summary>
    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; } = 24000;

    /// <summary>
    /// Samples per code at <see cref="SampleRate"/>. The published decoders use 480 (50 Hz codes at
    /// 24 kHz), and <see cref="Models.NeuCodec.NeuCodecDecoder"/> rejects any other value.
    /// </summary>
    [JsonPropertyName("hop_length")]
    public int HopLength { get; set; } = 480;

    /// <summary>
    /// Gets or sets the frame rate in Hz.
    /// </summary>
    [JsonIgnore]
    public float FrameRate => SampleRate / (float)HopLength;

    /// <summary>
    /// Gets or sets the FSQ codebook levels. NeuCodec uses 8 levels per dimension: [4,4,4,4,4,4,4,4].
    /// </summary>
    [JsonPropertyName("fsq_levels")]
    public int[] FSQLevels { get; set; } = [4, 4, 4, 4, 4, 4, 4, 4];

    /// <summary>
    /// Gets or sets the total number of possible FSQ codes. For levels [4,4,4,4,4,4,4,4], this is
    /// 4^8 = 65536.
    /// </summary>
    [JsonIgnore]
    public int TotalCodes => FSQLevels.Aggregate(1, (acc, level) => acc * level);

    /// <summary>
    /// Smallest code the decoder accepts. Must be 0 or more. Default: 0.
    /// </summary>
    [JsonPropertyName("min_code")]
    public int MinCode { get; set; } = 0;

    /// <summary>
    /// Largest code the decoder accepts. Must be at most 65535 (<see cref="TotalCodes"/> - 1 for
    /// the default levels). Default: 65535.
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

    /// <summary>
    /// Configuration for the int8 quantized NeuCodec decoder.
    /// </summary>
    [JsonIgnore]
    public static NeuCodecConfig Int8 => new()
    {
        ModelPath = "neuphonic/neucodec-onnx-decoder-int8"
    };

    /// <summary>
    /// Returns whether <paramref name="codes"/> is non-empty and every code is between
    /// <see cref="MinCode"/> and <see cref="MaxCode"/>.
    /// </summary>
    /// <param name="codes">Codes to validate</param>
    /// <returns>True if all codes are valid</returns>
    public bool ValidateCodes(int[] codes) => codes is not null && ValidateCodes(codes.AsSpan());

    /// <summary>
    /// Returns whether <paramref name="codes"/> is non-empty and every code is between
    /// <see cref="MinCode"/> and <see cref="MaxCode"/>.
    /// </summary>
    /// <param name="codes">Codes to validate</param>
    /// <returns>True if all codes are valid</returns>
    public bool ValidateCodes(long[] codes) => codes is not null && ValidateCodes(codes.AsSpan());

    /// <summary>
    /// Returns whether <paramref name="codes"/> is non-empty and every code is between
    /// <see cref="MinCode"/> and <see cref="MaxCode"/>.
    /// </summary>
    public bool ValidateCodes(ReadOnlySpan<int> codes) => !codes.IsEmpty && IndexOfInvalidCode(codes) < 0;

    /// <summary>
    /// Returns whether <paramref name="codes"/> is non-empty and every code is between
    /// <see cref="MinCode"/> and <see cref="MaxCode"/>.
    /// </summary>
    public bool ValidateCodes(ReadOnlySpan<long> codes) => !codes.IsEmpty && IndexOfInvalidCode(codes) < 0;

    /// <summary>
    /// Returns the index of the first code outside <see cref="MinCode"/>..<see cref="MaxCode"/>,
    /// or -1.
    /// </summary>
    internal int IndexOfInvalidCode(ReadOnlySpan<int> codes)
    {
        for (var i = 0; i < codes.Length; i++)
        {
            if (codes[i] < MinCode || codes[i] > MaxCode)
                return i;
        }
        return -1;
    }

    /// <inheritdoc cref="IndexOfInvalidCode(ReadOnlySpan{int})"/>
    internal int IndexOfInvalidCode(ReadOnlySpan<long> codes)
    {
        for (var i = 0; i < codes.Length; i++)
        {
            if (codes[i] < MinCode || codes[i] > MaxCode)
                return i;
        }
        return -1;
    }

    /// <summary>
    /// Checks that this configuration matches what the published NeuCodec decoders support: 24 kHz
    /// output, a 480-sample hop and a code range within 0..65535.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is not supported.</exception>
    public void Validate()
    {
        if (SampleRate != Models.NeuCodec.NeuCodecDecoder.SampleRate)
            throw new ArgumentOutOfRangeException(nameof(SampleRate), SampleRate,
                $"The NeuCodec decoder produces {Models.NeuCodec.NeuCodecDecoder.SampleRate} Hz audio.");
        if (HopLength != Models.NeuCodec.NeuCodecDecoder.HopLength)
            throw new ArgumentOutOfRangeException(nameof(HopLength), HopLength,
                $"The NeuCodec decoder uses {Models.NeuCodec.NeuCodecDecoder.HopLength} samples per code.");
        if (MinCode < 0 || MinCode > MaxCode)
            throw new ArgumentOutOfRangeException(nameof(MinCode), MinCode, $"MinCode must be between 0 and MaxCode ({MaxCode}).");
        if (MaxCode > MaxSupportedCode)
            throw new ArgumentOutOfRangeException(nameof(MaxCode), MaxCode, $"MaxCode must be at most {MaxSupportedCode}.");
    }

    // FSQ levels [4,4,4,4,4,4,4,4] give 4^8 = 65536 codes.
    private const int MaxSupportedCode = 65535;

    /// <summary>
    /// Returns the number of samples the published NeuCodec ONNX decoders produce for
    /// <paramref name="codeLength"/> codes: (codes - 1) * <see cref="HopLength"/>, and none for a
    /// single code.
    /// </summary>
    /// <param name="codeLength">Number of FSQ codes</param>
    /// <returns>Audio length in samples</returns>
    public int CalculateAudioLength(int codeLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(codeLength);
        return Math.Max(codeLength - 1, 0) * HopLength;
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