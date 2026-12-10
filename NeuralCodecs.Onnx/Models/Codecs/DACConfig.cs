using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Describes a DAC (Descript Audio Codec) export. <see cref="Dac"/> reads it from the export's
/// <c>config.json</c>, so it is only needed for an export without one.
/// </summary>
public sealed record DacConfig
{
    /// <summary>
    /// Sample rate in Hz of the audio the codec takes and returns.
    /// </summary>
    [JsonPropertyName("sampling_rate")]
    public int SampleRate { get; init; } = 16000;

    /// <summary>
    /// Encoder strides. Their product is <see cref="HopLength"/>.
    /// </summary>
    [JsonPropertyName("downsampling_ratios")]
    public int[] DownsamplingRatios { get; init; } = [2, 4, 5, 8];

    /// <summary>
    /// Number of codebooks, which is the code row count.
    /// </summary>
    [JsonPropertyName("n_codebooks")]
    public int NumCodebooks { get; init; } = 12;

    /// <summary>
    /// Entries per codebook. Codes are 0 to this value minus 1.
    /// </summary>
    [JsonPropertyName("codebook_size")]
    public int CodebookSize { get; init; } = 1024;

    /// <summary>
    /// Samples per code frame, the product of <see cref="DownsamplingRatios"/>. Hugging Face's
    /// DacConfig computes it the same way and ignores the <c>hop_length</c> key in config.json.
    /// </summary>
    [JsonIgnore]
    public int HopLength => DownsamplingRatios.Aggregate(1, (product, ratio) => product * ratio);

    /// <summary>
    /// Returns the number of samples the decoder produces for <paramref name="frames"/> code frames.
    /// </summary>
    /// <remarks>
    /// The Hugging Face decoder loses one sample at each odd upsampling stride, and later strides
    /// multiply that loss. Strides [8, 5, 4, 2] give frames * 320 - 8, and [8, 8, 4, 2] give frames
    /// * 512.
    /// </remarks>
    /// <param name="frames">Number of code frames</param>
    public int DecodedLength(int frames)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(frames);
        if (frames == 0)
            return 0;

        var length = frames;
        for (var i = DownsamplingRatios.Length - 1; i >= 0; i--)
        {
            var stride = DownsamplingRatios[i];
            length = length * stride - (stride % 2);
        }
        return length;
    }

    /// <summary>
    /// descript/dac_16khz: 12 codebooks.
    /// </summary>
    public static DacConfig Dac16kHz => new();

    /// <summary>
    /// descript/dac_24khz: 32 codebooks.
    /// </summary>
    public static DacConfig Dac24kHz => new() { SampleRate = 24000, NumCodebooks = 32 };

    /// <summary>
    /// descript/dac_44khz: 9 codebooks and strides [2, 4, 8, 8].
    /// </summary>
    public static DacConfig Dac44kHz => new() { SampleRate = 44100, NumCodebooks = 9, DownsamplingRatios = [2, 4, 8, 8] };

    /// <summary>
    /// OuteAI/DAC-speech-v1.0, the 24 kHz, 2-codebook codec used by OuteTTS.
    /// </summary>
    public static DacConfig DacSpeech => new() { SampleRate = 24000, NumCodebooks = 2 };

    /// <summary>
    /// Reads a Hugging Face DAC <c>config.json</c>.
    /// </summary>
    /// <exception cref="ConfigurationException">
    /// The file cannot be read or parsed, or its values are invalid.
    /// </exception>
    public static DacConfig FromFile(string path)
    {
        var config = ModelConfigFile.Read<DacConfig>(path);
        config.Validate();
        return config;
    }

    /// <summary>
    /// Checks that every value is usable.
    /// </summary>
    /// <exception cref="ConfigurationException">A value is out of range.</exception>
    public void Validate()
    {
        if (SampleRate <= 0)
            throw new ConfigurationException($"DAC SampleRate must be positive, but is {SampleRate}.", nameof(SampleRate));
        if (NumCodebooks <= 0)
            throw new ConfigurationException($"DAC NumCodebooks must be positive, but is {NumCodebooks}.", nameof(NumCodebooks));
        if (CodebookSize <= 0)
            throw new ConfigurationException($"DAC CodebookSize must be positive, but is {CodebookSize}.", nameof(CodebookSize));
        if (DownsamplingRatios is not { Length: > 0 } || DownsamplingRatios.Any(ratio => ratio <= 0))
            throw new ConfigurationException("DAC DownsamplingRatios must be one or more positive strides.", nameof(DownsamplingRatios));
    }

    /// <summary>
    /// Returns <paramref name="config"/>, else the config.json next to the decoder, else the preset
    /// for the model's codebook count. The result is checked against that count.
    /// </summary>
    internal static DacConfig Resolve(DacConfig? config, string decoderPath, int? modelCodebooks)
    {
        try
        {
            return ResolveCore(config, decoderPath, modelCodebooks);
        }
        catch (ConfigurationException ex)
        {
            throw new LoadException(ex.Message, ex, "DAC", decoderPath);
        }
    }

    private static DacConfig ResolveCore(DacConfig? config, string decoderPath, int? modelCodebooks)
    {
        string source;
        if (config is not null)
        {
            config.Validate();
            source = "The DAC config";
        }
        else if (ModelConfigFile.Find(decoderPath) is { } file)
        {
            config = FromFile(file);
            source = file;
        }
        else
        {
            config = modelCodebooks switch
            {
                12 => Dac16kHz,
                32 => Dac24kHz,
                9 => Dac44kHz,
                2 => DacSpeech,
                null => throw new LoadException(
                    "The DAC export has no config.json and its codebook count is dynamic. Pass a DacConfig.",
                    "DAC", decoderPath),
                int n => throw new LoadException(
                    $"The DAC export has no config.json and {n} codebooks, which matches no preset. Pass a DacConfig.",
                    "DAC", decoderPath)
            };
            return config;
        }

        if (modelCodebooks is int count && count != config.NumCodebooks)
        {
            throw new LoadException(
                $"{source} has {config.NumCodebooks} codebooks, but the model uses {count}.", "DAC", decoderPath);
        }

        return config;
    }
}