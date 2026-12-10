using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Describes a SNAC (Multi-Scale Neural Audio Codec) export. <see cref="Snac"/> reads it from the
/// export's <c>config.json</c>, so it is only needed for an export without one.
/// </summary>
public sealed record SnacConfig
{
    /// <summary>
    /// Sample rate in Hz of the audio the codec takes and returns.
    /// </summary>
    [JsonPropertyName("sampling_rate")]
    public int SampleRate { get; init; } = 44100;

    /// <summary>
    /// Entries per codebook. Codes are 0 to this value minus 1.
    /// </summary>
    [JsonPropertyName("codebook_size")]
    public int CodebookSize { get; init; } = 4096;

    /// <summary>
    /// Temporal stride of each code level, coarsest first. The length is the level count.
    /// </summary>
    [JsonPropertyName("vq_strides")]
    public int[] VQStrides { get; init; } = [8, 4, 2, 1];

    /// <summary>
    /// hubertsiuzdak/snac_44khz: four levels.
    /// </summary>
    public static SnacConfig Snac44kHz => new();

    /// <summary>
    /// hubertsiuzdak/snac_32khz: four levels.
    /// </summary>
    public static SnacConfig Snac32kHz => new() { SampleRate = 32000 };

    /// <summary>
    /// hubertsiuzdak/snac_24khz: three levels, used by Orpheus and Maya1.
    /// </summary>
    public static SnacConfig Snac24kHz => new() { SampleRate = 24000, VQStrides = [4, 2, 1] };

    /// <summary>
    /// Reads a SNAC <c>config.json</c>.
    /// </summary>
    /// <exception cref="ConfigurationException">
    /// The file cannot be read or parsed, or its values are invalid.
    /// </exception>
    public static SnacConfig FromFile(string path)
    {
        var config = ModelConfigFile.Read<SnacConfig>(path);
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
            throw new ConfigurationException($"SNAC SampleRate must be positive, but is {SampleRate}.", nameof(SampleRate));
        if (CodebookSize <= 0)
            throw new ConfigurationException($"SNAC CodebookSize must be positive, but is {CodebookSize}.", nameof(CodebookSize));
        if (VQStrides is not { Length: > 0 } || VQStrides.Any(stride => stride <= 0))
            throw new ConfigurationException("SNAC VQStrides must be one or more positive strides.", nameof(VQStrides));
    }

    /// <summary>
    /// Returns <paramref name="config"/>, else the config.json next to the decoder, else the preset
    /// for the model's level count. The result is checked against that count.
    /// </summary>
    internal static SnacConfig Resolve(SnacConfig? config, string decoderPath, int levels)
    {
        try
        {
            return ResolveCore(config, decoderPath, levels);
        }
        catch (ConfigurationException ex)
        {
            throw new LoadException(ex.Message, ex, "SNAC", decoderPath);
        }
    }

    private static SnacConfig ResolveCore(SnacConfig? config, string decoderPath, int levels)
    {
        string source;
        if (config is not null)
        {
            config.Validate();
            source = "The SNAC config";
        }
        else if (ModelConfigFile.Find(decoderPath) is { } file)
        {
            config = FromFile(file);
            source = file;
        }
        else
        {
            // 32 kHz and 44.1 kHz both have four levels. Only 44.1 kHz is published as ONNX.
            return levels switch
            {
                3 => Snac24kHz,
                4 => Snac44kHz,
                _ => throw new LoadException(
                    $"The SNAC export has no config.json and {levels} code levels, which matches no preset. Pass a SnacConfig.",
                    "SNAC", decoderPath)
            };
        }

        if (config.VQStrides.Length != levels)
        {
            throw new LoadException(
                $"{source} has {config.VQStrides.Length} VQ levels, but the model uses {levels}.", "SNAC", decoderPath);
        }

        return config;
    }
}