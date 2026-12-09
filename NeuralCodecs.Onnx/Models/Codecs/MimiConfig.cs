using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Describes a Mimi export. <see cref="Mimi"/> reads it from the export's <c>config.json</c>, so it
/// is only needed for an export without one.
/// </summary>
public sealed record MimiConfig
{
    /// <summary>
    /// Sample rate in Hz of the audio the codec takes and returns.
    /// </summary>
    [JsonPropertyName("sampling_rate")]
    public int SampleRate { get; init; } = 24000;

    /// <summary>
    /// Code frames per second.
    /// </summary>
    [JsonPropertyName("frame_rate")]
    public float FrameRate { get; init; } = 12.5f;

    /// <summary>
    /// Audio channel count. The ONNX export takes mono audio.
    /// </summary>
    [JsonPropertyName("audio_channels")]
    public int AudioChannels { get; init; } = 1;

    /// <summary>
    /// Entries per codebook. Codes are 0 to this value minus 1.
    /// </summary>
    [JsonPropertyName("codebook_size")]
    public int CodebookSize { get; init; } = 2048;

    /// <summary>
    /// Number of quantizers, which is the code row count.
    /// </summary>
    [JsonPropertyName("num_quantizers")]
    public int NumQuantizers { get; init; } = 32;

    /// <summary>
    /// kyutai/mimi.
    /// </summary>
    public static MimiConfig Default => new();

    /// <summary>
    /// Reads a Hugging Face Mimi <c>config.json</c>.
    /// </summary>
    /// <exception cref="ConfigurationException">
    /// The file cannot be read or parsed, or its values are invalid.
    /// </exception>
    public static MimiConfig FromFile(string path)
    {
        var config = ModelConfigFile.Read<MimiConfig>(path);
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
            throw new ConfigurationException($"Mimi SampleRate must be positive, but is {SampleRate}.", nameof(SampleRate));
        if (!(FrameRate > 0) || !float.IsFinite(FrameRate))
            throw new ConfigurationException($"Mimi FrameRate must be positive, but is {FrameRate}.", nameof(FrameRate));
        if (AudioChannels != 1)
        {
            throw new ConfigurationException(
                $"Mimi encodes mono audio, but the config has AudioChannels = {AudioChannels}.", nameof(AudioChannels));
        }

        if (CodebookSize <= 0)
            throw new ConfigurationException($"Mimi CodebookSize must be positive, but is {CodebookSize}.", nameof(CodebookSize));
        if (NumQuantizers <= 0)
            throw new ConfigurationException($"Mimi NumQuantizers must be positive, but is {NumQuantizers}.", nameof(NumQuantizers));
    }

    /// <summary>
    /// Returns <paramref name="config"/>, else the config.json next to the decoder, else <see
    /// cref="Default"/>. The result is checked against the model's quantizer count.
    /// </summary>
    internal static MimiConfig Resolve(MimiConfig? config, string decoderPath, int? modelQuantizers)
    {
        try
        {
            return ResolveCore(config, decoderPath, modelQuantizers);
        }
        catch (ConfigurationException ex)
        {
            throw new LoadException(ex.Message, ex, "Mimi", decoderPath);
        }
    }

    private static MimiConfig ResolveCore(MimiConfig? config, string decoderPath, int? modelQuantizers)
    {
        string source;
        if (config is not null)
            source = "The Mimi config";
        else if (ModelConfigFile.Find(decoderPath) is { } file)
            (config, source) = (ModelConfigFile.Read<MimiConfig>(file), file);
        else
            (config, source) = (Default, "The default Mimi config");

        config.Validate();
        if (modelQuantizers is int count && count != config.NumQuantizers)
        {
            throw new LoadException(
                $"{source} has {config.NumQuantizers} quantizers, but the model uses {count}.", "Mimi", decoderPath);
        }

        return config;
    }
}