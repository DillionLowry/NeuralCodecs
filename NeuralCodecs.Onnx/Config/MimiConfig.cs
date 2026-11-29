using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration for the Mimi (Kyutai) neural audio codec. Mimi combines semantic and acoustic
/// information into audio tokens running at 12.5 Hz with a bitrate of 1.1 kbps.
/// </summary>
/// <remarks>
/// Holds the settings that describe the audio and the codes. The architecture hyperparameters in
/// config.json are fixed by the ONNX export, so <see cref="FromJson"/> skips them.
/// </remarks>
[method: JsonConstructor]
public class MimiConfig() : IModelConfig
{
    /// <summary>
    /// Device the codec runs on when its runtime options set none. Default: CPU.
    /// </summary>
    [JsonIgnore]
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <summary>
    /// Gets or sets the architecture identifier. Default is "mimi".
    /// </summary>
    [JsonIgnore]
    public string Architecture { get; set; } = "mimi";

    /// <summary>
    /// Gets or sets the version of the model configuration.
    /// </summary>
    [JsonIgnore]
    public string Version { get; set; } = "1.0.0";

    /// <summary>
    /// Gets or sets additional metadata associated with the model configuration.
    /// </summary>
    [JsonIgnore]
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>();

    /// <summary>
    /// Gets or sets the model type identifier.
    /// </summary>
    [JsonPropertyName("model_type")]
    public string ModelType { get; set; } = "mimi";

    /// <summary>
    /// Gets or sets the audio sampling rate in Hz. Default is 24000 Hz.
    /// </summary>
    [JsonPropertyName("sampling_rate")]
    public int SamplingRate { get; set; } = 24000;

    /// <summary>
    /// Gets or sets the sample rate (alias for SamplingRate to satisfy IModelConfig).
    /// </summary>
    [JsonIgnore]
    public int SampleRate
    {
        get => SamplingRate;
        set => SamplingRate = value;
    }

    /// <summary>
    /// Gets or sets the frame rate in Hz. Default is 12.5 Hz (80ms frames).
    /// </summary>
    [JsonPropertyName("frame_rate")]
    public double FrameRate { get; set; } = 12.5;

    /// <summary>
    /// Gets or sets the number of audio channels. Default is 1 (mono), the only value
    /// <see cref="Models.Mimi"/> accepts.
    /// </summary>
    [JsonPropertyName("audio_channels")]
    public int AudioChannels { get; set; } = 1;

    /// <summary>
    /// Gets or sets the size of the vector quantization codebook.
    /// </summary>
    [JsonPropertyName("codebook_size")]
    public int CodebookSize { get; set; } = 2048;

    /// <summary>
    /// Gets or sets the number of quantizers (codebook levels). Default is 32. <see cref="Models.Mimi"/>
    /// checks it against the export's code tensors.
    /// </summary>
    [JsonPropertyName("num_quantizers")]
    public int NumQuantizers { get; set; } = 32;

    /// <summary>
    /// Gets or sets the number of semantic quantizers. Default is 1.
    /// </summary>
    [JsonPropertyName("num_semantic_quantizers")]
    public int NumSemanticQuantizers { get; set; } = 1;

    /// <summary>
    /// Gets or sets the path to the model file.
    /// </summary>
    [JsonIgnore]
    public string? ModelPath { get; set; } = "onnx-community/kyutai-mimi-ONNX";

    /// <summary>
    /// Gets a predefined configuration for the default Mimi 24kHz model.
    /// </summary>
    [JsonIgnore]
    public static MimiConfig Default => new();

    /// <summary>
    /// Creates a Mimi configuration from a JSON configuration file.
    /// </summary>
    /// <param name="configPath">Path to the config.json file</param>
    /// <returns>A configured MimiConfig instance</returns>
    public static MimiConfig FromJson(string configPath)
    {
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"Configuration file not found: {configPath}");

        var json = File.ReadAllText(configPath);
        var config = System.Text.Json.JsonSerializer.Deserialize<MimiConfig>(json,
            new System.Text.Json.JsonSerializerOptions
            {
                PropertyNameCaseInsensitive = true,
                ReadCommentHandling = System.Text.Json.JsonCommentHandling.Skip
            });

        return config ?? throw new InvalidOperationException("Failed to deserialize configuration");
    }
}