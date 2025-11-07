using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the Mimi (Kyutai) neural audio codec model.
/// Mimi is a state-of-the-art audio codec that combines semantic and acoustic information
/// into audio tokens running at 12.5Hz with a bitrate of 1.1kbps.
/// </summary>
[method: JsonConstructor]
public class MimiConfig() : IModelConfig
{
    /// <summary>
    /// Gets or sets the compute device configuration for the model.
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
    /// Gets or sets the number of audio channels. Default is 1 (mono).
    /// </summary>
    [JsonPropertyName("audio_channels")]
    public int AudioChannels { get; set; } = 1;

    /// <summary>
    /// Gets or sets the dimensionality of each codebook entry.
    /// </summary>
    [JsonPropertyName("codebook_dim")]
    public int CodebookDim { get; set; } = 256;

    /// <summary>
    /// Gets or sets the size of the vector quantization codebook.
    /// </summary>
    [JsonPropertyName("codebook_size")]
    public int CodebookSize { get; set; } = 2048;

    /// <summary>
    /// Gets or sets the number of quantizers (codebook levels). Default is 32.
    /// </summary>
    [JsonPropertyName("num_quantizers")]
    public int NumQuantizers { get; set; } = 32;

    /// <summary>
    /// Gets or sets the number of semantic quantizers. Default is 1.
    /// </summary>
    [JsonPropertyName("num_semantic_quantizers")]
    public int NumSemanticQuantizers { get; set; } = 1;

    /// <summary>
    /// Gets or sets the hidden layer size for the transformer.
    /// </summary>
    [JsonPropertyName("hidden_size")]
    public int HiddenSize { get; set; } = 512;

    /// <summary>
    /// Gets or sets the intermediate/feed-forward layer size.
    /// </summary>
    [JsonPropertyName("intermediate_size")]
    public int IntermediateSize { get; set; } = 2048;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    [JsonPropertyName("num_hidden_layers")]
    public int NumHiddenLayers { get; set; } = 8;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    [JsonPropertyName("num_attention_heads")]
    public int NumAttentionHeads { get; set; } = 8;

    /// <summary>
    /// Gets or sets the number of key-value attention heads.
    /// </summary>
    [JsonPropertyName("num_key_value_heads")]
    public int NumKeyValueHeads { get; set; } = 8;

    /// <summary>
    /// Gets or sets the dimension of each attention head.
    /// </summary>
    [JsonPropertyName("head_dim")]
    public int HeadDim { get; set; } = 64;

    /// <summary>
    /// Gets or sets the number of filters in the encoder/decoder.
    /// </summary>
    [JsonPropertyName("num_filters")]
    public int NumFilters { get; set; } = 64;

    /// <summary>
    /// Gets or sets the upsampling ratios for the decoder. Default is [8, 6, 5, 4].
    /// </summary>
    [JsonPropertyName("upsampling_ratios")]
    public int[] UpsamplingRatios { get; set; } = [8, 6, 5, 4];

    /// <summary>
    /// Gets or sets the compression factor. Default is 2.
    /// </summary>
    [JsonPropertyName("compress")]
    public int Compress { get; set; } = 2;

    /// <summary>
    /// Gets or sets the kernel size for convolutions.
    /// </summary>
    [JsonPropertyName("kernel_size")]
    public int KernelSize { get; set; } = 7;

    /// <summary>
    /// Gets or sets the last kernel size.
    /// </summary>
    [JsonPropertyName("last_kernel_size")]
    public int LastKernelSize { get; set; } = 3;

    /// <summary>
    /// Gets or sets the residual kernel size.
    /// </summary>
    [JsonPropertyName("residual_kernel_size")]
    public int ResidualKernelSize { get; set; } = 3;

    /// <summary>
    /// Gets or sets the dilation growth rate.
    /// </summary>
    [JsonPropertyName("dilation_growth_rate")]
    public int DilationGrowthRate { get; set; } = 2;

    /// <summary>
    /// Gets or sets the number of residual layers.
    /// </summary>
    [JsonPropertyName("num_residual_layers")]
    public int NumResidualLayers { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether to use causal convolutions.
    /// </summary>
    [JsonPropertyName("use_causal_conv")]
    public bool UseCausalConv { get; set; } = true;

    /// <summary>
    /// Gets or sets the padding mode. Default is "constant".
    /// </summary>
    [JsonPropertyName("pad_mode")]
    public string PadMode { get; set; } = "constant";

    /// <summary>
    /// Gets or sets whether to normalize the audio input.
    /// </summary>
    [JsonPropertyName("normalize")]
    public bool Normalize { get; set; } = false;

    /// <summary>
    /// Gets or sets the upsample groups for grouped convolutions.
    /// </summary>
    [JsonPropertyName("upsample_groups")]
    public int UpsampleGroups { get; set; } = 512;

    /// <summary>
    /// Gets or sets the hidden activation function name. Default is "gelu".
    /// </summary>
    [JsonPropertyName("hidden_act")]
    public string HiddenAct { get; set; } = "gelu";

    /// <summary>
    /// Gets or sets the layer normalization epsilon.
    /// </summary>
    [JsonPropertyName("norm_eps")]
    public double NormEps { get; set; } = 1e-05;

    /// <summary>
    /// Gets or sets the attention dropout rate.
    /// </summary>
    [JsonPropertyName("attention_dropout")]
    public double AttentionDropout { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets whether to use attention bias.
    /// </summary>
    [JsonPropertyName("attention_bias")]
    public bool AttentionBias { get; set; } = false;

    /// <summary>
    /// Gets or sets the sliding window size for attention.
    /// </summary>
    [JsonPropertyName("sliding_window")]
    public int SlidingWindow { get; set; } = 250;

    /// <summary>
    /// Gets or sets the maximum position embeddings.
    /// </summary>
    [JsonPropertyName("max_position_embeddings")]
    public int MaxPositionEmbeddings { get; set; } = 8000;

    /// <summary>
    /// Gets or sets the RoPE (Rotary Position Embedding) theta value.
    /// </summary>
    [JsonPropertyName("rope_theta")]
    public double RopeTheta { get; set; } = 10000.0;

    /// <summary>
    /// Gets or sets the vector quantization hidden dimension.
    /// </summary>
    [JsonPropertyName("vector_quantization_hidden_dimension")]
    public int VectorQuantizationHiddenDimension { get; set; } = 256;

    /// <summary>
    /// Gets or sets the trim right ratio for audio processing.
    /// </summary>
    [JsonPropertyName("trim_right_ratio")]
    public double TrimRightRatio { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the initializer range for weight initialization.
    /// </summary>
    [JsonPropertyName("initializer_range")]
    public double InitializerRange { get; set; } = 0.02;

    /// <summary>
    /// Gets or sets the layer scale initial scale.
    /// </summary>
    [JsonPropertyName("layer_scale_initial_scale")]
    public double LayerScaleInitialScale { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets whether to use convolution shortcuts.
    /// </summary>
    [JsonPropertyName("use_conv_shortcut")]
    public bool UseConvShortcut { get; set; } = false;

    /// <summary>
    /// Gets or sets whether to use cache during inference.
    /// </summary>
    [JsonPropertyName("use_cache")]
    public bool UseCache { get; set; } = false;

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
