using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for the DAC (Descript Audio Codec) model. Contains parameters for both the
/// encoder and decoder architectures.
/// </summary>
[method: JsonConstructor]
public class DACConfig() : IModelConfig
{
    /// <summary>
    /// Device the codec runs on when its runtime options set none. Default: CPU.
    /// </summary>
    [JsonIgnore]
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <summary>
    /// Gets or sets the architecture identifier. Default is "dac".
    /// </summary>
    [JsonIgnore]
    public string Architecture { get; set; } = "dac";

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
    /// Gets or sets the audio sampling rate in Hz.
    /// </summary>
    [JsonPropertyName("sampling_rate")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>
    /// Gets or sets the dimensionality of the encoder's hidden layers.
    /// </summary>
    [JsonPropertyName("encoder_hidden_size")]
    public int EncoderHiddenSize { get; set; } = 64;

    /// <summary>
    /// Gets or sets the dimensionality of the decoder's hidden layers.
    /// </summary>
    [JsonPropertyName("decoder_hidden_size")]
    public int DecoderHiddenSize { get; set; } = 1536;

    /// <summary>
    /// Gets or sets the overall hidden size of the model.
    /// </summary>
    [JsonPropertyName("hidden_size")]
    public int HiddenSize { get; set; } = 1024;

    /// <summary>
    /// Samples per code frame: the product of <see cref="DownsamplingRatios"/> (320 for the 16 and
    /// 24 kHz models, 512 for 44.1 kHz). Hugging Face's DacConfig derives it the same way and
    /// ignores the hop_length in config.json, which is 512 for every published model.
    /// </summary>
    [JsonIgnore]
    public int HopLength => DownsamplingRatios.Aggregate(1, (product, ratio) => product * ratio);

    /// <summary>
    /// Gets or sets the downsampling ratios for the encoder.
    /// </summary>
    [JsonPropertyName("downsampling_ratios")]
    public int[] DownsamplingRatios { get; set; } = [2, 4, 5, 8];

    /// <summary>
    /// Gets or sets the upsampling ratios for the decoder.
    /// </summary>
    [JsonPropertyName("upsampling_ratios")]
    public int[] UpsamplingRatios { get; set; } = [8, 5, 4, 2];

    /// <summary>
    /// Gets or sets the number of codebooks in the vector quantizer.
    /// </summary>
    [JsonPropertyName("n_codebooks")]
    public int NumCodebooks { get; set; } = 12;

    /// <summary>
    /// Gets or sets the size of each codebook.
    /// </summary>
    [JsonPropertyName("codebook_size")]
    public int CodebookSize { get; set; } = 1024;

    /// <summary>
    /// Gets or sets the dimensionality of each codebook entry.
    /// </summary>
    [JsonPropertyName("codebook_dim")]
    public int CodebookDim { get; set; } = 8;

    /// <summary>
    /// Gets or sets the weight for the codebook loss.
    /// </summary>
    [JsonPropertyName("codebook_loss_weight")]
    public double CodebookLossWeight { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the weight for the commitment loss.
    /// </summary>
    [JsonPropertyName("commitment_loss_weight")]
    public double CommitmentLossWeight { get; set; } = 0.25;

    /// <summary>
    /// Gets or sets the dropout rate for the quantizer.
    /// </summary>
    [JsonPropertyName("quantizer_dropout")]
    public double QuantizerDropout { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets the torch data type used during training.
    /// </summary>
    [JsonPropertyName("torch_dtype")]
    public string TorchDtype { get; set; } = "float32";

    /// <summary>
    /// Gets or sets the model type identifier.
    /// </summary>
    [JsonPropertyName("model_type")]
    public string ModelType { get; set; } = "dac";

    /// <summary>
    /// Gets or sets the transformers version used.
    /// </summary>
    [JsonPropertyName("transformers_version")]
    public string? TransformersVersion { get; set; }

    /// <summary>
    /// Gets or sets the model path for loading weights.
    /// </summary>
    [JsonIgnore]
    public string? ModelPath { get; set; }

    /// <summary>
    /// Gets a predefined configuration for 16kHz DAC processing.
    /// </summary>
    [JsonIgnore]
    public static DACConfig DAC16kHz => new()
    {
        SampleRate = 16000,
        EncoderHiddenSize = 64,
        DecoderHiddenSize = 1536,
        HiddenSize = 1024,
        DownsamplingRatios = [2, 4, 5, 8],
        UpsamplingRatios = [8, 5, 4, 2],
        NumCodebooks = 12,
        CodebookSize = 1024,
        CodebookDim = 8,
        CodebookLossWeight = 1.0,
        CommitmentLossWeight = 0.25,
        QuantizerDropout = 0.0,
        TorchDtype = "float32",
        ModelType = "dac",
        ModelPath = "onnx-community/dac_16khz-ONNX"
    };

    /// <summary>
    /// Gets a predefined configuration for 24kHz DAC processing.
    /// </summary>
    [JsonIgnore]
    public static DACConfig DAC24kHz => new()
    {
        SampleRate = 24000,
        EncoderHiddenSize = 64,
        DecoderHiddenSize = 1536,
        HiddenSize = 1024,
        DownsamplingRatios = [2, 4, 5, 8],
        UpsamplingRatios = [8, 5, 4, 2],
        NumCodebooks = 32,
        CodebookSize = 1024,
        CodebookDim = 8,
        CodebookLossWeight = 1.0,
        CommitmentLossWeight = 0.25,
        QuantizerDropout = 0.0,
        TorchDtype = "float32",
        ModelType = "dac",
        ModelPath = "onnx-community/dac_24khz-ONNX"
    };

    /// <summary>
    /// Gets a predefined configuration for 44kHz DAC processing.
    /// </summary>
    [JsonIgnore]
    public static DACConfig DAC44kHz => new()
    {
        SampleRate = 44100,
        EncoderHiddenSize = 64,
        DecoderHiddenSize = 1536,
        HiddenSize = 1024,
        DownsamplingRatios = [2, 4, 8, 8],
        UpsamplingRatios = [8, 8, 4, 2],
        NumCodebooks = 9,
        CodebookSize = 1024,
        CodebookDim = 8,
        CodebookLossWeight = 1.0,
        CommitmentLossWeight = 0.25,
        QuantizerDropout = 0.0,
        TorchDtype = "float32",
        ModelType = "dac",
        ModelPath = "onnx-community/dac_44khz-ONNX"
    };

    /// <summary>
    /// Gets the configuration of OuteAI's 24kHz, 2-codebook DAC speech codec used by OuteTTS.
    /// </summary>
    [JsonIgnore]
    public static DACConfig DACSpeech => new()
    {
        SampleRate = 24000,
        EncoderHiddenSize = 64,
        DecoderHiddenSize = 1536,
        HiddenSize = 1024,
        DownsamplingRatios = [2, 4, 5, 8],
        UpsamplingRatios = [8, 5, 4, 2],
        NumCodebooks = 2,
        CodebookSize = 1024,
        CodebookDim = 8,
        CodebookLossWeight = 1.0,
        CommitmentLossWeight = 0.25,
        QuantizerDropout = 0.0,
        TorchDtype = "float32",
        ModelType = "dac",
        ModelPath = "OuteAI/DAC-speech-v1.0-ONNX"
    };
}