using NeuralCodecs.Core.Configuration;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration for the NeMo Nano neural audio codec.
/// NeMo Nano is a lightweight codec operating at 22.05kHz with configurable bitrates.
/// </summary>
public class NeMoNanoConfig : IModelConfig
{
    /// <summary>
    /// Gets or sets the device configuration for model execution.
    /// </summary>
    [JsonIgnore]
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <summary>
    /// Gets or sets the sample rate for audio processing.
    /// All NeMo Nano variants use 22050 Hz.
    /// </summary>
    [JsonPropertyName("sample_rate")]
    public int SampleRate { get; set; } = 22050;

    /// <summary>
    /// Gets or sets the architecture name of the model.
    /// </summary>
    [JsonIgnore]
    public string Architecture { get; set; } = "NeMo Nano";

    /// <summary>
    /// Gets or sets the version identifier of the model.
    /// </summary>
    [JsonIgnore]
    public string Version { get; set; } = "1.0";

    /// <summary>
    /// Gets or sets additional metadata associated with the model.
    /// </summary>
    [JsonIgnore]
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>
    {
        { "framework", "NeMo" },
        { "model_type", "audio_codec" },
        { "source", "nvidia/nemo-nano-codec-22khz" }
    };

    /// <summary>
    /// Gets or sets the default model path.
    /// </summary>
    [JsonIgnore]
    public string? ModelPath { get; set; }

    /// <summary>
    /// Gets or sets the number of audio channels.
    /// NeMo Nano expects mono audio (1 channel).
    /// </summary>
    [JsonPropertyName("audio_channels")]
    public int Channels { get; set; } = 1;

    /// <summary>
    /// Gets or sets the embedding dimension of the encoder output.
    /// Varies by variant: 16 (0.6kbps), 52 (1.78kbps), 32 (1.89kbps).
    /// </summary>
    [JsonPropertyName("encoded_dim")]
    public int EmbeddingDim { get; set; } = 16;

    /// <summary>
    /// Gets or sets the frame rate of the encoded representation.
    /// 12.5 fps for 0.6/1.78kbps variants, 21.5 fps for 1.89kbps variant.
    /// </summary>
    [JsonPropertyName("frame_rate")]
    public float FrameRate { get; set; } = 12.5f;

    /// <summary>
    /// Gets or sets the number of audio samples per frame.
    /// 1764 samples for 12.5fps variants, 1024 samples for 21.5fps variant.
    /// </summary>
    [JsonPropertyName("samples_per_frame")]
    public int SamplesPerFrame { get; set; } = 1764;

    /// <summary>
    /// Gets or sets the number of codebooks used for quantization.
    /// Varies by variant: 4 (0.6kbps), 13 (1.78kbps), 8 (1.89kbps).
    /// </summary>
    [JsonPropertyName("num_codebooks")]
    public int NumCodebooks { get; set; } = 4;

    /// <summary>
    /// Gets or sets the codebook size (number of discrete tokens per codebook).
    /// Varies by variant: 4032 (0.6kbps), 2016 (1.78kbps), 2016 (1.89kbps).
    /// </summary>
    [JsonPropertyName("codebook_size")]
    public int CodebookSize { get; set; } = 4032;

    /// <summary>
    /// Gets or sets the quantization levels per group for FSQ.
    /// Varies by variant.
    /// </summary>
    [JsonPropertyName("fsq_levels")]
    public int[] FSQLevels { get; set; } = [9, 8, 8, 7];

    /// <summary>
    /// Gets or sets the approximate bitrate of the codec in kbps.
    /// </summary>
    [JsonPropertyName("bitrate_kbps")]
    public double BitRate { get; set; } = 0.6;

    /// <summary>
    /// Gets or sets the compression ratio.
    /// Calculated based on bitrate and sample rate.
    /// </summary>
    [JsonIgnore]
    public double CompressionRatio { get; set; } = 1837.0;

    /// <summary>
    /// Gets or sets whether to normalize audio before encoding.
    /// Default is true to ensure audio is in the expected range.
    /// </summary>
    public bool NormalizeAudio { get; set; } = true;

    /// <summary>
    /// Gets or sets the maximum audio amplitude for normalization.
    /// Default is 1.0 (full scale).
    /// </summary>
    public float MaxAmplitude { get; set; } = 1.0f;

    /// <summary>
    /// Gets a predefined configuration for the 0.6kbps @ 12.5fps variant.
    /// Designed for fine-tuning with limited speakers, not recommended for general use.
    /// </summary>
    [JsonIgnore]
    public static NeMoNanoConfig NeMoNano0_6Kbps => new()
    {
        SampleRate = 22050,
        Channels = 1,
        EmbeddingDim = 16,
        FrameRate = 12.5f,
        SamplesPerFrame = 1764,
        NumCodebooks = 4,
        CodebookSize = 4032,
        FSQLevels = [9, 8, 8, 7],
        BitRate = 0.6,
        CompressionRatio = 1837.0,
        ModelPath = "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps",
        Metadata = new Dictionary<string, string>
        {
            { "framework", "NeMo" },
            { "model_type", "audio_codec" },
            { "source", "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps" },
            { "variant", "0.6kbps-12.5fps" },
            { "note", "Designed for fine-tuning with limited speakers" }
        }
    };

    /// <summary>
    /// Gets a predefined configuration for the 1.78kbps @ 12.5fps variant.
    /// Recommended for general-purpose audio encoding.
    /// </summary>
    [JsonIgnore]
    public static NeMoNanoConfig NeMoNano1_78Kbps => new()
    {
        SampleRate = 22050,
        Channels = 1,
        EmbeddingDim = 52,
        FrameRate = 12.5f,
        SamplesPerFrame = 1764,
        NumCodebooks = 13,
        CodebookSize = 2016,
        FSQLevels = [8, 7, 6, 6],
        BitRate = 1.78,
        CompressionRatio = 614.0,
        ModelPath = "nvidia/nemo-nano-codec-22khz-1.78kbps-12.5fps",
        Metadata = new Dictionary<string, string>
        {
            { "framework", "NeMo" },
            { "model_type", "audio_codec" },
            { "source", "nvidia/nemo-nano-codec-22khz-1.78kbps-12.5fps" },
            { "variant", "1.78kbps-12.5fps" },
            { "note", "Recommended for general-purpose use" }
        }
    };

    /// <summary>
    /// Gets a predefined configuration for the 1.89kbps @ 21.5fps variant.
    /// Recommended for use with Magpie TTS and general-purpose encoding.
    /// </summary>
    [JsonIgnore]
    public static NeMoNanoConfig NeMoNano1_89Kbps => new()
    {
        SampleRate = 22050,
        Channels = 1,
        EmbeddingDim = 32,
        FrameRate = 21.533203125f,
        SamplesPerFrame = 1024,
        NumCodebooks = 8,
        CodebookSize = 2016,
        FSQLevels = [8, 7, 6, 6],
        BitRate = 1.89,
        CompressionRatio = 578.0,
        ModelPath = "nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps",
        Metadata = new Dictionary<string, string>
        {
            { "framework", "NeMo" },
            { "model_type", "audio_codec" },
            { "source", "nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps" },
            { "variant", "1.89kbps-21.5fps" },
            { "note", "Best with Magpie TTS, recommended for general use" }
        }
    };

    /// <summary>
    /// Creates a default configuration for NeMo Nano codec (0.6kbps variant).
    /// </summary>
    public NeMoNanoConfig()
    {
        ModelPath = "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps";
    }

    /// <summary>
    /// Validates the configuration settings.
    /// </summary>
    /// <returns>True if configuration is valid</returns>
    /// <exception cref="InvalidOperationException">Thrown when configuration is invalid</exception>
    public bool Validate()
    {
        if (SampleRate <= 0)
            throw new InvalidOperationException($"Invalid sample rate: {SampleRate}. Must be positive.");

        if (Channels != 1)
            throw new InvalidOperationException($"Invalid channel count: {Channels}. NeMo Nano requires mono audio (1 channel).");

        if (EmbeddingDim <= 0)
            throw new InvalidOperationException($"Invalid embedding dimension: {EmbeddingDim}. Must be positive.");

        if (FrameRate <= 0)
            throw new InvalidOperationException($"Invalid frame rate: {FrameRate}. Must be positive.");

        if (MaxAmplitude <= 0)
            throw new InvalidOperationException($"Invalid max amplitude: {MaxAmplitude}. Must be positive.");

        return true;
    }

    /// <summary>
    /// Gets a string representation of the configuration.
    /// </summary>
    public override string ToString()
    {
        return $"NeMo Nano Config: {SampleRate}Hz, {Channels}ch, {NumCodebooks} codebooks, " +
               $"{CodebookSize} codes, {SamplesPerFrame} samples/frame, {FrameRate:F1}fps, " +
               $"~{BitRate:F2}kbps, {CompressionRatio:F0}:1 compression, {EmbeddingDim}D embeddings";
    }

    /// <summary>
    /// Creates a copy of the configuration.
    /// </summary>
    public NeMoNanoConfig Clone()
    {
        return new NeMoNanoConfig
        {
            Device = this.Device,
            SampleRate = this.SampleRate,
            Architecture = this.Architecture,
            Version = this.Version,
            Metadata = new Dictionary<string, string>(this.Metadata),
            ModelPath = this.ModelPath,
            Channels = this.Channels,
            EmbeddingDim = this.EmbeddingDim,
            FrameRate = this.FrameRate,
            SamplesPerFrame = this.SamplesPerFrame,
            NumCodebooks = this.NumCodebooks,
            CodebookSize = this.CodebookSize,
            FSQLevels = (int[])this.FSQLevels.Clone(),
            BitRate = this.BitRate,
            CompressionRatio = this.CompressionRatio,
            NormalizeAudio = this.NormalizeAudio,
            MaxAmplitude = this.MaxAmplitude
        };
    }

    /// <summary>
    /// Creates a configuration from a variant identifier.
    /// </summary>
    /// <param name="variant">Variant identifier (e.g., "0.6kbps", "1.78kbps", "1.89kbps")</param>
    /// <returns>Configuration for the specified variant</returns>
    /// <exception cref="ArgumentException">Thrown when variant is not recognized</exception>
    public static NeMoNanoConfig FromVariant(string variant)
    {
        return variant.ToLowerInvariant() switch
        {
            "0.6kbps" or "0.6kbps-12.5fps" or "0.6" => NeMoNano0_6Kbps,
            "1.78kbps" or "1.78kbps-12.5fps" or "1.78" => NeMoNano1_78Kbps,
            "1.89kbps" or "1.89kbps-21.5fps" or "1.89" => NeMoNano1_89Kbps,
            _ => throw new ArgumentException($"Unknown NeMo Nano variant: {variant}. " +
                                           $"Valid options: 0.6kbps, 1.78kbps, 1.89kbps")
        };
    }
}
