using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration for the NeMo Nano neural audio codec.
/// NeMo Nano is a lightweight codec operating at 22.05kHz with approximately 0.6kbps bitrate.
/// </summary>
public class NeMoNanoConfig : IModelConfig
{
    /// <summary>
    /// Gets or sets the device configuration for model execution.
    /// </summary>
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CPU;

    /// <summary>
    /// Gets or sets the sample rate for audio processing.
    /// Default is 22050 Hz as specified by the NeMo Nano model.
    /// </summary>
    public int SampleRate { get; set; } = 22050;

    /// <summary>
    /// Gets or sets the architecture name of the model.
    /// </summary>
    public string Architecture { get; set; } = "NeMo Nano";

    /// <summary>
    /// Gets or sets the version identifier of the model.
    /// </summary>
    public string Version { get; set; } = "1.0";

    /// <summary>
    /// Gets or sets additional metadata associated with the model.
    /// </summary>
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>
    {
        { "framework", "NeMo" },
        { "model_type", "audio_codec" },
        { "source", "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps" }
    };

    /// <summary>
    /// Gets or sets the default model path.
    /// </summary>
    public string? ModelPath { get; set; } = "nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps";

    /// <summary>
    /// Gets or sets the number of audio channels.
    /// NeMo Nano expects mono audio (1 channel).
    /// </summary>
    public int Channels { get; set; } = 1;

    /// <summary>
    /// Gets or sets the embedding dimension of the encoder output.
    /// NeMo Nano uses 16-dimensional embeddings.
    /// </summary>
    public int EmbeddingDim { get; set; } = 16;

    /// <summary>
    /// Gets or sets the frame rate of the encoded representation.
    /// NeMo Nano operates at approximately 12.5 frames per second.
    /// </summary>
    public double FrameRate { get; set; } = 12.5;

    /// <summary>
    /// Gets or sets the approximate bitrate of the codec in kbps.
    /// NeMo Nano targets approximately 0.6 kbps.
    /// </summary>
    public double BitRate { get; set; } = 0.6;

    /// <summary>
    /// Gets or sets the compression ratio.
    /// NeMo Nano achieves approximately 1837:1 compression.
    /// </summary>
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
    /// Creates a default configuration for NeMo Nano codec.
    /// </summary>
    public NeMoNanoConfig()
    {
    }

    /// <summary>
    /// Creates a configuration with custom sample rate.
    /// </summary>
    /// <param name="sampleRate">Target sample rate (default: 22050)</param>
    public NeMoNanoConfig(int sampleRate)
    {
        SampleRate = sampleRate;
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
        return $"NeMo Nano Config: {SampleRate}Hz, {Channels}ch, {EmbeddingDim}D embeddings, " +
               $"{FrameRate:F1}fps, ~{BitRate:F1}kbps, {CompressionRatio:F0}:1 compression";
    }

    /// <summary>
    /// Creates a copy of the configuration.
    /// </summary>
    public NeMoNanoConfig Clone()
    {
        return new NeMoNanoConfig
        {
            SampleRate = this.SampleRate,
            Channels = this.Channels,
            EmbeddingDim = this.EmbeddingDim,
            FrameRate = this.FrameRate,
            BitRate = this.BitRate,
            CompressionRatio = this.CompressionRatio,
            NormalizeAudio = this.NormalizeAudio,
            MaxAmplitude = this.MaxAmplitude
        };
    }
}
