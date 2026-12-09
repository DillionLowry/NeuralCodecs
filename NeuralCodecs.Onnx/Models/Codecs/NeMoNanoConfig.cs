using NeuralCodecs.Core.Exceptions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Describes a NeMo Nano codec variant. <see cref="NeMoNano"/> picks the variant from the model's
/// codebook count, so a config is only needed for a variant without a preset. The defaults are the
/// 0.6 kbps variant.
/// </summary>
public sealed record NeMoNanoConfig
{
    /// <summary>
    /// Sample rate in Hz. All published variants use 22050.
    /// </summary>
    public int SampleRate { get; init; } = 22050;

    /// <summary>
    /// Code frames per second: 12.5, or about 21.5 for the 1.89 kbps variant.
    /// </summary>
    public float FrameRate { get; init; } = 12.5f;

    /// <summary>
    /// Audio samples per code frame: 1764, or 1024 for the 1.89 kbps variant.
    /// </summary>
    public int SamplesPerFrame { get; init; } = 1764;

    /// <summary>
    /// Number of codebooks: 4 (0.6 kbps), 13 (1.78 kbps) or 8 (1.89 kbps).
    /// </summary>
    public int NumCodebooks { get; init; } = 4;

    /// <summary>
    /// Entries per codebook, the product of <see cref="FSQLevels"/>.
    /// </summary>
    public int CodebookSize { get; init; } = 4032;

    /// <summary>
    /// Finite scalar quantization levels of each codebook.
    /// </summary>
    public int[] FSQLevels { get; init; } = [9, 8, 8, 7];

    /// <summary>
    /// nvidia/nemo-nano-codec-22khz-0.6kbps-12.5fps. Made for fine-tuning with few speakers, not
    /// recommended for general use.
    /// </summary>
    public static NeMoNanoConfig NeMoNano0_6Kbps => new();

    /// <summary>
    /// nvidia/nemo-nano-codec-22khz-1.78kbps-12.5fps, for general use.
    /// </summary>
    public static NeMoNanoConfig NeMoNano1_78Kbps => new()
    {
        NumCodebooks = 13,
        CodebookSize = 2016,
        FSQLevels = [8, 7, 6, 6]
    };

    /// <summary>
    /// nvidia/nemo-nano-codec-22khz-1.89kbps-21.5fps, used by Magpie TTS.
    /// </summary>
    public static NeMoNanoConfig NeMoNano1_89Kbps => new()
    {
        FrameRate = 21.533203125f,
        SamplesPerFrame = 1024,
        NumCodebooks = 8,
        CodebookSize = 2016,
        FSQLevels = [8, 7, 6, 6]
    };

    /// <summary>
    /// Checks the settings the codec uses. <see cref="NeMoNano"/> calls this for a config passed to
    /// its constructor.
    /// </summary>
    /// <exception cref="ConfigurationException">A setting is out of range.</exception>
    public void Validate()
    {
        if (SampleRate <= 0)
            throw new ConfigurationException($"NeMo Nano SampleRate must be positive, but is {SampleRate}.", nameof(SampleRate));
        if (SamplesPerFrame <= 0)
        {
            throw new ConfigurationException(
                $"NeMo Nano SamplesPerFrame must be positive, but is {SamplesPerFrame}.", nameof(SamplesPerFrame));
        }

        if (NumCodebooks <= 0)
        {
            throw new ConfigurationException(
                $"NeMo Nano NumCodebooks must be positive, but is {NumCodebooks}.", nameof(NumCodebooks));
        }

        if (CodebookSize <= 0)
        {
            throw new ConfigurationException(
                $"NeMo Nano CodebookSize must be positive, but is {CodebookSize}.", nameof(CodebookSize));
        }

        if (!(FrameRate > 0) || !float.IsFinite(FrameRate))
            throw new ConfigurationException($"NeMo Nano FrameRate must be positive, but is {FrameRate}.", nameof(FrameRate));
    }

    /// <summary>
    /// Returns the preset for a variant name: "0.6kbps", "1.78kbps" or "1.89kbps", with or without
    /// the frame rate suffix.
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="variant"/> is not a known variant.</exception>
    public static NeMoNanoConfig FromVariant(string variant) =>
        variant.ToLowerInvariant() switch
        {
            "0.6kbps" or "0.6kbps-12.5fps" or "0.6" => NeMoNano0_6Kbps,
            "1.78kbps" or "1.78kbps-12.5fps" or "1.78" => NeMoNano1_78Kbps,
            "1.89kbps" or "1.89kbps-21.5fps" or "1.89" => NeMoNano1_89Kbps,
            _ => throw new ArgumentException(
                $"Unknown NeMo Nano variant: {variant}. Valid options: 0.6kbps, 1.78kbps, 1.89kbps.", nameof(variant))
        };
}