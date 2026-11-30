using NeuralCodecs.Core.Exceptions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Settings of a Parakeet CTC export: the audio front end the model was trained with and
/// descriptive metadata. The values match the onnx-community exports.
/// </summary>
public sealed record ParakeetConfig
{
    /// <summary>Parakeet CTC 0.6B (24 encoder layers), the default.</summary>
    public static ParakeetConfig Parakeet06B { get; } = new() { Metadata = ReleasedMetadata("0.6B", encoderLayers: 24) };

    /// <summary>Parakeet CTC 1.1B (42 encoder layers).</summary>
    public static ParakeetConfig Parakeet11B { get; } = new() { Metadata = ReleasedMetadata("1.1B", encoderLayers: 42) };

    /// <summary>
    /// The config.json values of nvidia/parakeet-ctc-0.6b and 1.1b, which differ only in the
    /// number of encoder layers.
    /// </summary>
    private static IReadOnlyDictionary<string, string> ReleasedMetadata(string size, int encoderLayers) =>
        new Dictionary<string, string>
        {
            ["architecture"] = "ParakeetForCTC",
            ["model_type"] = "parakeet_ctc",
            ["model_size"] = size,
            ["vocab_size"] = "1025",
            ["encoder_layers"] = encoderLayers.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ["encoder_dim"] = "1024",
            ["attention_heads"] = "8",
            ["conv_kernel_size"] = "9",
            ["subsampling_factor"] = "8",
            ["intermediate_size"] = "4096",
            ["max_position_embeddings"] = "5000",
            ["num_mel_bins"] = "80",
            ["dtype"] = "bfloat16",
            ["pad_token_id"] = "1024",
            ["unk_token_id"] = "0",
            ["ctc_loss_reduction"] = "mean",
            ["ctc_zero_infinity"] = "true"
        }.AsReadOnly();

    /// <summary>Sample rate of the model input. Other rates are resampled. Default: 16000.</summary>
    public int SampleRate { get; init; } = 16000;

    /// <summary>Number of mel bins (feature_size). Default: 80.</summary>
    public int NumMelBins { get; init; } = 80;

    /// <summary>FFT size of the STFT (n_fft). Default: 512.</summary>
    public int FftSize { get; init; } = 512;

    /// <summary>Hop length of the STFT in samples. Default: 160.</summary>
    public int HopLength { get; init; } = 160;

    /// <summary>Window length of the STFT in samples. Default: 400.</summary>
    public int WinLength { get; init; } = 400;

    /// <summary>Preemphasis coefficient. Default: 0.97.</summary>
    public float Preemphasis { get; init; } = 0.97f;

    /// <summary>Descriptive model metadata, reported by <see cref="ParakeetCTC.GetModelInfo"/>.</summary>
    public IReadOnlyDictionary<string, string> Metadata { get; init; } = new Dictionary<string, string>();

    /// <summary>
    /// Checks that the STFT and mel settings can produce features.
    /// </summary>
    /// <exception cref="ConfigurationException">A setting is out of range.</exception>
    public void Validate()
    {
        if (SampleRate <= 0)
            throw Invalid(nameof(SampleRate), $"SampleRate must be positive, but is {SampleRate}.");
        if (NumMelBins <= 0)
            throw Invalid(nameof(NumMelBins), $"NumMelBins must be positive, but is {NumMelBins}.");
        if (FftSize <= 0)
            throw Invalid(nameof(FftSize), $"FftSize must be positive, but is {FftSize}.");
        if (WinLength <= 0 || WinLength > FftSize)
            throw Invalid(nameof(WinLength), $"WinLength must be between 1 and FftSize ({FftSize}), but is {WinLength}.");
        if (HopLength <= 0)
            throw Invalid(nameof(HopLength), $"HopLength must be positive, but is {HopLength}.");
        if (Preemphasis is < 0f or >= 1f || float.IsNaN(Preemphasis))
            throw Invalid(nameof(Preemphasis), $"Preemphasis must be in [0, 1), but is {Preemphasis}.");
    }

    private static ConfigurationException Invalid(string property, string message) =>
        new($"Parakeet {message}", property);
}
