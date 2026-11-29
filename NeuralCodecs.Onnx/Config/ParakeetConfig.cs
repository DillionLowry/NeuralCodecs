using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Configuration class for Parakeet CTC automatic speech recognition models.
/// </summary>
public class ParakeetConfig : IModelConfig
{
    /// <summary>
    /// Device the encoder runs on when the model's runtime options set none. Default: CUDA, which
    /// falls back to CPU.
    /// </summary>
    public DeviceConfiguration Device { get; set; } = DeviceConfiguration.CUDA();

    /// <inheritdoc/>
    /// <remarks>Parakeet models require 16kHz audio input.</remarks>
    public int SampleRate { get; set; } = 16000;

    /// <inheritdoc/>
    public string Architecture { get; set; } = "FastConformer-CTC";

    /// <inheritdoc/>
    public string Version { get; set; } = "1.0.0";

    /// <inheritdoc/>
    public IDictionary<string, string> Metadata { get; set; } = new Dictionary<string, string>();

    /// <inheritdoc/>
    public string? ModelPath { get; set; }

    /// <summary>
    /// Available model sizes for Parakeet CTC.
    /// </summary>
    public static class ModelSizes
    {
        /// <summary>The 0.6B parameter model.</summary>
        public const string Small_0_6B = "parakeet-ctc-0.6b";
        /// <summary>The 1.1B parameter model.</summary>
        public const string Large_1_1B = "parakeet-ctc-1.1b";

        /// <summary>Every model size.</summary>
        public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>([Small_0_6B, Large_1_1B]);
    }

    /// <summary>
    /// Supported languages (currently English only).
    /// </summary>
    public static class Languages
    {
        public const string English = "en";

        public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>([English]);
    }

    /// <summary>
    /// Audio preprocessing configuration matching the actual Parakeet model specs.
    /// </summary>
    public class AudioPreprocessConfig
    {
        /// <summary>
        /// Sample rate for input audio. Must be 16000 for Parakeet models.
        /// </summary>
        public int SampleRate { get; set; } = 16000;

        /// <summary>
        /// Number of mel-spectrogram features. Default: 80 (feature_size from config).
        /// </summary>
        public int NumMelBins { get; set; } = 80;

        /// <summary>
        /// FFT size for spectrogram computation. Default: 512 (n_fft from config).
        /// </summary>
        public int FFTSize { get; set; } = 512;

        /// <summary>
        /// Hop length for STFT. Default: 160 samples (hop_length from config).
        /// </summary>
        public int HopLength { get; set; } = 160;

        /// <summary>
        /// Window length for STFT. Default: 400 samples (win_length from config).
        /// </summary>
        public int WinLength { get; set; } = 400;

        /// <summary>
        /// Preemphasis coefficient. Default: 0.97 (from config).
        /// </summary>
        public float Preemphasis { get; set; } = 0.97f;

        /// <summary>
        /// Side on which shorter feature sequences are padded when several files share a batch (
        /// <see cref="InferenceOptions.BatchSize"/> above 1): "right" or "left". Default: "right".
        /// </summary>
        public string PaddingSide { get; set; } = "right";

        /// <summary>
        /// Feature value written into padded frames of a batch. The features are normalized per
        /// utterance, so 0 is the mean. The ONNX export returns NaN when padded frames are masked
        /// out, so they stay visible to the encoder, and a batched transcription can differ
        /// slightly from an unbatched one. Default: 0.0.
        /// </summary>
        public float PaddingValue { get; set; } = 0.0f;

        /// <summary>
        /// Longest audio, in seconds, that runs through the encoder in one pass. Longer audio is
        /// encoded in overlapping windows of this length. Only the middle of each window is kept,
        /// and the kept encoder frames are decoded as one utterance, so words are not cut at
        /// window boundaries. Encoder memory grows with the square of the window length: on the
        /// 0.6B export a 390 s window needs about 9 GB more than a 60 s one. Null or zero runs the
        /// whole audio in one pass. Default: 60.
        /// </summary>
        public float? MaxDuration { get; set; } = 60f;

        /// <summary>
        /// Audio, in seconds, that each window shares with its neighbor on each side and that is
        /// encoded for context but not decoded from that window. Less than half of <see
        /// cref="MaxDuration"/>. Null uses 5 s, or a sixth of <see cref="MaxDuration"/> when that
        /// is smaller. Default: null.
        /// </summary>
        public float? OverlapDuration { get; set; }

        /// <summary>
        /// Shortest audio, in seconds, that can be transcribed. Shorter non-empty audio throws <see
        /// cref="ArgumentException"/>. Default: 0.1.
        /// </summary>
        public float MinDuration { get; set; } = 0.1f;

        /// <summary>
        /// Checks that the STFT and mel settings can produce features.
        /// </summary>
        /// <exception cref="ArgumentException">A setting is out of range.</exception>
        public void Validate()
        {
            if (SampleRate <= 0)
                throw new ArgumentException($"SampleRate must be positive, but is {SampleRate}.");
            if (NumMelBins <= 0)
                throw new ArgumentException($"NumMelBins must be positive, but is {NumMelBins}.");
            if (FFTSize <= 0)
                throw new ArgumentException($"FFTSize must be positive, but is {FFTSize}.");
            if (WinLength <= 0 || WinLength > FFTSize)
                throw new ArgumentException($"WinLength must be between 1 and FFTSize ({FFTSize}), but is {WinLength}.");
            if (HopLength <= 0)
                throw new ArgumentException($"HopLength must be positive, but is {HopLength}.");
            if (Preemphasis is < 0f or >= 1f || float.IsNaN(Preemphasis))
                throw new ArgumentException($"Preemphasis must be in [0, 1), but is {Preemphasis}.");
            if (MinDuration < 0f || float.IsNaN(MinDuration))
                throw new ArgumentException($"MinDuration must not be negative, but is {MinDuration}.");
            if (MaxDuration is < 0f || (MaxDuration is { } max && float.IsNaN(max)))
                throw new ArgumentException($"MaxDuration must not be negative, but is {MaxDuration}.");
            if (OverlapDuration is { } overlap &&
                (!(overlap >= 0f) || (MaxDuration is > 0f && overlap * 2 >= MaxDuration)))
                throw new ArgumentException(
                    $"OverlapDuration must be at least 0 and less than half of MaxDuration ({MaxDuration}), but is {overlap}.");
            if (PaddingSide is not ("right" or "left"))
                throw new ArgumentException($"PaddingSide must be 'right' or 'left', but is '{PaddingSide}'.");
        }
    }

    /// <summary>
    /// Decoding configuration for CTC inference.
    /// </summary>
    public class DecodingConfig
    {
        /// <summary>
        /// Decoding strategy. Options: "greedy", "beam_search". Default: "greedy".
        /// </summary>
        public string Strategy { get; set; } = "greedy";

        /// <summary>
        /// Number of prefixes kept per frame by beam search. Ignored by greedy decoding. Default: 1.
        /// </summary>
        public int BeamWidth { get; set; } = 1;

        /// <summary>
        /// Length normalization exponent for beam search. Each final hypothesis score is the CTC
        /// log probability divided by <c>max(1, tokens)^LengthPenalty</c>. Zero ranks by raw log
        /// probability, which is the standard for CTC. Default: 0.0.
        /// </summary>
        public float LengthPenalty { get; set; } = 0.0f;

        /// <summary>
        /// Whether the detailed result includes the frame-level CTC alignment of the best
        /// hypothesis. Default: false.
        /// </summary>
        public bool PreserveAlignments { get; set; } = false;

        /// <summary>
        /// Words whose mean token confidence is below this value are removed from the
        /// transcription. Zero keeps every word. Default: 0.0.
        /// </summary>
        public float ConfidenceThreshold { get; set; } = 0.0f;

        /// <summary>
        /// Maximum number of hypotheses in the detailed result's <c>Alternatives</c>, best first.
        /// Beam search returns up to <see cref="BeamWidth"/>, greedy decoding returns one. Default: 1.
        /// </summary>
        public int MaxAlternatives { get; set; } = 1;
    }

    /// <summary>
    /// Inference configuration options.
    /// </summary>
    public class InferenceOptions
    {
        /// <summary>
        /// Number of audio files, or windows of long audio, run through the model together by
        /// <c>TranscribeFiles</c> and <c>TranscribeDetailed</c>. <c>TranscribeFiles</c> groups
        /// items of similar length, and shorter items are padded to the longest in their batch.
        /// Padding is visible to the encoder (see <see
        /// cref="AudioPreprocessConfig.PaddingValue"/>), so batching trades a little accuracy on
        /// the shorter items for throughput. Default: 1.
        /// </summary>
        public int BatchSize { get; set; } = 1;

        /// <summary>
        /// Audio preprocessing configuration.
        /// </summary>
        public AudioPreprocessConfig AudioPreprocessing { get; set; } = new AudioPreprocessConfig();

        /// <summary>
        /// CTC decoding configuration.
        /// </summary>
        public DecodingConfig Decoding { get; set; } = new DecodingConfig();

        /// <summary>
        /// Whether the detailed result includes words and tokens with start and end times. Default: false.
        /// </summary>
        public bool ReturnTimestamps { get; set; } = false;

        /// <summary>
        /// Whether the detailed result includes confidence scores: one for the transcription and,
        /// with <see cref="ReturnTimestamps"/>, one per word and token. A token's confidence is its
        /// mean frame probability. Default: false.
        /// </summary>
        public bool ReturnConfidenceScores { get; set; } = false;

        /// <summary>
        /// Language for transcription. Currently only English is supported.
        /// </summary>
        public string Language { get; set; } = Languages.English;

        /// <summary>
        /// Uses the default decoding and batch settings.
        /// </summary>
        public static InferenceOptions Default => new InferenceOptions();

        /// <summary>
        /// Uses greedy decoding and a batch size of one.
        /// </summary>
        public static InferenceOptions Fast => new InferenceOptions
        {
            Decoding = new DecodingConfig
            {
                Strategy = "greedy",
                BeamWidth = 1
            },
            BatchSize = 1
        };

        /// <summary>
        /// Uses beam search and returns confidence scores.
        /// </summary>
        public static InferenceOptions HighAccuracy => new InferenceOptions
        {
            Decoding = new DecodingConfig
            {
                Strategy = "beam_search",
                BeamWidth = 5,
                MaxAlternatives = 5
            },
            ReturnConfidenceScores = true,
            ReturnTimestamps = true
        };
    }

    /// <summary>
    /// Model-specific configurations for different Parakeet variants based on actual config files.
    /// </summary>
    public static class ModelConfigs
    {
        /// <summary>
        /// Configuration for Parakeet CTC 0.6B model (ONNX format). Specifications based on the
        /// ONNX model config.
        /// </summary>
        public static ParakeetConfig Parakeet_CTC_0_6B_ONNX => new ParakeetConfig
        {
            Architecture = "ParakeetForCTC",
            ModelPath = "onnx-community/parakeet-ctc-0.6b-ONNX",
            Metadata = new Dictionary<string, string>
            {
                ["model_type"] = "parakeet_ctc",
                ["vocab_size"] = "1025",
                ["encoder_layers"] = "24",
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
            }
        };

        /// <summary>
        /// Configuration for the Parakeet CTC 0.6B model, the default. Same values as
        /// <see cref="Parakeet_CTC_0_6B_ONNX"/>.
        /// </summary>
        public static ParakeetConfig Parakeet_CTC_0_6B => Parakeet_CTC_0_6B_ONNX;

        /// <summary>
        /// Configuration for the Parakeet CTC 1.1B model, which uses 42 encoder layers.
        /// </summary>
        public static ParakeetConfig Parakeet_CTC_1_1B => new ParakeetConfig
        {
            Architecture = "ParakeetForCTC",
            Metadata = new Dictionary<string, string>
            {
                ["model_type"] = "parakeet_ctc",
                ["model_size"] = "1.1B",
                ["vocab_size"] = "1025",
                ["encoder_layers"] = "42",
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
            }
        };
    }
}