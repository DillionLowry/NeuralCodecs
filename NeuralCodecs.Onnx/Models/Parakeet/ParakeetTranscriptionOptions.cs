using NeuralCodecs.Core.Asr;
using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>CTC decoding strategy of Parakeet.</summary>
public enum ParakeetDecodingStrategy
{
    /// <summary>Best path: the most likely id per frame.</summary>
    Greedy,

    /// <summary>CTC prefix beam search, with <see cref="ParakeetTranscriptionOptions.BeamWidth"/> prefixes.</summary>
    BeamSearch
}

/// <summary>Side on which shorter items of a batch are padded.</summary>
public enum ParakeetPaddingSide
{
    /// <summary>Padding after the audio.</summary>
    Right,

    /// <summary>Padding before the audio.</summary>
    Left
}

/// <summary>
/// Per-call Parakeet settings: decoding, the details of the result, windowing of long audio and
/// batching. A null value uses the defaults of the model, shown in <see
/// cref="ParakeetCTC.DefaultOptions"/>.
/// </summary>
public sealed record ParakeetTranscriptionOptions
{
    /// <summary>Decoding strategy. Default: <see cref="ParakeetDecodingStrategy.Greedy"/>.</summary>
    public ParakeetDecodingStrategy? Strategy { get; init; }

    /// <summary>Number of prefixes kept per frame by beam search. Ignored by greedy decoding. Default: 1.</summary>
    public int? BeamWidth { get; init; }

    /// <summary>
    /// Length normalization exponent for beam search. Each final hypothesis score is the CTC log
    /// probability divided by <c>max(1, tokens)^LengthPenalty</c>. Zero ranks by raw log
    /// probability, which is the standard for CTC. Default: 0.
    /// </summary>
    public float? LengthPenalty { get; init; }

    /// <summary>
    /// Maximum number of hypotheses in <see cref="Transcription.Alternatives"/>, best first. Beam
    /// search returns up to <see cref="BeamWidth"/>, greedy decoding returns one. Default: 1.
    /// </summary>
    public int? MaxAlternatives { get; init; }

    /// <summary>
    /// Words whose mean token confidence is below this value are removed from the transcription.
    /// Zero keeps every word. Default: 0.
    /// </summary>
    public float? ConfidenceThreshold { get; init; }

    /// <summary>
    /// Whether the detailed result includes the frame-level CTC alignment of the best hypothesis.
    /// Default: false.
    /// </summary>
    public bool? PreserveAlignments { get; init; }

    /// <summary>
    /// Whether the detailed result includes words and tokens with start and end times. Default: false.
    /// </summary>
    public bool? ReturnTimestamps { get; init; }

    /// <summary>
    /// Whether the detailed result includes confidence scores: one for the transcription and, with
    /// <see cref="ReturnTimestamps"/>, one per word and token. A token's confidence is its mean
    /// frame probability. Default: false.
    /// </summary>
    public bool? ReturnConfidenceScores { get; init; }

    /// <summary>
    /// Longest audio, in seconds, that runs through the encoder in one pass. Longer audio is
    /// encoded in overlapping windows of this length. Only the middle of each window is kept, and
    /// the kept encoder frames are decoded as one utterance, so words are not cut at window
    /// boundaries. Encoder memory grows with the square of the window length: on the 0.6B export a
    /// 390 s window needs about 9 GB more than a 60 s one. Zero runs the whole audio in one pass.
    /// Default: 60.
    /// </summary>
    public float? MaxDuration { get; init; }

    /// <summary>
    /// Audio, in seconds, that each window shares with its neighbor on each side and that is
    /// encoded for context but not decoded from that window. Less than half of <see
    /// cref="MaxDuration"/>. Default: null, which uses 5 s, or a sixth of <see cref="MaxDuration"/>
    /// when that is smaller.
    /// </summary>
    public float? OverlapDuration { get; init; }

    /// <summary>
    /// Shortest audio, in seconds, that can be transcribed. Shorter non-empty audio throws <see
    /// cref="ArgumentException"/>. Default: 0.1.
    /// </summary>
    public float? MinDuration { get; init; }

    /// <summary>
    /// Number of audio files, or windows of long audio, run through the model together. Batch file
    /// transcription groups items of similar length, and shorter items are padded to the longest in
    /// their batch. Padding is visible to the encoder (see <see cref="PaddingValue"/>), so batching
    /// trades a little accuracy on the shorter items for throughput. Default: 1.
    /// </summary>
    public int? BatchSize { get; init; }

    /// <summary>Side on which shorter items of a batch are padded. Default: <see cref="ParakeetPaddingSide.Right"/>.</summary>
    public ParakeetPaddingSide? PaddingSide { get; init; }

    /// <summary>
    /// Feature value written into padded frames of a batch. The features are normalized per
    /// utterance, so 0 is the mean. The ONNX export returns NaN when padded frames are masked out,
    /// so they stay visible to the encoder, and a batched transcription can differ slightly from an
    /// unbatched one. Default: 0.
    /// </summary>
    public float? PaddingValue { get; init; }

    /// <summary>The defaults of every Parakeet model.</summary>
    internal static ParakeetTranscriptionOptions ModelDefaults { get; } = new()
    {
        Strategy = ParakeetDecodingStrategy.Greedy,
        BeamWidth = 1,
        LengthPenalty = 0f,
        MaxAlternatives = 1,
        ConfidenceThreshold = 0f,
        PreserveAlignments = false,
        ReturnTimestamps = false,
        ReturnConfidenceScores = false,
        MaxDuration = 60f,
        MinDuration = 0.1f,
        BatchSize = 1,
        PaddingSide = ParakeetPaddingSide.Right,
        PaddingValue = 0f
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal ParakeetTranscriptionOptions WithDefaults(ParakeetTranscriptionOptions defaults) => new()
    {
        Strategy = Strategy ?? defaults.Strategy,
        BeamWidth = BeamWidth ?? defaults.BeamWidth,
        LengthPenalty = LengthPenalty ?? defaults.LengthPenalty,
        MaxAlternatives = MaxAlternatives ?? defaults.MaxAlternatives,
        ConfidenceThreshold = ConfidenceThreshold ?? defaults.ConfidenceThreshold,
        PreserveAlignments = PreserveAlignments ?? defaults.PreserveAlignments,
        ReturnTimestamps = ReturnTimestamps ?? defaults.ReturnTimestamps,
        ReturnConfidenceScores = ReturnConfidenceScores ?? defaults.ReturnConfidenceScores,
        MaxDuration = MaxDuration ?? defaults.MaxDuration,
        OverlapDuration = OverlapDuration ?? defaults.OverlapDuration,
        MinDuration = MinDuration ?? defaults.MinDuration,
        BatchSize = BatchSize ?? defaults.BatchSize,
        PaddingSide = PaddingSide ?? defaults.PaddingSide,
        PaddingValue = PaddingValue ?? defaults.PaddingValue
    };

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    public void Validate()
    {
        if (Strategy is { } strategy && !Enum.IsDefined(strategy))
            throw new ArgumentOutOfRangeException(nameof(Strategy), strategy, "Strategy is not a defined value.");
        if (BeamWidth is { } width)
            OptionChecks.Positive(width, nameof(BeamWidth));
        if (LengthPenalty is { } penalty)
            OptionChecks.Finite(penalty, nameof(LengthPenalty));
        if (MaxAlternatives is { } alternatives)
            OptionChecks.Positive(alternatives, nameof(MaxAlternatives));
        if (ConfidenceThreshold is { } threshold)
            OptionChecks.InRange(threshold, 0, 1, nameof(ConfidenceThreshold));
        if (MinDuration is { } min)
            OptionChecks.NonNegative(min, nameof(MinDuration));
        if (MaxDuration is { } max)
            OptionChecks.NonNegative(max, nameof(MaxDuration));
        if (OverlapDuration is { } overlap)
        {
            OptionChecks.NonNegative(overlap, nameof(OverlapDuration));
            if (MaxDuration is > 0f && overlap * 2 >= MaxDuration)
                throw new ArgumentOutOfRangeException(nameof(OverlapDuration), overlap,
                    $"OverlapDuration must be less than half of MaxDuration ({MaxDuration}).");
        }
        if (BatchSize is { } batch)
            OptionChecks.Positive(batch, nameof(BatchSize));
        if (PaddingSide is { } side && !Enum.IsDefined(side))
            throw new ArgumentOutOfRangeException(nameof(PaddingSide), side, "PaddingSide is not a defined value.");
        if (PaddingValue is { } padding)
            OptionChecks.Finite(padding, nameof(PaddingValue));
    }

    /// <summary>Greedy decoding with a batch size of one.</summary>
    public static ParakeetTranscriptionOptions Fast => new()
    {
        Strategy = ParakeetDecodingStrategy.Greedy,
        BeamWidth = 1,
        BatchSize = 1
    };

    /// <summary>Beam search over 5 prefixes, with timestamps, confidence scores and 5 alternatives.</summary>
    public static ParakeetTranscriptionOptions HighAccuracy => new()
    {
        Strategy = ParakeetDecodingStrategy.BeamSearch,
        BeamWidth = 5,
        MaxAlternatives = 5,
        ReturnConfidenceScores = true,
        ReturnTimestamps = true
    };
}
