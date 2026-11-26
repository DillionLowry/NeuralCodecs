namespace NeuralCodecs.Onnx.Models.Parakeet;

/// <summary>
/// One decoded subword token with its position in the audio.
/// </summary>
/// <param name="TokenId">Vocabulary id.</param>
/// <param name="Text">Token text with the SentencePiece word marker removed.</param>
/// <param name="StartsWord">Whether the token begins a new word.</param>
/// <param name="Start">Start time in seconds.</param>
/// <param name="End">End time in seconds.</param>
/// <param name="Confidence">
/// Mean frame probability of the token, from 0 to 1. Null unless <see
/// cref="Config.ParakeetConfig.InferenceOptions.ReturnConfidenceScores"/> is set.
/// </param>
public sealed record TranscribedToken(int TokenId, string Text, bool StartsWord, double Start, double End, float? Confidence);

/// <summary>
/// One decoded word with its position in the audio.
/// </summary>
/// <param name="Text">Word text.</param>
/// <param name="Start">Start time in seconds.</param>
/// <param name="End">End time in seconds.</param>
/// <param name="Confidence">
/// Mean confidence of the word's tokens, from 0 to 1. Null unless <see
/// cref="Config.ParakeetConfig.InferenceOptions.ReturnConfidenceScores"/> is set.
/// </param>
public sealed record TranscribedWord(string Text, double Start, double End, float? Confidence);

/// <summary>
/// A candidate transcription from beam search.
/// </summary>
/// <param name="Text">Hypothesis text.</param>
/// <param name="LogProbability">CTC log probability of the hypothesis, after any length normalization.</param>
public sealed record TranscriptionHypothesis(string Text, double LogProbability);

/// <summary>
/// Contains the text and the optional confidence, timing, alignment, and alternative hypotheses
/// selected by <see cref="Config.ParakeetConfig.InferenceOptions"/>.
/// </summary>
public sealed record ParakeetTranscription
{
    /// <summary>
    /// Transcribed text. Words below <see
    /// cref="Config.ParakeetConfig.DecodingConfig.ConfidenceThreshold"/> are removed.
    /// </summary>
    public required string Text { get; init; }

    /// <summary>
    /// Duration of the transcribed audio in seconds.
    /// </summary>
    public double Duration { get; init; }

    /// <summary>
    /// Mean token confidence of the transcription, from 0 to 1. Null unless <see
    /// cref="Config.ParakeetConfig.InferenceOptions.ReturnConfidenceScores"/> is set.
    /// </summary>
    public float? Confidence { get; init; }

    /// <summary>
    /// Words with start and end times. Null unless <see
    /// cref="Config.ParakeetConfig.InferenceOptions.ReturnTimestamps"/> is set.
    /// </summary>
    public IReadOnlyList<TranscribedWord>? Words { get; init; }

    /// <summary>
    /// Subword tokens with start and end times. Null unless <see
    /// cref="Config.ParakeetConfig.InferenceOptions.ReturnTimestamps"/> is set.
    /// </summary>
    public IReadOnlyList<TranscribedToken>? Tokens { get; init; }

    /// <summary>
    /// Frame-level CTC alignment of the best hypothesis: one vocabulary id per output frame, with
    /// the blank id between emissions. Null unless <see
    /// cref="Config.ParakeetConfig.DecodingConfig.PreserveAlignments"/> is set.
    /// </summary>
    public IReadOnlyList<int>? Alignment { get; init; }

    /// <summary>
    /// Seconds of audio per output frame of <see cref="Alignment"/>.
    /// </summary>
    public double FrameDuration { get; init; }

    /// <summary>
    /// Best hypotheses, best first, up to <see
    /// cref="Config.ParakeetConfig.DecodingConfig.MaxAlternatives"/>. Greedy decoding and audio
    /// split by <see cref="Config.ParakeetConfig.AudioPreprocessConfig.MaxDuration"/> return only
    /// the best hypothesis.
    /// </summary>
    public IReadOnlyList<TranscriptionHypothesis> Alternatives { get; init; } = [];
}