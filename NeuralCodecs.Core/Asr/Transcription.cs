namespace NeuralCodecs.Core.Asr;

/// <summary>
/// One decoded subword token with its position in the audio.
/// </summary>
/// <param name="TokenId">Vocabulary id</param>
/// <param name="Text">Token text with the SentencePiece word marker removed</param>
/// <param name="StartsWord">Whether the token begins a new word</param>
/// <param name="Start">Start time in seconds</param>
/// <param name="End">End time in seconds</param>
/// <param name="Confidence">
/// Mean frame probability, 0 to 1. Null unless confidence scores were requested
/// </param>
public sealed record TranscribedToken(int TokenId, string Text, bool StartsWord, double Start, double End, float? Confidence);

/// <summary>
/// One decoded word with its position in the audio.
/// </summary>
/// <param name="Text">Word text</param>
/// <param name="Start">Start time in seconds</param>
/// <param name="End">End time in seconds</param>
/// <param name="Confidence">
/// Mean token confidence, 0 to 1. Null unless confidence scores were requested
/// </param>
public sealed record TranscribedWord(string Text, double Start, double End, float? Confidence);

/// <summary>
/// A candidate transcription from beam search.
/// </summary>
/// <param name="Text">Hypothesis text.</param>
/// <param name="LogProbability">Log probability of the hypothesis, after any length normalization.</param>
public sealed record TranscriptionHypothesis(string Text, double LogProbability);

/// <summary>
/// A detailed transcription: the text and the optional confidence, timing, alignment and
/// alternative hypotheses the recognizer was asked for.
/// </summary>
public sealed record Transcription
{
    /// <summary>
    /// Transcribed text. Words below the recognizer's confidence threshold are removed.
    /// </summary>
    public required string Text { get; init; }

    /// <summary>
    /// Duration of the transcribed audio in seconds.
    /// </summary>
    public double Duration { get; init; }

    /// <summary>
    /// Mean token confidence of the transcription, from 0 to 1. Null unless confidence scores were requested.
    /// </summary>
    public float? Confidence { get; init; }

    /// <summary>
    /// Words with start and end times. Null unless timestamps were requested.
    /// </summary>
    public IReadOnlyList<TranscribedWord>? Words { get; init; }

    /// <summary>
    /// Subword tokens with start and end times. Null unless timestamps were requested.
    /// </summary>
    public IReadOnlyList<TranscribedToken>? Tokens { get; init; }

    /// <summary>
    /// Frame-level CTC alignment of the best hypothesis: one vocabulary id per output frame, with
    /// the blank id between emissions. Null unless alignments were requested.
    /// </summary>
    public IReadOnlyList<int>? Alignment { get; init; }

    /// <summary>
    /// Seconds of audio per output frame of <see cref="Alignment"/>.
    /// </summary>
    public double FrameDuration { get; init; }

    /// <summary>
    /// Best hypotheses, best first. Greedy decoding returns only the best hypothesis.
    /// </summary>
    public IReadOnlyList<TranscriptionHypothesis> Alternatives { get; init; } = [];

    /// <summary>
    /// Returns <see cref="Text"/>.
    /// </summary>
    public override string ToString() => Text;
}