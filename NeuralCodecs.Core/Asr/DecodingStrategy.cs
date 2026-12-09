namespace NeuralCodecs.Core.Asr;

/// <summary>
/// Search used to turn model output into a transcription.
/// </summary>
public enum DecodingStrategy
{
    /// <summary>
    /// Best path: the most likely token at each step.
    /// </summary>
    Greedy,

    /// <summary>
    /// Beam search, which keeps several candidate hypotheses at each step.
    /// </summary>
    BeamSearch
}