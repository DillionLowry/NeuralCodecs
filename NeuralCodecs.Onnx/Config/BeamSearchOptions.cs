namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Beam search settings for the ONNX Runtime GenAI models. Beam search keeps
/// <see cref="NumBeams"/> candidate sequences and returns the best. It does not sample, so set
/// <see cref="SamplingOptions.DoSample"/> to false when using it.
/// </summary>
public sealed record BeamSearchOptions
{
    /// <summary>Number of candidate sequences kept at each step. Must be at least 1.</summary>
    public int NumBeams { get; init; } = 4;

    /// <summary>Number of sequences returned, best first. Must be between 1 and <see cref="NumBeams"/>.</summary>
    public int NumReturnSequences { get; init; } = 1;

    /// <summary>Stops when <see cref="NumBeams"/> sequences have ended, instead of at the length limit.</summary>
    public bool EarlyStopping { get; init; } = true;

    /// <summary>
    /// Exponent applied to the sequence length when beams are scored. Above 1 favors longer
    /// sequences and below 1 favors shorter ones.
    /// </summary>
    public float LengthPenalty { get; init; } = 1.0f;

    /// <summary>Checks the values against the sampling setting they are combined with.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range, or beam search is combined with sampling.</exception>
    public void Validate(SamplingOptions sampling)
    {
        ArgumentNullException.ThrowIfNull(sampling);
        OptionChecks.Positive(NumBeams, nameof(NumBeams));
        OptionChecks.InRange(NumReturnSequences, 1, NumBeams, nameof(NumReturnSequences));
        OptionChecks.Finite(LengthPenalty, nameof(LengthPenalty));
        // TopK 1 picks the most likely token, which is what beam search expects. An unset TopK is
        // checked once the model's default has been merged in.
        if (NumBeams > 1 && sampling.DoSample == true && sampling.TopK is not (null or 1))
        {
            throw new ArgumentOutOfRangeException(nameof(NumBeams), NumBeams,
                "Beam search does not sample. Set DoSample to false to use more than one beam.");
        }
    }
}
