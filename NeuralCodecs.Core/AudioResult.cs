namespace NeuralCodecs.Core;

/// <summary>
/// Mono PCM audio and the rate it was sampled at.
/// </summary>
/// <param name="Samples">Mono samples, nominally in [-1, 1].</param>
/// <param name="SampleRate">Samples per second.</param>
public readonly record struct AudioResult(ReadOnlyMemory<float> Samples, int SampleRate)
{
    /// <summary>
    /// True when generation stopped at a length limit, such as a maximum token or frame count,
    /// before the model ended the speech. The audio is then likely cut off.
    /// </summary>
    /// <remarks>
    /// Only models with a generation length limit set it. For split text, it is true if any part
    /// reached its limit. In a stream, it is set on the last result of the generation that reached
    /// the limit, which can be empty when no audio was left to return.
    /// </remarks>
    public bool ReachedLengthLimit { get; init; }

    /// <summary>
    /// Playback length of <see cref="Samples"/>.
    /// </summary>
    public TimeSpan Duration => SampleRate > 0
        ? TimeSpan.FromSeconds(Samples.Length / (double)SampleRate)
        : TimeSpan.Zero;

    /// <summary>
    /// Returns true when there are no samples.
    /// </summary>
    public bool IsEmpty => Samples.IsEmpty;

    /// <summary>
    /// Copies the samples into a new array.
    /// </summary>
    public float[] ToArray() => Samples.ToArray();
}