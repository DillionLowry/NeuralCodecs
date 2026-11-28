namespace NeuralCodecs.Core;

/// <summary>Mono PCM audio and the rate it was sampled at.</summary>
/// <param name="Samples">Mono samples, nominally in [-1, 1].</param>
/// <param name="SampleRate">Samples per second.</param>
public readonly record struct AudioResult(ReadOnlyMemory<float> Samples, int SampleRate)
{
    /// <summary>Playback length of <see cref="Samples"/>.</summary>
    public TimeSpan Duration => SampleRate > 0
        ? TimeSpan.FromSeconds(Samples.Length / (double)SampleRate)
        : TimeSpan.Zero;

    /// <summary>Returns true when there are no samples.</summary>
    public bool IsEmpty => Samples.IsEmpty;

    /// <summary>Copies the samples into a new array.</summary>
    public float[] ToArray() => Samples.ToArray();
}
