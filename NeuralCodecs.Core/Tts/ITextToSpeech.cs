namespace NeuralCodecs.Core.Tts;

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

/// <summary>
/// The text-to-speech contract shared by every model. Calls without options use the model's defaults,
/// including its default voice.
/// </summary>
/// <remarks>
/// <para>
/// A model whose voice has no sensible default, such as a voice-cloning model that needs reference
/// audio, throws <see cref="InvalidOperationException"/> from these overloads. Pass the voice through
/// <see cref="ITextToSpeech{TOptions}"/> instead. Implementations are not thread-safe unless they say so.
/// </para>
/// <para>
/// Every synthesis method checks its arguments when it is called, including the streaming methods,
/// which do not wait for the first <c>MoveNextAsync</c>: null text throws <see cref="ArgumentNullException"/>,
/// empty or whitespace-only text throws <see cref="ArgumentException"/>, invalid options throw
/// <see cref="ArgumentOutOfRangeException"/>, and a disposed model throws <see cref="ObjectDisposedException"/>.
/// </para>
/// </remarks>
public interface ITextToSpeech : IDisposable
{
    /// <summary>Sample rate of the audio this model produces.</summary>
    int SampleRate { get; }

    /// <summary>Synthesizes the whole text and returns it as one result.</summary>
    AudioResult Synthesize(string text, CancellationToken cancellationToken = default);

    /// <summary>
    /// Yields audio as it is produced. Models with native streaming yield frames as they are decoded,
    /// and the others yield one result per sentence group. Concatenating the results gives the full audio.
    /// </summary>
    IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, CancellationToken cancellationToken = default);
}

/// <summary>
/// The text-to-speech contract with the model's own options type, which carries its voice and any
/// sampling or decoding settings.
/// </summary>
/// <typeparam name="TOptions">The model's options type. A null value uses the model's defaults.</typeparam>
public interface ITextToSpeech<TOptions> : ITextToSpeech
{
    /// <summary>Synthesizes the whole text using <paramref name="options"/>.</summary>
    AudioResult Synthesize(string text, TOptions? options, CancellationToken cancellationToken = default);

    /// <summary>Streams audio using <paramref name="options"/>.</summary>
    IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, TOptions? options, CancellationToken cancellationToken = default);

    AudioResult ITextToSpeech.Synthesize(string text, CancellationToken cancellationToken) =>
        Synthesize(text, default, cancellationToken);

    IAsyncEnumerable<AudioResult> ITextToSpeech.SynthesizeStreamAsync(string text, CancellationToken cancellationToken) =>
        SynthesizeStreamAsync(text, default, cancellationToken);
}
