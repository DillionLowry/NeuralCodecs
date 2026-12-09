namespace NeuralCodecs.Core.Tts;

/// <summary>
/// The text-to-speech contract shared by every model. Calls without options use the model's
/// defaults, including its default voice.
/// </summary>
/// <remarks>
/// A model with no sensible default voice, such as a voice-cloning model that needs reference
/// audio, throws <see cref="InvalidOperationException"/> from these overloads. Pass the voice
/// through <see cref="ITextToSpeech{TOptions}"/> instead. Every generation method checks its
/// arguments when called, including the streaming methods, which do not wait for the first
/// <c>MoveNextAsync</c>. Null text throws <see cref="ArgumentNullException"/>, empty or whitespace
/// text throws <see cref="ArgumentException"/>, invalid options throw <see
/// cref="ArgumentOutOfRangeException"/>, and a disposed model throws <see
/// cref="ObjectDisposedException"/>. Implementations are not thread-safe unless they say so.
/// </remarks>
public interface ITextToSpeech : IDisposable
{
    /// <summary>
    /// Sample rate of the audio this model produces.
    /// </summary>
    int SampleRate { get; }

    /// <summary>
    /// Generates speech for the whole text and returns it as one result.
    /// </summary>
    AudioResult Generate(string text, CancellationToken cancellationToken = default);

    /// <summary>
    /// Yields audio as it is produced. Models with native streaming yield frames as they are
    /// decoded, and the others yield one result per sentence group. Concatenating the results gives
    /// the full audio.
    /// </summary>
    IAsyncEnumerable<AudioResult> GenerateStreamAsync(string text, CancellationToken cancellationToken = default);
}

/// <summary>
/// The text-to-speech contract with the model's own options type, which carries its voice and any
/// sampling or decoding settings.
/// </summary>
/// <typeparam name="TOptions">The model's options type. A null value uses the model's defaults.</typeparam>
public interface ITextToSpeech<TOptions> : ITextToSpeech
{
    /// <summary>
    /// Generates speech for the whole text using <paramref name="options"/>.
    /// </summary>
    AudioResult Generate(string text, TOptions? options, CancellationToken cancellationToken = default);

    /// <summary>
    /// Streams audio using <paramref name="options"/>.
    /// </summary>
    IAsyncEnumerable<AudioResult> GenerateStreamAsync(string text, TOptions? options, CancellationToken cancellationToken = default);

    AudioResult ITextToSpeech.Generate(string text, CancellationToken cancellationToken) =>
        Generate(text, default, cancellationToken);

    IAsyncEnumerable<AudioResult> ITextToSpeech.GenerateStreamAsync(string text, CancellationToken cancellationToken) =>
        GenerateStreamAsync(text, default, cancellationToken);
}