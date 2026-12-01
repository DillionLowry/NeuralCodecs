using System.Runtime.CompilerServices;

namespace NeuralCodecs.Core.Tts;

/// <summary>Adapters that let models without async streaming implement <see cref="ITextToSpeech"/>.</summary>
public static class TtsStreaming
{
    /// <summary>
    /// Runs a synchronous chunk producer on the thread pool, so each chunk is computed without
    /// blocking the consumer's thread.
    /// </summary>
    /// <param name="produce">Creates the chunk sequence. It is called on the thread pool.</param>
    /// <param name="sampleRate">Sample rate of every chunk.</param>
    /// <param name="cancellationToken">Checked before each chunk.</param>
    public static async IAsyncEnumerable<AudioResult> FromSynchronous(
        Func<IEnumerable<float[]>> produce,
        int sampleRate,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(produce);

        var enumerator = await Task.Run(() => produce().GetEnumerator(), cancellationToken).ConfigureAwait(false);
        try
        {
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!await Task.Run(enumerator.MoveNext, cancellationToken).ConfigureAwait(false))
                    yield break;
                if (enumerator.Current.Length > 0)
                    yield return new AudioResult(enumerator.Current, sampleRate);
            }
        }
        finally
        {
            enumerator.Dispose();
        }
    }

    /// <summary>
    /// Runs a synchronous result producer on the thread pool, so each result is computed without
    /// blocking the consumer's thread. Empty results are skipped unless they carry
    /// <see cref="AudioResult.ReachedLengthLimit"/>.
    /// </summary>
    /// <param name="produce">Creates the result sequence. It is called on the thread pool.</param>
    /// <param name="cancellationToken">Checked before each result.</param>
    public static async IAsyncEnumerable<AudioResult> FromSynchronous(
        Func<IEnumerable<AudioResult>> produce,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(produce);

        var enumerator = await Task.Run(() => produce().GetEnumerator(), cancellationToken).ConfigureAwait(false);
        try
        {
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!await Task.Run(enumerator.MoveNext, cancellationToken).ConfigureAwait(false))
                    yield break;
                var current = enumerator.Current;
                if (!current.IsEmpty || current.ReachedLengthLimit)
                    yield return current;
            }
        }
        finally
        {
            enumerator.Dispose();
        }
    }

    /// <summary>
    /// Generates each text chunk in turn on the thread pool. Use for models that only produce whole
    /// utterances.
    /// </summary>
    /// <param name="chunks">Text chunks, usually sentence groups.</param>
    /// <param name="generate">Generates one chunk.</param>
    /// <param name="sampleRate">Sample rate of every chunk.</param>
    /// <param name="cancellationToken">Checked before each chunk and passed to <paramref name="generate"/>.</param>
    public static IAsyncEnumerable<AudioResult> PerChunk(
        IEnumerable<string> chunks,
        Func<string, CancellationToken, float[]> generate,
        int sampleRate,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        ArgumentNullException.ThrowIfNull(generate);
        return FromSynchronous(() => chunks.Select(chunk => generate(chunk, cancellationToken)), sampleRate, cancellationToken);
    }

    /// <summary>
    /// Generates each text chunk in turn on the thread pool, keeping the result each chunk returns,
    /// including <see cref="AudioResult.ReachedLengthLimit"/>.
    /// </summary>
    /// <param name="chunks">Text chunks, usually sentence groups.</param>
    /// <param name="generate">Generates one chunk.</param>
    /// <param name="cancellationToken">Checked before each chunk and passed to <paramref name="generate"/>.</param>
    public static IAsyncEnumerable<AudioResult> PerChunk(
        IEnumerable<string> chunks,
        Func<string, CancellationToken, AudioResult> generate,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        ArgumentNullException.ThrowIfNull(generate);
        return FromSynchronous(() => chunks.Select(chunk => generate(chunk, cancellationToken)), cancellationToken);
    }
}
