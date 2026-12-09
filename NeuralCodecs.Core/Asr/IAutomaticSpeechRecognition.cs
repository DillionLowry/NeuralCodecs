namespace NeuralCodecs.Core.Asr;

/// <summary>
/// A speech recognition model that transcribes mono PCM audio to text.
/// </summary>
/// <remarks>
/// Every transcription method checks its arguments. A disposed model throws <see
/// cref="ObjectDisposedException"/>. Audio should be mono samples at <see cref="SampleRate"/>, and
/// implementations that resample automatically document that. Implementations are not thread-safe
/// unless they say so.
/// </remarks>
public interface IAutomaticSpeechRecognition : IDisposable
{
    /// <summary>
    /// Sample rate in Hz of the audio this model expects.
    /// </summary>
    int SampleRate { get; }

    /// <summary>
    /// Transcribes mono PCM audio at <see cref="SampleRate"/> to text.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <param name="cancellationToken">Cancels the transcription.</param>
    /// <returns>The transcribed text.</returns>
    string Transcribe(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default);

    /// <summary>
    /// Transcribes mono PCM audio on the thread pool. See <see cref="Transcribe"/>.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <param name="cancellationToken">Cancels the transcription.</param>
    /// <returns>The transcribed text.</returns>
    Task<string> TranscribeAsync(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default);
}