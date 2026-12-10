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
    /// Transcribes mono PCM audio at <see cref="SampleRate"/>.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <param name="cancellationToken">Cancels the transcription.</param>
    /// <returns>The transcription. Its <see cref="Transcription.Text"/> holds the recognized text.</returns>
    Transcription Transcribe(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default);

    /// <summary>
    /// Transcribes mono PCM audio on the thread pool. See <see cref="Transcribe"/>.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <param name="cancellationToken">Cancels the transcription.</param>
    /// <returns>The transcription.</returns>
    Task<Transcription> TranscribeAsync(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default);

    /// <summary>
    /// Reads an audio file, downmixes and resamples it to <see cref="SampleRate"/>, and transcribes it.
    /// </summary>
    /// <param name="audioFilePath">Path to the audio file.</param>
    /// <param name="cancellationToken">Cancels the transcription.</param>
    /// <returns>The transcription.</returns>
    /// <exception cref="ArgumentException"><paramref name="audioFilePath"/> is null or empty.</exception>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    Transcription TranscribeFile(string audioFilePath, CancellationToken cancellationToken = default);

    /// <summary>
    /// Transcribes an audio file on the thread pool. See <see cref="TranscribeFile"/>.
    /// </summary>
    /// <param name="audioFilePath">Path to the audio file.</param>
    /// <param name="cancellationToken">Cancels the transcription.</param>
    /// <returns>The transcription.</returns>
    Task<Transcription> TranscribeFileAsync(string audioFilePath, CancellationToken cancellationToken = default);
}