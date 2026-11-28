namespace NeuralCodecs.Core.Asr;

/// <summary>
/// An automatic speech recognition model that transcribes mono PCM audio to text.
/// </summary>
/// <remarks>
/// <para>
/// Every transcription method checks its arguments when called: a disposed model throws
/// <see cref="ObjectDisposedException"/>.
/// </para>
/// <para>
/// Audio should be mono samples at <see cref="SampleRate"/>. Implementations that resample
/// automatically document that behavior.
/// </para>
/// <para>Implementations are not thread-safe unless they explicitly say so.</para>
/// </remarks>
public interface IAutomaticSpeechRecognition : IDisposable
{
    /// <summary>Sample rate in Hz of the audio this model expects.</summary>
    int SampleRate { get; }

    /// <summary>Transcribes mono PCM audio at <see cref="SampleRate"/> to text.</summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <param name="cancellationToken">Cancels the transcription.</param>
    /// <returns>The transcribed text.</returns>
    string Transcribe(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default);

    /// <summary>Transcribes mono PCM audio on the thread pool. See <see cref="Transcribe"/>.</summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <param name="cancellationToken">Cancels the transcription.</param>
    /// <returns>The transcribed text.</returns>
    Task<string> TranscribeAsync(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default);
}
