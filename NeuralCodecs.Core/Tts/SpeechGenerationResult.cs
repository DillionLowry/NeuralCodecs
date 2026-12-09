namespace NeuralCodecs.Core.Tts;

/// <summary>
/// Generated audio together with the codec codes it was decoded from.
/// </summary>
/// <param name="Audio">The decoded audio.</param>
/// <param name="Codes">The codec codes, as a [codebooks, frames] grid.</param>
public sealed record SpeechGenerationResult(AudioResult Audio, AudioCodes Codes)
{
    /// <summary>
    /// Audio duration in seconds.
    /// </summary>
    public double DurationSeconds => Audio.SampleRate == 0 ? 0 : (double)Audio.Samples.Length / Audio.SampleRate;
}