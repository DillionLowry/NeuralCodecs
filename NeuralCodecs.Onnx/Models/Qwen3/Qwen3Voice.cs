namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A reference voice for Qwen3-TTS Base models: a mono recording and its transcript. Create one
/// from a file with <see cref="Qwen3TTS.CreateVoice"/>.
/// </summary>
public sealed record Qwen3Voice
{
    /// <summary>
    /// Creates a voice from mono samples.
    /// </summary>
    /// <param name="audio">Mono float PCM samples of the reference recording.</param>
    /// <param name="sampleRate">Sample rate of <paramref name="audio"/>.</param>
    /// <param name="text">
    /// Transcript of the recording. Required unless <paramref name="xVectorOnly"/> is true.
    /// </param>
    /// <param name="xVectorOnly">
    /// Clone from the speaker embedding alone, without the reference codes. Needs no transcript
    /// but follows the voice less closely.
    /// </param>
    /// <exception cref="ArgumentNullException">The audio is null.</exception>
    /// <exception cref="ArgumentException">
    /// The audio is empty, or the transcript is empty while <paramref name="xVectorOnly"/> is false.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">The sample rate is not positive.</exception>
    public Qwen3Voice(float[] audio, int sampleRate, string? text = null, bool xVectorOnly = false)
    {
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Length == 0)
            throw new ArgumentException("Reference audio cannot be empty.", nameof(audio));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        if (!xVectorOnly && string.IsNullOrWhiteSpace(text))
        {
            throw new ArgumentException(
                "A transcript is required for in-context voice cloning. Set xVectorOnly to clone from the speaker embedding alone.",
                nameof(text));
        }

        Audio = audio;
        SampleRate = sampleRate;
        Text = xVectorOnly ? null : text;
        XVectorOnly = xVectorOnly;
    }

    /// <summary>Mono float PCM samples of the reference recording.</summary>
    public float[] Audio { get; }

    /// <summary>Sample rate of <see cref="Audio"/>.</summary>
    public int SampleRate { get; }

    /// <summary>Transcript of the recording. Null when <see cref="XVectorOnly"/> is true.</summary>
    public string? Text { get; }

    /// <summary>Whether only the speaker embedding is used.</summary>
    public bool XVectorOnly { get; }
}
