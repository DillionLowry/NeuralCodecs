namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A reference voice for NeuTTS: the NeuCodec codes of a short recording and its transcript.
/// NeuTTS has no built-in voice, so every generation call needs one.
/// </summary>
public sealed record NeuTTSVoice
{
    /// <summary>
    /// Creates a voice from reference codes and the transcript of the audio they encode.
    /// </summary>
    /// <exception cref="ArgumentNullException">The codes are null.</exception>
    /// <exception cref="ArgumentException">The codes or the transcript are empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A code is outside 0 to 65535.</exception>
    public NeuTTSVoice(long[] codes, string text)
    {
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Length == 0)
            throw new ArgumentException("Reference codes cannot be empty.", nameof(codes));
        foreach (var code in codes)
        {
            if (code is < 0 or > NeuTTS.MaxSpeechCode)
            {
                throw new ArgumentOutOfRangeException(nameof(codes), code,
                    $"Reference code {code} is outside the valid range 0 to {NeuTTS.MaxSpeechCode}.");
            }
        }
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        Codes = codes;
        Text = text;
    }

    /// <summary>
    /// Loads a voice from a reference codes file (see <see cref="NeuTTS.LoadReferenceCodes"/>) and
    /// the transcript of the audio it encodes.
    /// </summary>
    /// <exception cref="ArgumentException">The transcript is empty.</exception>
    /// <exception cref="FileNotFoundException">The codes file does not exist.</exception>
    /// <exception cref="NotSupportedException">The extension is not .json or .bin.</exception>
    /// <exception cref="InvalidDataException">The file holds no codes or invalid codes.</exception>
    public static NeuTTSVoice Load(string codesFilePath, string text) =>
        new(NeuTTS.LoadReferenceCodes(codesFilePath), text);

    /// <summary>NeuCodec codes of the reference audio, each from 0 to 65535.</summary>
    public long[] Codes { get; }

    /// <summary>Transcript of the reference audio.</summary>
    public string Text { get; }
}
