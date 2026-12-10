namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A reference voice for NeuTTS: the NeuCodec codes of a short recording and its transcript.
/// NeuTTS has no built-in voice, so every generation call needs one.
/// </summary>
/// <remarks>Two voices are equal when their codes and transcripts are equal.</remarks>
public sealed record NeuTtsVoice
{
    private readonly long[] _codes;

    /// <summary>
    /// Creates a voice from reference codes and the transcript of the audio they encode. The codes
    /// are copied.
    /// </summary>
    /// <exception cref="ArgumentNullException">The codes are null.</exception>
    /// <exception cref="ArgumentException">The codes or the transcript are empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A code is outside 0 to 65535.</exception>
    public NeuTtsVoice(long[] codes, string text)
    {
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Length == 0)
            throw new ArgumentException("Reference codes cannot be empty.", nameof(codes));
        foreach (var code in codes)
        {
            if (code is < 0 or > NeuTts.MaxSpeechCode)
            {
                throw new ArgumentOutOfRangeException(nameof(codes), code,
                    $"Reference code {code} is outside the valid range 0 to {NeuTts.MaxSpeechCode}.");
            }
        }
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        _codes = (long[])codes.Clone();
        Text = text;
    }

    /// <summary>
    /// Loads a voice from a reference codes file (see <see cref="NeuTts.LoadReferenceCodes"/>) and
    /// the transcript of the audio it encodes.
    /// </summary>
    /// <exception cref="ArgumentException">The transcript is empty.</exception>
    /// <exception cref="FileNotFoundException">The codes file does not exist.</exception>
    /// <exception cref="NotSupportedException">The extension is not .json or .bin.</exception>
    /// <exception cref="InvalidDataException">The file holds no codes or invalid codes.</exception>
    public static NeuTtsVoice Load(string codesFilePath, string text) =>
        new(NeuTts.LoadReferenceCodes(codesFilePath), text);

    /// <summary>NeuCodec codes of the reference audio, each from 0 to 65535.</summary>
    public ReadOnlyMemory<long> Codes => _codes;

    /// <summary>Transcript of the reference audio.</summary>
    public string Text { get; }

    /// <summary>Compares the codes and transcripts by value.</summary>
    public bool Equals(NeuTtsVoice? other) =>
        other is not null && Text == other.Text && _codes.AsSpan().SequenceEqual(other._codes);

    /// <inheritdoc/>
    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(Text);
        hash.AddBytes(System.Runtime.InteropServices.MemoryMarshal.AsBytes(_codes.AsSpan()));
        return hash.ToHashCode();
    }
}
