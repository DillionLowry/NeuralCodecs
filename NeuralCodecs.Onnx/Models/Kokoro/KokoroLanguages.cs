namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The espeak-ng languages of Kokoro voices. A voice name starts with a language letter and a
/// gender letter, as in <c>af_heart</c> (American English, female) or <c>jm_kumo</c> (Japanese, male).
/// </summary>
public static class KokoroLanguages
{
    /// <summary>Language used for a voice whose first letter is not a known language.</summary>
    public const string Fallback = "en-us";

    /// <summary>
    /// Returns the espeak-ng language of a voice from the first letter of its name: a en-us,
    /// b en-gb, e es, f fr-fr, h hi, i it, j ja, p pt-br, z cmn. Other names give <see cref="Fallback"/>.
    /// </summary>
    /// <param name="voice">Voice name, such as <c>bf_emma</c>.</param>
    public static string FromVoice(string voice)
    {
        ArgumentNullException.ThrowIfNull(voice);
        return voice.Length == 0 ? Fallback : char.ToLowerInvariant(voice[0]) switch
        {
            'a' => "en-us",
            'b' => "en-gb",
            'e' => "es",
            'f' => "fr-fr",
            'h' => "hi",
            'i' => "it",
            'j' => "ja",
            'p' => "pt-br",
            'z' => "cmn",
            _ => Fallback
        };
    }
}
