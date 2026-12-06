using NeuralCodecs.Onnx.Text;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Phonemizes text with espeak-ng and maps the phonemes to Kokoro token IDs.
/// </summary>
internal sealed class KokoroTokenizer
{
    private readonly Dictionary<string, int> _vocab;
    private readonly EspeakPhonemizer _phonemizer;

    /// <summary>
    /// Initializes the tokenizer and espeak-ng.
    /// </summary>
    /// <param name="espeakConfig">espeak-ng library and data locations, or null for the defaults.</param>
    /// <param name="vocab">Phoneme vocabulary. Phonemes outside it are dropped.</param>
    public KokoroTokenizer(EspeakConfig? espeakConfig, Dictionary<string, int> vocab)
    {
        ArgumentNullException.ThrowIfNull(vocab);
        _vocab = vocab;
        _phonemizer = new EspeakPhonemizer(espeakConfig, vocab);
    }

    /// <summary>
    /// Normalizes text before phonemization.
    /// </summary>
    public static string NormalizeText(string text) => text.Trim();

    /// <summary>
    /// Maps phonemes to token IDs, skipping characters outside the vocabulary.
    /// </summary>
    /// <exception cref="ArgumentException">The phonemes exceed <see cref="KokoroConfig.MaxPhonemeLength"/>.</exception>
    public int[] Tokenize(string phonemes)
    {
        if (phonemes.Length > KokoroConfig.MaxPhonemeLength)
            throw new ArgumentException($"text is too long, must be less than {KokoroConfig.MaxPhonemeLength} phonemes");

        var tokens = new List<int>(phonemes.Length);
        foreach (var ch in phonemes)
        {
            if (_vocab.TryGetValue(ch.ToString(), out var id))
                tokens.Add(id);
        }

        return [.. tokens];
    }

    /// <summary>
    /// Converts text to phonemes in the vocabulary. See <see cref="EspeakPhonemizer.Phonemize"/>.
    /// </summary>
    public string Phonemize(string text, string lang = "en-us", bool norm = true) =>
        _phonemizer.Phonemize(norm ? NormalizeText(text) : text, lang, normalize: false);
}