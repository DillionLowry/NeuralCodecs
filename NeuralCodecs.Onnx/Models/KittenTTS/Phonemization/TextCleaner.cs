using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.KittenTTS.Phonemization;

public static class BasicEnglishTokenizer
{
    // Python's \w excludes combining marks, which .NET's \w includes. Syllabic IPA depends on this.
    private static readonly Regex TokenRegex = new(@"[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]", RegexOptions.Compiled);

    public static List<string> Tokenize(string text) =>
        TokenRegex.Matches(text).Select(m => m.Value).ToList();
}

public sealed class TextCleaner
{
    private readonly Dictionary<char, int> _wordIndexDictionary;

    public TextCleaner()
    {
        const string pad = "$";
        const string punctuation = ";:,.!?¡¿—…\"«»\"\" ";
        const string letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        const string lettersIpa =
            "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ";

        var symbols = new List<char>();
        symbols.AddRange(pad);
        symbols.AddRange(punctuation);
        symbols.AddRange(letters);
        symbols.AddRange(lettersIpa);

        _wordIndexDictionary = new Dictionary<char, int>();
        // Repeated symbols keep their last index, matching the dictionary built by the reference code.
        for (int i = 0; i < symbols.Count; i++)
            _wordIndexDictionary[symbols[i]] = i;
    }

    public Dictionary<string, int> ToVocabulary() =>
        _wordIndexDictionary.ToDictionary(pair => pair.Key.ToString(), pair => pair.Value);

    public List<long> Encode(string text)
    {
        var indexes = new List<long>(text.Length);
        foreach (char c in text)
            if (_wordIndexDictionary.TryGetValue(c, out int idx))
                indexes.Add(idx);
        return indexes;
    }
}
