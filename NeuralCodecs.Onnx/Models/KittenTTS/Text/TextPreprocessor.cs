using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.KittenTTS.Text;

public sealed class TextPreprocessorOptions
{
    public bool Lowercase { get; init; } = true;
    public bool ReplaceNumbers { get; init; } = true;
    public bool ReplaceFloats { get; init; } = true;
    public bool ExpandContractions { get; init; } = true;
    public bool ExpandModelNames { get; init; } = true;
    public bool ExpandOrdinals { get; init; } = true;
    public bool ExpandPercentages { get; init; } = true;
    public bool ExpandCurrency { get; init; } = true;
    public bool ExpandTime { get; init; } = true;
    public bool ExpandRanges { get; init; } = true;
    public bool ExpandUnits { get; init; } = true;
    public bool ExpandScaleSuffixes { get; init; } = true;
    public bool ExpandScientificNotation { get; init; } = true;
    public bool ExpandFractions { get; init; } = true;
    public bool ExpandDecades { get; init; } = true;
    public bool ExpandPhoneNumbers { get; init; } = true;
    public bool ExpandIpAddresses { get; init; } = true;
    public bool NormalizeLeadingDecimals { get; init; } = true;
    public bool ExpandRomanNumerals { get; init; }
    public bool RemoveUrls { get; init; } = true;
    public bool RemoveEmails { get; init; } = true;
    public bool RemoveHtml { get; init; } = true;
    public bool RemoveHashtags { get; init; }
    public bool RemoveMentions { get; init; }
    public bool RemovePunctuation { get; init; } = true;
    public bool RemoveStopwords { get; init; }
    public HashSet<string>? Stopwords { get; init; }
    public bool NormalizeUnicode { get; init; } = true;
    public bool RemoveAccents { get; init; }
    public bool RemoveExtraWhitespace { get; init; } = true;
}

public sealed class TextPreprocessor(TextPreprocessorOptions? options = null)
{
    private static readonly Dictionary<string, string> ContractionPatterns = new()
    {
        [@"\bcan't\b"] = "cannot",
        [@"\bwon't\b"] = "will not",
        [@"\bshan't\b"] = "shall not",
        [@"\bain't\b"] = "is not",
        [@"\blet's\b"] = "let us",
        [@"\b(\w+)n't\b"] = "$1 not",
        [@"\b(\w+)'re\b"] = "$1 are",
        [@"\b(\w+)'ve\b"] = "$1 have",
        [@"\b(\w+)'ll\b"] = "$1 will",
        [@"\b(\w+)'d\b"] = "$1 would",
        [@"\b(\w+)'m\b"] = "$1 am",
        [@"\bit's\b"] = "it is",
    };

    private static readonly HashSet<string> DefaultStopwords = new()
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
        "for", "of", "with", "by", "from", "is", "was", "are", "were",
        "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "could", "should", "may", "might", "this", "that",
        "these", "those", "it", "its", "i", "me", "my", "we", "our",
        "you", "your", "he", "she", "him", "her", "they", "them", "their",
    };

    private readonly TextPreprocessorOptions _options = options ?? new TextPreprocessorOptions();

    public static string ExpandContractions(string text)
    {
        foreach (var (pattern, replacement) in ContractionPatterns)
            text = Regex.Replace(text, pattern, replacement, RegexOptions.IgnoreCase);
        return text;
    }

    public static string RemoveStopwords(string text, HashSet<string>? stopwords = null)
    {
        stopwords ??= DefaultStopwords;
        return string.Join(" ", text.Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .Where(t => !stopwords.Contains(t.ToLowerInvariant())));
    }

    public string Process(string text)
    {
        var o = _options;

        if (o.NormalizeUnicode) text = TextNormalizer.NormalizeUnicode(text);
        if (o.RemoveHtml) text = TextNormalizer.RemoveHtmlTags(text);
        if (o.RemoveUrls) text = TextNormalizer.RemoveUrls(text);
        if (o.RemoveEmails) text = TextNormalizer.RemoveEmails(text);
        if (o.RemoveHashtags) text = TextNormalizer.RemoveHashtags(text);
        if (o.RemoveMentions) text = TextNormalizer.RemoveMentions(text);
        if (o.ExpandContractions) text = ExpandContractions(text);
        if (o.ExpandIpAddresses) text = TextNormalizer.ExpandIpAddresses(text);
        if (o.NormalizeLeadingDecimals) text = TextNormalizer.NormalizeLeadingDecimals(text);
        if (o.ExpandCurrency) text = TextNormalizer.ExpandCurrency(text);
        if (o.ExpandPercentages) text = TextNormalizer.ExpandPercentages(text);
        if (o.ExpandScientificNotation) text = TextNormalizer.ExpandScientificNotation(text);
        if (o.ExpandTime) text = TextNormalizer.ExpandTime(text);
        if (o.ExpandOrdinals) text = TextNormalizer.ExpandOrdinals(text);
        if (o.ExpandUnits) text = TextNormalizer.ExpandUnits(text);
        if (o.ExpandScaleSuffixes) text = TextNormalizer.ExpandScaleSuffixes(text);
        if (o.ExpandFractions) text = TextNormalizer.ExpandFractions(text);
        if (o.ExpandDecades) text = TextNormalizer.ExpandDecades(text);
        if (o.ExpandPhoneNumbers) text = TextNormalizer.ExpandPhoneNumbers(text);
        if (o.ExpandRanges) text = TextNormalizer.ExpandRanges(text);
        if (o.ExpandModelNames) text = TextNormalizer.ExpandModelNames(text);
        if (o.ExpandRomanNumerals) text = TextNormalizer.ExpandRomanNumerals(text);
        if (o.ReplaceNumbers) text = TextNormalizer.ReplaceNumbers(text, o.ReplaceFloats);
        if (o.RemoveAccents) text = TextNormalizer.RemoveAccents(text);
        if (o.RemovePunctuation) text = TextNormalizer.RemovePunctuation(text);
        if (o.Lowercase) text = text.ToLowerInvariant();
        if (o.RemoveStopwords) text = RemoveStopwords(text, o.Stopwords ?? _options.Stopwords);
        if (o.RemoveExtraWhitespace) text = TextNormalizer.RemoveExtraWhitespace(text);

        return text;
    }

    public string this[string text] => Process(text);
}

public static class ChunkTextUtil
{
    private static readonly HashSet<string> NonBoundaryAbbreviations = new()
    {
        "dr", "prof", "mr", "mrs", "ms", "fig", "figs", "pp", "p", "ch", "sec",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
        "nov", "dec", "al"
    };

    public static string EnsurePunctuation(string text)
    {
        text = text.Trim();
        if (text.Length == 0) return text;
        return ".!?,;:".Contains(text[^1]) ? text : text + ",";
    }

    private static bool IsSentenceBoundary(string text, int index)
    {
        char c = text[index];
        if (c is not ('.' or '!' or '?')) return false;

        if (c == '.')
        {
            if (index > 0 && index < text.Length - 1 && char.IsDigit(text[index - 1]) && char.IsDigit(text[index + 1]))
                return false;

            string before = text[..index];
            var tokenMatch = Regex.Match(before, "([A-Za-z]+)$");
            string token = tokenMatch.Success ? tokenMatch.Groups[1].Value.ToLowerInvariant() : "";

            if (NonBoundaryAbbreviations.Contains(token)) return false;
            if ((token == "a" || token == "p") && index + 1 < text.Length && char.ToLowerInvariant(text[index + 1]) == 'm')
                return false;
            if (token == "m" && Regex.IsMatch(before, @"\b[ap]\.m$", RegexOptions.IgnoreCase))
            {
                string nextText = text[(index + 1)..].Trim();
                return nextText.Length == 0 || char.IsUpper(nextText[0]);
            }
        }

        string rest = text[(index + 1)..];
        return rest.Length == 0 || char.IsWhiteSpace(rest[0]);
    }

    public static List<string> ChunkText(string text, int maxLen = 400)
    {
        var sentences = new List<string>();
        int start = 0;
        for (int index = 0; index < text.Length; index++)
        {
            if (IsSentenceBoundary(text, index))
            {
                sentences.Add(text[start..(index + 1)]);
                start = index + 1;
            }
        }
        if (start < text.Length) sentences.Add(text[start..]);

        var chunks = new List<string>();
        foreach (var raw in sentences)
        {
            string sentence = raw.Trim();
            if (sentence.Length == 0) continue;

            if (sentence.Length <= maxLen)
            {
                chunks.Add(EnsurePunctuation(sentence));
            }
            else
            {
                var words = sentence.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
                string tempChunk = "";
                foreach (var word in words)
                {
                    if (tempChunk.Length + word.Length + 1 <= maxLen)
                        tempChunk = tempChunk.Length > 0 ? $"{tempChunk} {word}" : word;
                    else
                    {
                        if (tempChunk.Length > 0) chunks.Add(EnsurePunctuation(tempChunk.Trim()));
                        tempChunk = word;
                    }
                }
                if (tempChunk.Length > 0) chunks.Add(EnsurePunctuation(tempChunk.Trim()));
            }
        }

        return chunks;
    }
}
