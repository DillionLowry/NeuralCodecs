using System.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Modules.Supertonic;

/// <summary>
/// Unicode-based text processor for Supertonic TTS.
/// Handles text preprocessing, normalization, and conversion to unicode indices.
/// </summary>
public class UnicodeProcessor
{
    private readonly Dictionary<int, long> _indexer;

    /// <summary>
    /// Initializes the Unicode processor with the indexer file.
    /// </summary>
    /// <param name="unicodeIndexerPath">Path to the unicode_indexer.json file</param>
    public UnicodeProcessor(string unicodeIndexerPath)
    {
        var json = File.ReadAllText(unicodeIndexerPath);
        var indexerArray = System.Text.Json.JsonSerializer.Deserialize<long[]>(json) 
            ?? throw new InvalidOperationException("Failed to load unicode indexer");
        
        _indexer = new Dictionary<int, long>();
        for (int i = 0; i < indexerArray.Length; i++)
        {
            _indexer[i] = indexerArray[i];
        }
    }

    /// <summary>
    /// Removes emoji characters from text.
    /// </summary>
    private static string RemoveEmojis(string text)
    {
        var result = new StringBuilder();
        for (int i = 0; i < text.Length; i++)
        {
            int codePoint;
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                codePoint = char.ConvertToUtf32(text[i], text[i + 1]);
                i++;
            }
            else
            {
                codePoint = text[i];
            }

            // Check if code point is in emoji ranges
            bool isEmoji = (codePoint >= 0x1F600 && codePoint <= 0x1F64F) ||
                           (codePoint >= 0x1F300 && codePoint <= 0x1F5FF) ||
                           (codePoint >= 0x1F680 && codePoint <= 0x1F6FF) ||
                           (codePoint >= 0x1F700 && codePoint <= 0x1F77F) ||
                           (codePoint >= 0x1F780 && codePoint <= 0x1F7FF) ||
                           (codePoint >= 0x1F800 && codePoint <= 0x1F8FF) ||
                           (codePoint >= 0x1F900 && codePoint <= 0x1F9FF) ||
                           (codePoint >= 0x1FA00 && codePoint <= 0x1FA6F) ||
                           (codePoint >= 0x1FA70 && codePoint <= 0x1FAFF) ||
                           (codePoint >= 0x2600 && codePoint <= 0x26FF) ||
                           (codePoint >= 0x2700 && codePoint <= 0x27BF) ||
                           (codePoint >= 0x1F1E6 && codePoint <= 0x1F1FF);

            if (!isEmoji)
            {
                if (codePoint > 0xFFFF)
                {
                    result.Append(char.ConvertFromUtf32(codePoint));
                }
                else
                {
                    result.Append((char)codePoint);
                }
            }
        }
        return result.ToString();
    }

    /// <summary>
    /// Preprocesses text by normalizing and cleaning it for TTS synthesis.
    /// </summary>
    private string PreprocessText(string text)
    {
        // Unicode normalization
        text = text.Normalize(NormalizationForm.FormKD);

        // Remove emojis
        text = RemoveEmojis(text);

        // Replace various dashes and symbols
        var replacements = new Dictionary<string, string>
        {
            {"–", "-"},       // en dash
            {"‑", "-"},       // non-breaking hyphen
            {"—", "-"},       // em dash
            {"¯", " "},       // macron
            {"_", " "},       // underscore
            {"\u201C", "\""}, // left double quote
            {"\u201D", "\""}, // right double quote
            {"\u2018", "'"},  // left single quote
            {"\u2019", "'"},  // right single quote
            {"´", "'"},       // acute accent
            {"`", "'"},       // grave accent
            {"[", " "},       // left bracket
            {"]", " "},       // right bracket
            {"|", " "},       // vertical bar
            {"/", " "},       // slash
            {"#", " "},       // hash
            {"→", " "},       // right arrow
            {"←", " "},       // left arrow
        };

        foreach (var kvp in replacements)
        {
            text = text.Replace(kvp.Key, kvp.Value);
        }

        // Remove combining diacritics
        text = Regex.Replace(text, @"[\u0302\u0303\u0304\u0305\u0306\u0307\u0308\u030A\u030B\u030C\u0327\u0328\u0329\u032A\u032B\u032C\u032D\u032E\u032F]", "");

        // Remove special symbols
        text = Regex.Replace(text, @"[♥☆♡©\\]", "");

        // Replace known expressions
        var exprReplacements = new Dictionary<string, string>
        {
            {"@", " at "},
            {"e.g.,", "for example, "},
            {"i.e.,", "that is, "},
        };

        foreach (var kvp in exprReplacements)
        {
            text = text.Replace(kvp.Key, kvp.Value);
        }

        // Fix spacing around punctuation
        text = Regex.Replace(text, @" ,", ",");
        text = Regex.Replace(text, @" \.", ".");
        text = Regex.Replace(text, @" !", "!");
        text = Regex.Replace(text, @" \?", "?");
        text = Regex.Replace(text, @" ;", ";");
        text = Regex.Replace(text, @" :", ":");
        text = Regex.Replace(text, @" '", "'");

        // Remove duplicate quotes
        while (text.Contains("\"\""))
        {
            text = text.Replace("\"\"", "\"");
        }
        while (text.Contains("''"))
        {
            text = text.Replace("''", "'");
        }
        while (text.Contains("``"))
        {
            text = text.Replace("``", "`");
        }

        // Remove extra spaces
        text = Regex.Replace(text, @"\s+", " ").Trim();

        // Add period if text doesn't end with punctuation
        if (!Regex.IsMatch(text, @"[.!?;:,'\u0022\u201C\u201D\u2018\u2019)\]}…。」』】〉》›»]$"))
        {
            text += ".";
        }

        return text;
    }

    /// <summary>
    /// Converts text to unicode values.
    /// </summary>
    private static int[] TextToUnicodeValues(string text)
    {
        return text.Select(c => (int)c).ToArray();
    }

    /// <summary>
    /// Processes a list of texts and returns text IDs and masks.
    /// </summary>
    /// <param name="textList">List of texts to process</param>
    /// <returns>Tuple of text IDs and text masks</returns>
    public (long[][] textIds, float[][][] textMask) Process(List<string> textList)
    {
        var processedTexts = textList.Select(PreprocessText).ToList();
        var textIdsLengths = processedTexts.Select(t => (long)t.Length).ToArray();
        long maxLen = textIdsLengths.Max();

        var textIds = new long[textList.Count][];
        for (int i = 0; i < processedTexts.Count; i++)
        {
            textIds[i] = new long[maxLen];
            var unicodeVals = TextToUnicodeValues(processedTexts[i]);
            for (int j = 0; j < unicodeVals.Length; j++)
            {
                if (_indexer.TryGetValue(unicodeVals[j], out long val))
                {
                    textIds[i][j] = val;
                }
            }
        }

        var textMask = LengthToMask(textIdsLengths);
        return (textIds, textMask);
    }

    /// <summary>
    /// Converts lengths to a mask array.
    /// </summary>
    private static float[][][] LengthToMask(long[] lengths, long maxLen = -1)
    {
        if (maxLen == -1)
        {
            maxLen = lengths.Max();
        }

        var mask = new float[lengths.Length][][];
        for (int i = 0; i < lengths.Length; i++)
        {
            mask[i] = new float[1][];
            mask[i][0] = new float[maxLen];
            for (int j = 0; j < maxLen; j++)
            {
                mask[i][0][j] = j < lengths[i] ? 1.0f : 0.0f;
            }
        }
        return mask;
    }
}
