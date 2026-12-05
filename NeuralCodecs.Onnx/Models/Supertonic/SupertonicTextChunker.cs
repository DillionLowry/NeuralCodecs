using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Splits Supertonic text with abbreviation-aware sentence and paragraph handling.
/// </summary>
internal static partial class SupertonicTextChunker
{
    [GeneratedRegex(@"\n\s*\n+")]
    private static partial Regex ParagraphRegex();

    // Splits after . ! or ? and whitespace, except after common abbreviations and single initials.
    [GeneratedRegex(@"(?<!Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.|Sr\.|Jr\.|Ph\.D\.|etc\.|e\.g\.|i\.e\.|vs\.|Inc\.|Ltd\.|Co\.|Corp\.|St\.|Ave\.|Blvd\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+")]
    private static partial Regex SentenceRegex();

    /// <summary>Splits text into chunks at paragraph and sentence boundaries.</summary>
    /// <param name="text">Text to chunk</param>
    /// <param name="maxLen">Maximum chunk length in characters. Default: 300</param>
    /// <returns>List of text chunks</returns>
    public static List<string> ChunkText(string text, int maxLen = 300)
    {
        var chunks = new List<string>();

        var paragraphs = ParagraphRegex().Split(text.Trim())
            .Select(p => p.Trim())
            .Where(p => !string.IsNullOrEmpty(p))
            .ToList();

        foreach (var paragraph in paragraphs)
        {
            var sentences = SentenceRegex().Split(paragraph);
            string currentChunk = "";

            foreach (var sentence in sentences)
            {
                if (string.IsNullOrEmpty(sentence)) continue;

                if (currentChunk.Length + sentence.Length + 1 <= maxLen)
                {
                    if (!string.IsNullOrEmpty(currentChunk))
                    {
                        currentChunk += " ";
                    }
                    currentChunk += sentence;
                }
                else
                {
                    if (!string.IsNullOrEmpty(currentChunk))
                    {
                        chunks.Add(currentChunk.Trim());
                    }
                    currentChunk = sentence;
                }
            }

            if (!string.IsNullOrEmpty(currentChunk))
            {
                chunks.Add(currentChunk.Trim());
            }
        }

        if (chunks.Count == 0)
        {
            chunks.Add(text.Trim());
        }

        return chunks;
    }
}