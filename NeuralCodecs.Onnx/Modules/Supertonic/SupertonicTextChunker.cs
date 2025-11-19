using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Modules.Supertonic;

/// <summary>
/// Text chunking utilities specifically for Supertonic TTS.
/// Splits long texts into manageable chunks for synthesis.
/// Uses abbreviation-aware sentence splitting and paragraph handling
/// to match the Python Supertonic implementation.
/// </summary>
public static class SupertonicTextChunker
{
    /// <summary>
    /// Splits text into chunks suitable for TTS synthesis.
    /// </summary>
    /// <param name="text">Text to chunk</param>
    /// <param name="maxLen">Maximum chunk length in characters. Default: 300</param>
    /// <returns>List of text chunks</returns>
    public static List<string> ChunkText(string text, int maxLen = 300)
    {
        var chunks = new List<string>();

        // Split by paragraph (two or more newlines)
        var paragraphRegex = new Regex(@"\n\s*\n+");
        var paragraphs = paragraphRegex.Split(text.Trim())
            .Select(p => p.Trim())
            .Where(p => !string.IsNullOrEmpty(p))
            .ToList();

        // Split by sentence boundaries, excluding abbreviations
        var sentenceRegex = new Regex(@"(?<!Mr\.|Mrs\.|Ms\.|Dr\.|Prof\.|Sr\.|Jr\.|Ph\.D\.|etc\.|e\.g\.|i\.e\.|vs\.|Inc\.|Ltd\.|Co\.|Corp\.|St\.|Ave\.|Blvd\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+");

        foreach (var paragraph in paragraphs)
        {
            var sentences = sentenceRegex.Split(paragraph);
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

        // If no chunks were created, return the original text
        if (chunks.Count == 0)
        {
            chunks.Add(text.Trim());
        }

        return chunks;
    }
}
