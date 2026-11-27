using System.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Text;

/// <summary>
/// Utilities for chunking text for batch TTS processing.
/// Based on the Python OuteTTS chunking implementation.
/// </summary>
public static partial class TextChunker
{
    /// <summary>
    /// Maximum chunk size in characters (approximate).
    /// OuteTTS can handle up to 8192 tokens (~42 seconds of audio).
    /// Using conservative estimate of ~4 chars per token.
    /// </summary>
    private const int MaxChunkSize = 2000;

    /// <summary>
    /// Clause delimiters tried in order on a sentence longer than the chunk size. Punctuation stays
    /// with the piece before it, and a conjunction or dash starts the piece after it.
    /// </summary>
    private static readonly string[] ClauseDelimiters = [", ", "; ", ": ", " and ", " but ", " or ", " - "];

    /// <summary>
    /// Splits text into chunks of at most <paramref name="maxChunkSize"/> characters. Whitespace
    /// runs become single spaces. Sentences are kept whole where they fit. A longer sentence is
    /// split at clause delimiters, then at spaces, and a word longer than the limit at characters.
    /// Splitting never drops text: joining the chunks with spaces gives the normalized input,
    /// apart from the added spaces inside a word that was cut.
    /// </summary>
    /// <param name="text">Text to split into chunks.</param>
    /// <param name="maxChunkSize">Maximum size of each chunk in characters.</param>
    /// <returns>The chunks, or an empty array for empty or whitespace text.</returns>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="maxChunkSize"/> is not positive.</exception>
    public static string[] ChunkText(string text, int maxChunkSize = MaxChunkSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxChunkSize);
        if (string.IsNullOrWhiteSpace(text))
            return [];

        text = NormalizeWhitespace(text);

        if (text.Length <= maxChunkSize)
            return [text];

        var chunks = new List<string>();
        var current = new StringBuilder();

        foreach (var sentence in SplitIntoSentences(text))
        {
            if (sentence.Length > maxChunkSize)
            {
                Flush(current, chunks);
                chunks.AddRange(SplitLongSentence(sentence, maxChunkSize));
                continue;
            }

            Append(current, sentence, maxChunkSize, chunks);
        }

        Flush(current, chunks);
        return [.. chunks];
    }

    /// <summary>
    /// Splits normalized text after each sentence ender that is followed by whitespace or ends
    /// the text. The pieces are trimmed.
    /// </summary>
    private static List<string> SplitIntoSentences(string text)
    {
        var sentences = new List<string>();
        var lastIndex = 0;

        foreach (Match match in SentenceEnd().Matches(text))
        {
            var end = match.Index + match.Length;
            AddTrimmed(sentences, text[lastIndex..end]);
            lastIndex = end;
        }

        if (lastIndex < text.Length)
            AddTrimmed(sentences, text[lastIndex..]);

        return sentences;
    }

    /// <summary>
    /// Splits a sentence longer than <paramref name="maxChunkSize"/> into chunks that fit, first
    /// at clause delimiters, then at spaces, then at characters.
    /// </summary>
    private static List<string> SplitLongSentence(string sentence, int maxChunkSize)
    {
        var pieces = new List<string> { sentence };

        foreach (var delimiter in ClauseDelimiters)
        {
            var next = new List<string>(pieces.Count);
            foreach (var piece in pieces)
            {
                if (piece.Length > maxChunkSize)
                    SplitKeepingDelimiter(piece, delimiter, next);
                else
                    next.Add(piece);
            }
            pieces = next;
        }

        var chunks = new List<string>();
        var current = new StringBuilder();
        foreach (var piece in pieces)
        {
            if (piece.Length <= maxChunkSize)
            {
                Append(current, piece, maxChunkSize, chunks);
                continue;
            }

            foreach (var word in piece.Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                if (word.Length <= maxChunkSize)
                {
                    Append(current, word, maxChunkSize, chunks);
                    continue;
                }

                Flush(current, chunks);
                SplitWord(word, maxChunkSize, chunks);
            }
        }

        Flush(current, chunks);
        return chunks;
    }

    /// <summary>
    /// Splits at each occurrence of <paramref name="delimiter"/>. Its leading punctuation, if any,
    /// ends the piece before it, and its text after the leading space starts the piece after it.
    /// </summary>
    private static void SplitKeepingDelimiter(string piece, string delimiter, List<string> pieces)
    {
        // ", " keeps "," on the left. " and " keeps "and " on the right.
        var left = delimiter.TrimEnd();
        var keepLeft = left.Length > 0 && !char.IsWhiteSpace(left[0]) ? left : "";
        var keepRight = keepLeft.Length == 0 ? delimiter.TrimStart() : "";

        var start = 0;
        var prefix = "";
        int index;
        while ((index = piece.IndexOf(delimiter, start, StringComparison.Ordinal)) >= 0)
        {
            AddTrimmed(pieces, prefix + piece[start..index] + keepLeft);
            prefix = keepRight;
            start = index + delimiter.Length;
        }

        AddTrimmed(pieces, prefix + piece[start..]);
    }

    /// <summary>
    /// Cuts a word longer than <paramref name="maxChunkSize"/> into pieces of that length. A
    /// surrogate pair is never cut, so with a limit of 1 such a piece has two characters.
    /// </summary>
    private static void SplitWord(string word, int maxChunkSize, List<string> chunks)
    {
        var start = 0;
        while (start < word.Length)
        {
            var length = Math.Min(maxChunkSize, word.Length - start);
            if (start + length < word.Length && char.IsHighSurrogate(word[start + length - 1]))
                length = length > 1 ? length - 1 : 2;
            chunks.Add(word.Substring(start, length));
            start += length;
        }
    }

    /// <summary>
    /// Adds <paramref name="part"/> to the current chunk, separated by a space, or starts a new
    /// chunk when it would not fit. The part must fit within <paramref name="maxChunkSize"/>.
    /// </summary>
    private static void Append(StringBuilder current, string part, int maxChunkSize, List<string> chunks)
    {
        if (current.Length > 0 && current.Length + 1 + part.Length > maxChunkSize)
            Flush(current, chunks);
        if (current.Length > 0)
            current.Append(' ');
        current.Append(part);
    }

    private static void Flush(StringBuilder current, List<string> chunks)
    {
        if (current.Length == 0)
            return;
        chunks.Add(current.ToString());
        current.Clear();
    }

    private static void AddTrimmed(List<string> parts, string part)
    {
        part = part.Trim();
        if (part.Length > 0)
            parts.Add(part);
    }

    /// <summary>
    /// Normalizes whitespace in text (removes excess spaces, tabs, newlines).
    /// </summary>
    private static string NormalizeWhitespace(string text)
    {
        text = Whitespace().Replace(text, " ");

        return text.Trim();
    }

    /// <summary>
    /// Extracts individual words from text (used for guided generation).
    /// </summary>
    public static string[] GetWords(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return [];

        var words = WhitespaceOrPunctuation().Split(text)
            .Where(w => !string.IsNullOrWhiteSpace(w))
            .ToArray();

        return words;
    }

    /// <summary>
    /// Estimates the number of tokens from character count.
    /// Uses rough heuristic of ~4 characters per token.
    /// </summary>
    public static int EstimateTokenCount(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return 0;

        return text.Length / 4;
    }

    // English, Chinese and Japanese, Hindi and Sanskrit, Arabic and Urdu sentence enders.
    [GeneratedRegex(@"[.!?。！？।؟۔](?:\s+|$)")]
    private static partial Regex SentenceEnd();
    [GeneratedRegex(@"\s+")]
    private static partial Regex Whitespace();
    [GeneratedRegex(@"(\s+|\p{P}+)")]
    private static partial Regex WhitespaceOrPunctuation();
}
