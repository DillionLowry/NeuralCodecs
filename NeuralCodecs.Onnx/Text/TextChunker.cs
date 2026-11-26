using System;
using System.Collections.Generic;
using System.Linq;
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
    /// Minimum chunk size in characters to avoid very small chunks.
    /// </summary>
    private const int MinChunkSize = 100;

    /// <summary>
    /// Sentence-ending punctuation markers for multiple languages.
    /// </summary>
    private static readonly char[] SentenceEnders =
    [
        '.', '!', '?',      // English
        '。', '！', '？',   // Chinese/Japanese
        '।',                // Hindi/Sanskrit
        '؟', '۔'           // Arabic/Urdu
    ];

    /// <summary>
    /// Splits text into manageable chunks for TTS processing.
    /// Attempts to split on sentence boundaries while respecting max chunk size.
    /// </summary>
    /// <param name="text">Text to split into chunks.</param>
    /// <param name="maxChunkSize">Maximum size of each chunk in characters.</param>
    /// <returns>Array of text chunks.</returns>
    public static string[] ChunkText(string text, int maxChunkSize = MaxChunkSize)
    {
        if (string.IsNullOrWhiteSpace(text))
            return [];

        text = NormalizeWhitespace(text);

        if (text.Length <= maxChunkSize)
            return [text];

        var chunks = new List<string>();
        
        var sentences = SplitIntoSentences(text);

        var currentChunk = new StringBuilder();

        foreach (var sentence in sentences)
        {
            if (sentence.Length > maxChunkSize)
            {
                if (currentChunk.Length > 0)
                {
                    chunks.Add(currentChunk.ToString().Trim());
                    currentChunk.Clear();
                }

                var subChunks = SplitLongSentence(sentence, maxChunkSize);
                chunks.AddRange(subChunks);
                continue;
            }

            if (currentChunk.Length + sentence.Length > maxChunkSize && currentChunk.Length > MinChunkSize)
            {
                chunks.Add(currentChunk.ToString().Trim());
                currentChunk.Clear();
            }

            currentChunk.Append(sentence);
            
            if (!string.IsNullOrWhiteSpace(sentence) && 
                !char.IsWhiteSpace(sentence[^1]))
            {
                currentChunk.Append(' ');
            }
        }

        if (currentChunk.Length > 0)
        {
            chunks.Add(currentChunk.ToString().Trim());
        }

        return [.. chunks.Where(c => !string.IsNullOrWhiteSpace(c))];
    }

    /// <summary>
    /// Splits text into sentences based on punctuation.
    /// </summary>
    private static string[] SplitIntoSentences(string text)
    {
        var pattern = string.Join("|", SentenceEnders.Select(c => Regex.Escape(c.ToString())));
        
        var regex = new Regex($"([{pattern}])\\s+|([{pattern}])$", RegexOptions.Multiline);
        
        var sentences = new List<string>();
        var lastIndex = 0;

        foreach (Match match in regex.Matches(text))
        {
            var sentenceEnd = match.Index + match.Length;
            var sentence = text[lastIndex..sentenceEnd];
            sentences.Add(sentence);
            lastIndex = sentenceEnd;
        }

        if (lastIndex < text.Length)
        {
            sentences.Add(text[lastIndex..]);
        }

        return [.. sentences.Where(s => !string.IsNullOrWhiteSpace(s))];
    }

    /// <summary>
    /// Splits a long sentence into smaller chunks by clauses or phrases.
    /// </summary>
    private static string[] SplitLongSentence(string sentence, int maxChunkSize)
    {
        var chunks = new List<string>();
        
        var delimiters = new[] { ", ", "; ", ": ", " and ", " but ", " or ", " - " };
        
        var parts = new List<string> { sentence };
        
        foreach (var delimiter in delimiters)
        {
            var newParts = new List<string>();
            foreach (var part in parts)
            {
                if (part.Length > maxChunkSize)
                {
                    newParts.AddRange(part.Split([delimiter], StringSplitOptions.None));
                }
                else
                {
                    newParts.Add(part);
                }
            }
            parts = newParts;
        }

        var currentChunk = new StringBuilder();
        
        foreach (var part in parts)
        {
            if (currentChunk.Length + part.Length > maxChunkSize && currentChunk.Length > 0)
            {
                chunks.Add(currentChunk.ToString().Trim());
                currentChunk.Clear();
            }
            
            currentChunk.Append(part);
        }

        if (currentChunk.Length > 0)
        {
            chunks.Add(currentChunk.ToString().Trim());
        }

        return [.. chunks.Where(c => !string.IsNullOrWhiteSpace(c))];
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
            .Where(w => !string.IsNullOrWhiteSpace(w) && !Regex.IsMatch(w, @"^\s+$"))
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

    [GeneratedRegex(@"\s+")]
    private static partial Regex Whitespace();
    [GeneratedRegex(@"(\s+|\p{P}+)")]
    private static partial Regex WhitespaceOrPunctuation();
}
