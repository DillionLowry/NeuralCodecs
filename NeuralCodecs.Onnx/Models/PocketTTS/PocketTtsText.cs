using Microsoft.ML.Tokenizers;
using System.Text;

namespace NeuralCodecs.Onnx.Models.PocketTTS;

/// <summary>
/// Normalizes prompts and splits long text into chunks the model can generate.
/// </summary>
internal sealed class PocketTtsText
{
    private readonly SentencePieceTokenizer _tokenizer;
    private readonly PocketTtsBundle _bundle;
    private readonly HashSet<int> _sentenceTokens;
    private readonly HashSet<int> _clauseTokens;

    public PocketTtsText(string tokenizerPath, PocketTtsBundle bundle)
    {
        _bundle = bundle;
        using var stream = File.OpenRead(tokenizerPath);
        _tokenizer = SentencePieceTokenizer.Create(stream, addBeginningOfSentence: false, addEndOfSentence: false);
        _sentenceTokens = [.. Encode(".!...?").Skip(1)];
        _clauseTokens = [.. Encode(",;:").Skip(1)];
    }

    public int[] Encode(string text) => [.. _tokenizer.EncodeToIds(text)];

    /// <summary>
    /// Returns token IDs for a chunk, applying the prompt rules first.
    /// </summary>
    public long[] Tokenize(string text) => [.. Encode(PreparePrompt(text).Text).Select(id => (long)id)];

    /// <summary>
    /// Applies the model's prompt rules and estimates how many frames to keep after end of speech.
    /// </summary>
    public (string Text, int FramesAfterEos) PreparePrompt(string text)
    {
        text = text.Trim();
        if (text.Length == 0)
            throw new ArgumentException("Text cannot be empty.", nameof(text));

        text = text.Replace("\n", " ").Replace("\r", " ").Replace("  ", " ");
        if (_bundle.RemoveSemicolons)
            text = text.Replace(";", ",");

        var framesAfterEos = WordCount(text) <= 4 ? 3 : 1;

        var first = Rune.GetRuneAt(text, 0);
        if (!Rune.IsUpper(first))
            text = Rune.ToUpperInvariant(first) + text[first.Utf16SequenceLength..];

        if (Rune.TryGetRuneAt(text, text.Length - 1, out var last) ? Rune.IsLetterOrDigit(last) : EndsWithLetterOrDigit(text))
            text += ".";

        if (_bundle.PadWithSpacesForShortInputs && WordCount(text) < 5)
            text = new string(' ', 8) + text;

        return (text, framesAfterEos);
    }

    /// <summary>
    /// Groups sentences into chunks of at most the bundle's token limit where punctuation allows it.
    /// </summary>
    public List<string> SplitIntoChunks(string text)
    {
        var tokens = Encode(PreparePrompt(text).Text.Trim());
        var refined = new List<(int Count, string Text)>();

        foreach (var (count, segment) in Segments(tokens, _sentenceTokens))
        {
            if (count <= _bundle.MaxTokensPerChunk)
            {
                refined.Add((count, segment));
                continue;
            }

            var clauses = Segments(Encode(segment.Trim()), _clauseTokens);
            if (clauses.Count > 1)
                refined.AddRange(clauses);
            else
                refined.Add((count, segment));
        }

        var chunks = new List<string>();
        var current = "";
        var currentCount = 0;
        foreach (var (count, segment) in refined)
        {
            if (current.Length == 0)
            {
                current = segment;
                currentCount = count;
            }
            else if (currentCount + count > _bundle.MaxTokensPerChunk)
            {
                chunks.Add(current.Trim());
                current = segment;
                currentCount = count;
            }
            else
            {
                current += " " + segment;
                currentCount += count;
            }
        }

        if (current.Length > 0)
            chunks.Add(current.Trim());
        return chunks;
    }

    private List<(int Count, string Text)> Segments(int[] tokens, HashSet<int> boundaries)
    {
        var indices = new List<int> { 0 };
        var previousWasBoundary = false;
        for (var i = 0; i < tokens.Length; i++)
        {
            if (boundaries.Contains(tokens[i]))
            {
                previousWasBoundary = true;
            }
            else
            {
                if (previousWasBoundary)
                    indices.Add(i);
                previousWasBoundary = false;
            }
        }
        indices.Add(tokens.Length);

        var segments = new List<(int, string)>(indices.Count - 1);
        for (var i = 0; i < indices.Count - 1; i++)
        {
            var slice = tokens[indices[i]..indices[i + 1]];
            segments.Add((slice.Length, _tokenizer.Decode(slice)));
        }
        return segments;
    }

    private static int WordCount(string text) =>
        text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length;

    private static bool EndsWithLetterOrDigit(string text) =>
        text.Length >= 2 && Rune.TryGetRuneAt(text, text.Length - 2, out var rune) && Rune.IsLetterOrDigit(rune);
}