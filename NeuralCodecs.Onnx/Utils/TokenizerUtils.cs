using System;
using System.Buffers;
using System.Collections.Frozen;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Shared tokenization utilities and optimizations for TTS and NLP models.
/// Provides high-performance text preprocessing, BPE operations, and caching.
/// </summary>
public static class TokenizerUtils
{
    private static readonly ArrayPool<int> TokenPool = ArrayPool<int>.Shared;
    private static readonly ArrayPool<char> CharPool = ArrayPool<char>.Shared;

    // Common unicode normalization cache (NFKD is expensive)
    private static readonly Dictionary<string, string> NormalizationCache = new(1024);
    private static readonly object CacheLock = new();
    private const int MaxCacheSize = 2048;

    /// <summary>
    /// Fast vocabulary lookup using FrozenDictionary for .NET 8+ (optimized for read-only access).
    /// </summary>
    public static FrozenDictionary<string, int> CreateFrozenVocabulary(Dictionary<string, int> vocab)
    {
        return vocab.ToFrozenDictionary();
    }

    /// <summary>
    /// Normalizes text with caching for common strings (NFKD normalization).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string NormalizeWithCache(string text)
    {
        if (string.IsNullOrEmpty(text))
            return text;

        // Check cache first (lock-free read for common case)
        if (NormalizationCache.TryGetValue(text, out var cached))
            return cached;

        // Perform normalization
        var normalized = text.Normalize(NormalizationForm.FormKD);

        // Add to cache if not too large
        if (text.Length < 100) // Only cache short strings
        {
            lock (CacheLock)
            {
                if (NormalizationCache.Count < MaxCacheSize && !NormalizationCache.ContainsKey(text))
                {
                    NormalizationCache[text] = normalized;
                }
            }
        }

        return normalized;
    }

    /// <summary>
    /// Batch tokenization with parallel processing for multiple texts.
    /// </summary>
    public static long[][] EncodeBatchParallel(
        string[] texts,
        Func<string, long[]> encodeFn,
        int maxDegreeOfParallelism = -1)
    {
        var options = new ParallelOptions
        {
            MaxDegreeOfParallelism = maxDegreeOfParallelism == -1 
                ? Environment.ProcessorCount 
                : maxDegreeOfParallelism
        };

        var results = new long[texts.Length][];

        Parallel.For(0, texts.Length, options, i =>
        {
            results[i] = encodeFn(texts[i]);
        });

        return results;
    }

    /// <summary>
    /// Efficient BPE token merging using priority queue for merge rule ordering.
    /// </summary>
    public static List<string> ApplyBpeMerges(
        List<string> tokens,
        IReadOnlyDictionary<(string, string), int> mergeRules)
    {
        if (tokens.Count < 2)
            return tokens;

        while (true)
        {
            // Find the best merge (lowest priority index)
            int bestIdx = -1;
            int bestPriority = int.MaxValue;
            (string, string) bestPair = default;

            for (int i = 0; i < tokens.Count - 1; i++)
            {
                var pair = (tokens[i], tokens[i + 1]);
                if (mergeRules.TryGetValue(pair, out int priority) && priority < bestPriority)
                {
                    bestIdx = i;
                    bestPriority = priority;
                    bestPair = pair;
                }
            }

            if (bestIdx == -1)
                break; // No more merges possible

            // Perform the merge
            var merged = bestPair.Item1 + bestPair.Item2;
            tokens[bestIdx] = merged;
            tokens.RemoveAt(bestIdx + 1);
        }

        return tokens;
    }

    /// <summary>
    /// Strips SSML tags from text for plain text processing.
    /// </summary>
    private static readonly Regex SsmlTagRegex = new(@"<[^>]+>", RegexOptions.Compiled);
    
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string StripSsmlTags(string text)
    {
        return SsmlTagRegex.Replace(text, "");
    }

    /// <summary>
    /// Normalizes punctuation (smart quotes, ellipsis, etc.) to ASCII equivalents.
    /// </summary>
    public static string NormalizePunctuation(string text)
    {
        var sb = new StringBuilder(text.Length);

        foreach (char c in text)
        {
            sb.Append(c switch
            {
                '\u2018' or '\u2019' or '\u201B' => '\'', // Smart single quotes
                '\u201C' or '\u201D' or '\u201F' => '"',  // Smart double quotes
                '\u2013' or '\u2014' => '-',              // En dash, em dash
                '\u2026' => "...",                        // Ellipsis
                '\u00A0' => ' ',                          // Non-breaking space
                _ => c
            });
        }

        return sb.ToString();
    }

    /// <summary>
    /// Cleans and normalizes text for TTS: SSML removal, punctuation normalization, whitespace cleanup.
    /// </summary>
    public static string CleanTextForTts(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return string.Empty;

        // Strip SSML tags
        text = StripSsmlTags(text);

        // Normalize punctuation
        text = NormalizePunctuation(text);

        // Normalize unicode
        text = NormalizeWithCache(text);

        // Clean multiple spaces
        text = Regex.Replace(text, @"\s+", " ");

        // Trim
        text = text.Trim();

        return text;
    }

    /// <summary>
    /// Pads or truncates token sequences to a fixed length.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long[] PadOrTruncate(long[] tokens, int maxLength, long padTokenId = 0)
    {
        if (tokens.Length == maxLength)
            return tokens;

        if (tokens.Length > maxLength)
        {
            // Truncate
            return tokens.AsSpan(0, maxLength).ToArray();
        }

        // Pad
        var padded = new long[maxLength];
        tokens.AsSpan().CopyTo(padded);
        padded.AsSpan(tokens.Length).Fill(padTokenId);
        return padded;
    }

    /// <summary>
    /// Creates attention mask (1 for real tokens, 0 for padding).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long[] CreateAttentionMask(long[] tokens, long padTokenId = 0)
    {
        var mask = new long[tokens.Length];
        for (int i = 0; i < tokens.Length; i++)
        {
            mask[i] = tokens[i] != padTokenId ? 1L : 0L;
        }
        return mask;
    }

    /// <summary>
    /// Batch padding for variable-length sequences.
    /// </summary>
    public static (long[][] paddedTokens, long[][] attentionMasks) PadBatch(
        long[][] tokenBatch,
        long padTokenId = 0,
        int? maxLength = null)
    {
        int batchSize = tokenBatch.Length;
        int actualMaxLength = maxLength ?? tokenBatch.Max(t => t.Length);

        var paddedTokens = new long[batchSize][];
        var attentionMasks = new long[batchSize][];

        for (int i = 0; i < batchSize; i++)
        {
            paddedTokens[i] = PadOrTruncate(tokenBatch[i], actualMaxLength, padTokenId);
            attentionMasks[i] = CreateAttentionMask(paddedTokens[i], padTokenId);
        }

        return (paddedTokens, attentionMasks);
    }

    /// <summary>
    /// Rented array wrapper that automatically returns to ArrayPool on disposal.
    /// </summary>
    public sealed class RentedArray<T> : IDisposable
    {
        private T[]? _array;
        private readonly ArrayPool<T> _pool;
        private readonly int _length;

        public T[] Array => _array ?? throw new ObjectDisposedException(nameof(RentedArray<T>));
        public Span<T> Span => _array.AsSpan(0, _length);
        public int Length => _length;

        public RentedArray(int length, ArrayPool<T>? pool = null)
        {
            _pool = pool ?? ArrayPool<T>.Shared;
            _length = length;
            _array = _pool.Rent(length);
        }

        public void Dispose()
        {
            if (_array != null)
            {
                _pool.Return(_array);
                _array = null;
            }
        }
    }

    /// <summary>
    /// Rents a token array from the pool for temporary tokenization work.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static RentedArray<int> RentTokenArray(int minimumLength)
    {
        return new RentedArray<int>(minimumLength, TokenPool);
    }

    /// <summary>
    /// Rents a char array from the pool for temporary text processing.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static RentedArray<char> RentCharArray(int minimumLength)
    {
        return new RentedArray<char>(minimumLength, CharPool);
    }

    /// <summary>
    /// Converts byte array to UTF-8 string with error handling.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string BytesToUtf8String(ReadOnlySpan<byte> bytes)
    {
        try
        {
            return Encoding.UTF8.GetString(bytes);
        }
        catch
        {
            // Fallback with replacement character for invalid UTF-8
            return Encoding.UTF8.GetString(bytes.ToArray())
                .Replace("\uFFFD", "?");
        }
    }

    /// <summary>
    /// Splits text into sentences using common delimiters (multilingual support).
    /// </summary>
    private static readonly Regex SentenceSplitRegex = new(
        @"(?<=[.!?。！？])\s+|(?<=\n)\s*",
        RegexOptions.Compiled);

    public static string[] SplitIntoSentences(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return Array.Empty<string>();

        return SentenceSplitRegex.Split(text)
            .Where(s => !string.IsNullOrWhiteSpace(s))
            .Select(s => s.Trim())
            .ToArray();
    }

    /// <summary>
    /// Counts tokens efficiently without allocating the full token array.
    /// Useful for checking if text exceeds max length before encoding.
    /// </summary>
    public static int EstimateTokenCount(string text, float charsPerToken = 4.0f)
    {
        // Rough estimation: English text averages ~4 characters per token
        // For more accuracy, specific tokenizers should override this
        return (int)Math.Ceiling(text.Length / charsPerToken);
    }

    /// <summary>
    /// Creates position IDs for transformer models (0, 1, 2, ..., n-1).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long[] CreatePositionIds(int length, int startPosition = 0)
    {
        var positions = new long[length];
        for (int i = 0; i < length; i++)
        {
            positions[i] = startPosition + i;
        }
        return positions;
    }

    /// <summary>
    /// Creates position IDs as 2D tensor [batch_size, sequence_length].
    /// </summary>
    public static long[,] CreatePositionIds2D(int batchSize, int sequenceLength, int startPosition = 0)
    {
        var positions = new long[batchSize, sequenceLength];
        for (int b = 0; b < batchSize; b++)
        {
            for (int i = 0; i < sequenceLength; i++)
            {
                positions[b, i] = startPosition + i;
            }
        }
        return positions;
    }

    /// <summary>
    /// Finds the index of a special token in a token sequence.
    /// Returns -1 if not found.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int FindToken(ReadOnlySpan<long> tokens, long targetToken)
    {
        for (int i = 0; i < tokens.Length; i++)
        {
            if (tokens[i] == targetToken)
                return i;
        }
        return -1;
    }

    /// <summary>
    /// Extracts text between two special tokens.
    /// </summary>
    public static long[] ExtractTokensBetween(
        ReadOnlySpan<long> tokens,
        long startToken,
        long endToken,
        bool includeMarkers = false)
    {
        int startIdx = FindToken(tokens, startToken);
        if (startIdx == -1)
            return Array.Empty<long>();

        int endIdx = FindToken(tokens.Slice(startIdx + 1), endToken);
        if (endIdx == -1)
            return Array.Empty<long>();

        endIdx += startIdx + 1; // Adjust to absolute position

        int offset = includeMarkers ? 0 : 1;
        int length = endIdx - startIdx + (includeMarkers ? 1 : -1);

        if (length <= 0)
            return Array.Empty<long>();

        return tokens.Slice(startIdx + offset, length).ToArray();
    }

    /// <summary>
    /// Fast string interning for frequently used tokens to reduce memory.
    /// </summary>
    private static readonly Dictionary<string, string> InternCache = new(512);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string InternToken(string token)
    {
        if (token.Length > 20) // Don't intern long strings
            return token;

        lock (InternCache)
        {
            if (InternCache.TryGetValue(token, out var interned))
                return interned;

            if (InternCache.Count < 1024)
            {
                InternCache[token] = token;
            }

            return token;
        }
    }

    /// <summary>
    /// Clears all caches (useful for testing or when processing different languages).
    /// </summary>
    public static void ClearCaches()
    {
        lock (CacheLock)
        {
            NormalizationCache.Clear();
        }

        lock (InternCache)
        {
            InternCache.Clear();
        }
    }
}
