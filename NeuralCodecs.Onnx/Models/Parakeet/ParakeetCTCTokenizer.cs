using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.Parakeet;

/// <summary>
/// Token information result.
/// </summary>
public readonly struct TokenInfo
{
    public int TotalTokens { get; init; }
    public Dictionary<string, int> SpecialTokenCounts { get; init; }
}

/// <summary>
/// Parakeet CTC tokenizer implementation based on the actual tokenizer.json format.
/// Handles SentencePiece BPE tokenization for the Parakeet CTC ASR model.
/// </summary>
public class ParakeetCTCTokenizer : IDisposable
{
    // Special tokens from tokenizer.json
    public const string UnkToken = "<unk>";
    public const string PadToken = "<pad>";
    public const string SpacePrefix = "▁";  // SentencePiece space prefix

    // Token IDs from tokenizer.json
    public const int UnkTokenId = 0;
    public const int PadTokenId = 1024;  // CTC blank token

    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<int, string> _reverseVocab;
    private readonly Dictionary<string, int> _addedTokens;
    private readonly (string, string)[] _merges; // Array for better locality
    private readonly Regex _preTokenizeRegex;
    private readonly Regex _whitespaceRegex;
    private readonly ArrayPool<int> _intArrayPool;
    private readonly ArrayPool<char> _charArrayPool;
    
    public int VocabSize => _vocab.Count;
    public int BlankTokenId => PadTokenId;  // CTC uses pad as blank
    public int UnknownTokenId => UnkTokenId;
    
    /// <summary>
    /// Initializes the tokenizer from tokenizer.json file.
    /// </summary>
    /// <param name="tokenizerJsonPath">Path to tokenizer.json file</param>
    public ParakeetCTCTokenizer(string tokenizerJsonPath)
    {
        if (!File.Exists(tokenizerJsonPath))
            throw new FileNotFoundException($"Tokenizer file not found: {tokenizerJsonPath}");

        var tokenizerData = LoadTokenizerJson(tokenizerJsonPath);
        
        _vocab = new Dictionary<string, int>();
        _reverseVocab = new Dictionary<int, string>();
        _addedTokens = new Dictionary<string, int>();
        _intArrayPool = ArrayPool<int>.Shared;
        _charArrayPool = ArrayPool<char>.Shared;

        // Load vocabulary and components
        LoadVocabulary(tokenizerData);
        LoadAddedTokens(tokenizerData);
        _merges = LoadMergeRules(tokenizerData);
        
        // Create pre-tokenization regex for SentencePiece
        // This handles word boundaries and adds space prefixes
        _preTokenizeRegex = new Regex(@"\S+", RegexOptions.Compiled);
        _whitespaceRegex = new Regex(@"\s+", RegexOptions.Compiled);

    }

    /// <summary>
    /// Loads tokenizer configuration from JSON file.
    /// </summary>
    private JsonDocument LoadTokenizerJson(string path)
    {
        var json = File.ReadAllText(path);
        return JsonDocument.Parse(json);
    }

    /// <summary>
    /// Loads the vocabulary from tokenizer data.
    /// </summary>
    private void LoadVocabulary(JsonDocument tokenizerData)
    {
        if (tokenizerData.RootElement.TryGetProperty("model", out var model) &&
            model.TryGetProperty("vocab", out var vocabElement))
        {
            foreach (var kvp in vocabElement.EnumerateObject())
            {
                var token = kvp.Name;
                var id = kvp.Value.GetInt32();
                _vocab[token] = id;
                _reverseVocab[id] = token;
            }
        }
        else
        {
            throw new InvalidOperationException("Could not find vocabulary in tokenizer.json");
        }
    }

    /// <summary>
    /// Loads added tokens (special tokens) from tokenizer data.
    /// </summary>
    private void LoadAddedTokens(JsonDocument tokenizerData)
    {
        if (tokenizerData.RootElement.TryGetProperty("added_tokens", out var addedTokensElement))
        {
            foreach (var tokenElement in addedTokensElement.EnumerateArray())
            {
                if (tokenElement.TryGetProperty("content", out var contentElement) &&
                    tokenElement.TryGetProperty("id", out var idElement))
                {
                    var content = contentElement.GetString() ?? "";
                    var id = idElement.GetInt32();
                    
                    _addedTokens[content] = id;
                    // Don't overwrite existing vocab entries
                    if (!_vocab.ContainsKey(content))
                    {
                        _vocab[content] = id;
                        _reverseVocab[id] = content;
                    }
                }
            }
        }
    }

    /// <summary>
    /// Loads BPE merge rules from tokenizer data.
    /// </summary>
    private (string, string)[] LoadMergeRules(JsonDocument tokenizerData)
    {
        var mergesList = new List<(string, string)>();
        
        if (tokenizerData.RootElement.TryGetProperty("model", out var model) &&
            model.TryGetProperty("merges", out var mergesElement))
        {
            foreach (var merge in mergesElement.EnumerateArray())
            {
                // Newer tokenizers exports store each merge as a [left, right] pair.
                if (merge.ValueKind == JsonValueKind.Array)
                {
                    if (merge.GetArrayLength() == 2)
                        mergesList.Add((merge[0].GetString() ?? "", merge[1].GetString() ?? ""));
                    continue;
                }

                var mergeRule = merge.GetString();
                if (!string.IsNullOrEmpty(mergeRule))
                {
                    var parts = mergeRule.Split(' ', 2);
                    if (parts.Length == 2)
                    {
                        mergesList.Add((parts[0], parts[1]));
                    }
                }
            }
        }
        
        return mergesList.ToArray();
    }

    /// <summary>
    /// Normalizes text for ASR processing.
    /// Converts to lowercase and handles punctuation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public string NormalizeText(string text)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        // Use span-based operations for efficiency
        return NormalizeTextSpan(text.AsSpan());
    }

    /// <summary>
    /// Normalizes text using span-based operations for efficiency.
    /// </summary>
    private string NormalizeTextSpan(ReadOnlySpan<char> text)
    {
        // Rent buffer from pool
        var buffer = _charArrayPool.Rent(text.Length * 2); // Extra space for potential expansion
        
        try
        {
            int written = 0;
            
            // Convert to lowercase inline
            for (int i = 0; i < text.Length; i++)
            {
                char c = text[i];
                char lower = char.ToLowerInvariant(c);
                
                // Apply punctuation normalization inline
                char normalized = NormalizePunctuationChar(lower);
                
                if (normalized != '\0')
                {
                    buffer[written++] = normalized;
                }
            }
            
            // Apply Unicode NFKC normalization and collapse spaces
            var intermediate = new string(buffer, 0, written);
            intermediate = intermediate.Normalize(NormalizationForm.FormKC);
            intermediate = _whitespaceRegex.Replace(intermediate, " ").Trim();
            
            return intermediate;
        }
        finally
        {
            _charArrayPool.Return(buffer);
        }
    }

    /// <summary>
    /// Normalizes a single punctuation character. Returns '\0' to skip the character.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private char NormalizePunctuationChar(char c)
    {
        return c switch
        {
            '\u201C' or '\u201D' => ' ',  // Quotes -> space
            '\u2018' or '\u2019' => '\'', // Single quotes
            '\u2013' or '\u2014' => '-',  // Dashes
            '\u2026' => '.',              // Ellipsis -> period
            '"' or '(' or ')' or '[' or ']' or '{' or '}' or ':' or ';' or '!' or '?' => ' ',
            _ => c
        };
    }

    /// <summary>
    /// Encodes text to token IDs using SentencePiece BPE.
    /// </summary>
    /// <param name="text">Input text to encode</param>
    /// <param name="output">Output buffer to write token IDs. If null, a new array is allocated.</param>
    /// <returns>Number of tokens written</returns>
    public int Encode(string text, Span<int> output)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrEmpty(text))
            return 0;

        // Normalize text
        text = NormalizeText(text);

        // Apply SentencePiece pre-tokenization (add space prefix to words)
        Span<Range> wordRanges = stackalloc Range[128]; // Stack allocate for small inputs
        int wordCount = text.AsSpan().Split(wordRanges, ' ', StringSplitOptions.RemoveEmptyEntries);
        
        int tokenCount = 0;
        var tempList = new List<int>(wordCount * 4); // Temporary list for variable-length output

        for (int i = 0; i < wordCount; i++)
        {
            var wordSpan = text.AsSpan(wordRanges[i]);
            if (wordSpan.IsEmpty || wordSpan.IsWhiteSpace())
                continue;

            // Add space prefix and encode
            var prefixedWord = string.Concat(SpacePrefix, wordSpan);
            EncodeWord(prefixedWord, tempList);
        }

        // Copy to output span
        tokenCount = Math.Min(tempList.Count, output.Length);
        for (int i = 0; i < tokenCount; i++)
        {
            output[i] = tempList[i];
        }

        return tempList.Count;
    }

    /// <summary>
    /// Encodes text to token IDs using SentencePiece BPE (allocating version).
    /// </summary>
    /// <param name="text">Input text to encode</param>
    /// <returns>Array of token IDs</returns>
    public int[] Encode(string text)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrEmpty(text))
            return Array.Empty<int>();

        // Normalize text
        text = NormalizeText(text);

        // Apply SentencePiece pre-tokenization (add space prefix to words)
        Span<Range> wordRanges = stackalloc Range[128]; // Stack allocate for small inputs
        int wordCount = text.AsSpan().Split(wordRanges, ' ', StringSplitOptions.RemoveEmptyEntries);
        
        // Use list with initial capacity to avoid resizing
        var tokenIds = new List<int>(wordCount * 4); // Rough estimate

        for (int i = 0; i < wordCount; i++)
        {
            var wordSpan = text.AsSpan(wordRanges[i]);
            if (wordSpan.IsEmpty || wordSpan.IsWhiteSpace())
                continue;

            // Add space prefix and encode
            var prefixedWord = string.Concat(SpacePrefix, wordSpan);
            EncodeWord(prefixedWord, tokenIds);
        }

        return tokenIds.ToArray();
    }

    /// <summary>
    /// Tries to encode text into a pre-allocated buffer.
    /// </summary>
    /// <param name="text">Input text to encode</param>
    /// <param name="output">Output buffer for token IDs</param>
    /// <param name="tokensWritten">Number of tokens written to the buffer</param>
    /// <returns>True if all tokens fit in the buffer, false if truncated</returns>
    public bool TryEncode(string text, Span<int> output, out int tokensWritten)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        tokensWritten = 0;
        
        if (string.IsNullOrEmpty(text) || output.IsEmpty)
            return true;

        // Normalize text
        text = NormalizeText(text);

        // Apply SentencePiece pre-tokenization
        Span<Range> wordRanges = stackalloc Range[128];
        int wordCount = text.AsSpan().Split(wordRanges, ' ', StringSplitOptions.RemoveEmptyEntries);
        
        var tempList = new List<int>(Math.Min(wordCount * 4, output.Length));

        for (int i = 0; i < wordCount; i++)
        {
            var wordSpan = text.AsSpan(wordRanges[i]);
            if (wordSpan.IsEmpty || wordSpan.IsWhiteSpace())
                continue;

            var prefixedWord = string.Concat(SpacePrefix, wordSpan);
            EncodeWord(prefixedWord, tempList);
            
            // Check if we're exceeding the buffer
            if (tempList.Count > output.Length)
                break;
        }

        // Copy what fits
        tokensWritten = Math.Min(tempList.Count, output.Length);
        for (int i = 0; i < tokensWritten; i++)
        {
            output[i] = tempList[i];
        }

        return tempList.Count <= output.Length;
    }

    /// <summary>
    /// Encodes multiple texts in batch for better performance.
    /// </summary>
    /// <param name="texts">Texts to encode</param>
    /// <returns>Array of token ID arrays</returns>
    public int[][] EncodeBatch(ReadOnlySpan<string> texts)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var results = new int[texts.Length][];
        
        for (int i = 0; i < texts.Length; i++)
        {
            results[i] = Encode(texts[i]);
        }
        
        return results;
    }

    /// <summary>
    /// Encodes multiple texts in batch for better performance (list overload).
    /// </summary>
    public int[][] EncodeBatch(IReadOnlyList<string> texts)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var results = new int[texts.Count][];
        
        for (int i = 0; i < texts.Count; i++)
        {
            results[i] = Encode(texts[i]);
        }
        
        return results;
    }

    /// <summary>
    /// Encodes a single word (with space prefix) to token IDs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void EncodeWord(string word, List<int> output)
    {
        // Check if word exists in vocabulary as-is
        if (_vocab.TryGetValue(word, out var directTokenId))
        {
            output.Add(directTokenId);
            return;
        }

        // Apply BPE
        var bpeTokens = ApplyBpe(word);
        foreach (var token in bpeTokens)
        {
            if (_vocab.TryGetValue(token, out var tokenId))
            {
                output.Add(tokenId);
            }
            else
            {
                output.Add(UnkTokenId);
            }
        }
    }

    /// <summary>
    /// Applies BPE encoding to a single token.
    /// </summary>
    private List<string> ApplyBpe(string token)
    {
        if (token.Length <= 1)
            return new List<string> { token };

        // Check if token exists in vocabulary as-is (common for space-prefixed words)
        if (_vocab.ContainsKey(token))
            return new List<string> { token };

        // Start with character-level segmentation
        var word = new List<string>(token.Length);
        foreach (char c in token)
        {
            word.Add(char.ToString(c)); // Use char.ToString for better performance
        }

        // Apply BPE merges with optimized pair tracking
        while (word.Count > 1)
        {
            var bestMergeIndex = FindBestMergeIndexFast(word);
            if (bestMergeIndex < 0)
                break;

            // Apply the merge in-place
            var merge = _merges[bestMergeIndex];
            MergeTokensInPlace(word, merge);
        }

        return word;
    }

    /// <summary>
    /// Finds the best merge index by checking word pairs directly against merges.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int FindBestMergeIndexFast(List<string> word)
    {
        int bestIndex = int.MaxValue;

        // For each adjacent pair in word, find its position in merges
        for (int i = 0; i < word.Count - 1; i++)
        {
            var first = word[i];
            var second = word[i + 1];

            // Linear search through merges (still cache-friendly)
            for (int mergeIdx = 0; mergeIdx < bestIndex && mergeIdx < _merges.Length; mergeIdx++)
            {
                ref readonly var merge = ref _merges[mergeIdx];
                if (merge.Item1 == first && merge.Item2 == second)
                {
                    bestIndex = mergeIdx;
                    break; // Found earliest merge for this pair
                }
            }
        }

        return bestIndex == int.MaxValue ? -1 : bestIndex;
    }

    /// <summary>
    /// Applies a merge in-place to reduce allocations.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void MergeTokensInPlace(List<string> word, (string first, string second) merge)
    {
        for (int i = 0; i < word.Count - 1; )
        {
            if (word[i] == merge.first && word[i + 1] == merge.second)
            {
                // Merge and remove second element
                word[i] = string.Concat(word[i], word[i + 1]);
                word.RemoveAt(i + 1);
                // Don't increment i, check same position again
            }
            else
            {
                i++;
            }
        }
    }

    /// <summary>
    /// Decodes token IDs back to text using spans (primary optimized method).
    /// </summary>
    public string Decode(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokenIds.IsEmpty)
            return string.Empty;

        // Pre-calculate approximate capacity to avoid reallocation
        int estimatedLength = 0;
        foreach (var tokenId in tokenIds)
        {
            if (_reverseVocab.TryGetValue(tokenId, out var token))
            {
                if (!skipSpecialTokens || !_addedTokens.ContainsKey(token))
                {
                    estimatedLength += token.Length;
                }
            }
        }

        var sb = new StringBuilder(estimatedLength);
        
        foreach (var tokenId in tokenIds)
        {
            if (_reverseVocab.TryGetValue(tokenId, out var token))
            {
                // Skip special tokens if requested
                if (skipSpecialTokens && _addedTokens.ContainsKey(token))
                    continue;

                sb.Append(token);
            }
        }

        // Post-process: remove space prefixes and restore spaces
        var text = sb.ToString();
        text = text.Replace(SpacePrefix, " ");
        
        // Clean up extra spaces
        text = _whitespaceRegex.Replace(text, " ").Trim();
        
        return text;
    }

    /// <summary>
    /// Decodes token IDs back to text (array overload).
    /// </summary>
    /// <param name="tokenIds">Array of token IDs</param>
    /// <param name="skipSpecialTokens">Whether to skip special tokens</param>
    /// <returns>Decoded text</returns>
    public string Decode(int[] tokenIds, bool skipSpecialTokens = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Decode(tokenIds.AsSpan(), skipSpecialTokens);
    }

    /// <summary>
    /// Decodes a sequence of logits using CTC decoding with optimized argmax.
    /// This is the main method for CTC ASR models.
    /// </summary>
    /// <param name="logits">Logits tensor [time_steps, vocab_size]</param>
    /// <param name="inputLengths">Actual lengths of each sequence</param>
    /// <returns>Decoded text</returns>
    public string DecodeCTC(float[,] logits, int[]? inputLengths = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int timeSteps = logits.GetLength(0);
        int vocabSize = logits.GetLength(1);
        
        // Rent array from pool for path storage
        var path = _intArrayPool.Rent(timeSteps);
        
        try
        {
            // Greedy decoding: select best token at each timestep
            // Process row by row for better cache locality
            for (int t = 0; t < timeSteps; t++)
            {
                int bestToken = 0;
                float bestScore = logits[t, 0];
                
                // Unroll first few iterations for common vocab sizes
                int v = 1;
                if (vocabSize >= 4)
                {
                    for (; v < Math.Min(4, vocabSize); v++)
                    {
                        float score = logits[t, v];
                        if (score > bestScore)
                        {
                            bestScore = score;
                            bestToken = v;
                        }
                    }
                }
                
                // Continue with remaining
                for (; v < vocabSize; v++)
                {
                    float score = logits[t, v];
                    if (score > bestScore)
                    {
                        bestScore = score;
                        bestToken = v;
                    }
                }
                
                path[t] = bestToken;
            }

            // Apply CTC decoding rules
            return DecodeCTCPath(path.AsSpan(0, timeSteps));
        }
        finally
        {
            _intArrayPool.Return(path);
        }
    }

    /// <summary>
    /// Decodes multiple CTC sequences in batch for better performance.
    /// </summary>
    /// <param name="logitsBatch">Array of logits tensors</param>
    /// <returns>Array of decoded texts</returns>
    public string[] DecodeCTCBatch(float[][,] logitsBatch)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var results = new string[logitsBatch.Length];
        
        for (int i = 0; i < logitsBatch.Length; i++)
        {
            results[i] = DecodeCTC(logitsBatch[i]);
        }
        
        return results;
    }

    /// <summary>
    /// Applies CTC decoding rules to a path of token IDs.
    /// </summary>
    public string DecodeCTCPath(int[] path)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return DecodeCTCPath(path.AsSpan());
    }

    /// <summary>
    /// Applies CTC decoding rules to a path of token IDs using spans.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public string DecodeCTCPath(ReadOnlySpan<int> path)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (path.IsEmpty)
            return string.Empty;

        // Rent array for collapsed tokens
        var tokens = _intArrayPool.Rent(path.Length);
        int tokenCount = 0;

        try
        {
            int previousToken = -1;

            // Step 1: Remove consecutive duplicates and blank tokens
            foreach (var token in path)
            {
                if (token != previousToken && token != PadTokenId)
                {
                    tokens[tokenCount++] = token;
                }
                previousToken = token;
            }

            // Step 2: Convert to text
            return Decode(tokens.AsSpan(0, tokenCount), skipSpecialTokens: true);
        }
        finally
        {
            _intArrayPool.Return(tokens);
        }
    }

    /// <summary>
    /// Gets token information for debugging.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TokenInfo GetTokenInfo(int[] tokenIds)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GetTokenInfo(tokenIds.AsSpan());
    }

    /// <summary>
    /// Gets token information for debugging using spans.
    /// </summary>
    public TokenInfo GetTokenInfo(ReadOnlySpan<int> tokenIds)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var specialTokenCounts = new Dictionary<string, int>();
        
        foreach (var tokenId in tokenIds)
        {
            if (_reverseVocab.TryGetValue(tokenId, out var token) &&
                _addedTokens.ContainsKey(token))
            {
                ref var count = ref CollectionsMarshal.GetValueRefOrAddDefault(specialTokenCounts, token, out _);
                count++;
            }
        }

        return new TokenInfo 
        { 
            TotalTokens = tokenIds.Length, 
            SpecialTokenCounts = specialTokenCounts 
        };
    }

    /// <summary>
    /// Validates if a token ID is valid.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsValidTokenId(int tokenId)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _reverseVocab.ContainsKey(tokenId);
    }

    /// <summary>
    /// Gets the token string for a given ID.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public string? GetTokenString(int tokenId)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _reverseVocab.GetValueOrDefault(tokenId);
    }

    /// <summary>
    /// Gets the token ID for a given string.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int? GetTokenId(string token)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _vocab.TryGetValue(token, out var id) ? id : null;
    }

    /// <summary>
    /// Creates a simple vocabulary for testing when tokenizer.json is not available.
    /// </summary>
    public static ParakeetCTCTokenizer CreateTestTokenizer()
    {
        // This creates a minimal character-level tokenizer for testing
        const string chars = "abcdefghijklmnopqrstuvwxyz0123456789.,!?-' ";
        var charsSpan = chars.AsSpan();
        
        // Pre-allocate dictionaries with known capacity
        var testVocab = new Dictionary<string, int>(3 + chars.Length * 2);
        var testReverse = new Dictionary<int, string>(3 + chars.Length * 2);
        
        // Add special tokens
        testVocab[UnkToken] = UnkTokenId;
        testVocab[PadToken] = PadTokenId;
        testReverse[UnkTokenId] = UnkToken;
        testReverse[PadTokenId] = PadToken;
        
        // Add space prefix
        testVocab[SpacePrefix] = 2;
        testReverse[2] = SpacePrefix;
        
        // Add common English characters and space-prefixed characters
        int tokenId = 3;
        
        foreach (char c in charsSpan)
        {
            var charStr = c.ToString();
            var spaceCharStr = string.Concat(SpacePrefix, charStr);
            
            if (!testVocab.ContainsKey(charStr))
            {
                testVocab[charStr] = tokenId;
                testReverse[tokenId] = charStr;
                tokenId++;
            }
            
            if (!testVocab.ContainsKey(spaceCharStr))
            {
                testVocab[spaceCharStr] = tokenId;
                testReverse[tokenId] = spaceCharStr;
                tokenId++;
            }
        }
        
        return new ParakeetCTCTokenizer(testVocab, testReverse);
    }
    
    /// <summary>
    /// Private constructor for test tokenizer.
    /// </summary>
    private ParakeetCTCTokenizer(Dictionary<string, int> vocab, Dictionary<int, string> reverseVocab)
    {
        _vocab = vocab;
        _reverseVocab = reverseVocab;
        _addedTokens = new Dictionary<string, int>
        {
            [UnkToken] = UnkTokenId,
            [PadToken] = PadTokenId
        };
        _merges = Array.Empty<(string, string)>();
        _preTokenizeRegex = new Regex(@"\S+", RegexOptions.Compiled);
        _whitespaceRegex = new Regex(@"\s+", RegexOptions.Compiled);
        _intArrayPool = ArrayPool<int>.Shared;
        _charArrayPool = ArrayPool<char>.Shared;
    }

    private bool _disposed;

    /// <summary>Marks the tokenizer as disposed. It holds no unmanaged resources.</summary>
    public void Dispose()
    {
        _disposed = true;
        GC.SuppressFinalize(this);
    }
}