using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.Parakeet;

/// <summary>
/// Counts tokens and occurrences of special tokens in a sequence.
/// </summary>
public readonly struct TokenInfo
{
    public int TotalTokens { get; init; }
    public Dictionary<string, int> SpecialTokenCounts { get; init; }
}

/// <summary>
/// Loads SentencePiece BPE rules and encodes text for the Parakeet CTC ASR model.
/// </summary>
public class ParakeetCTCTokenizer : IDisposable
{
    public const string UnkToken = "<unk>";

    public const string PadToken = "<pad>";
    public const string SpacePrefix = "▁";

    public const int UnkTokenId = 0;

    public const int PadTokenId = 1024;

    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<int, string> _reverseVocab;
    private readonly Dictionary<string, int> _addedTokens;
    private readonly (string, string)[] _merges;
    private readonly Regex _preTokenizeRegex;
    private readonly Regex _whitespaceRegex;
    private readonly ArrayPool<int> _intArrayPool;
    private readonly ArrayPool<char> _charArrayPool;

    public int VocabSize => _vocab.Count;
    public int BlankTokenId => PadTokenId;
    public int UnknownTokenId => UnkTokenId;

    /// <summary>
    /// Initializes the tokenizer from a tokenizer.json file.
    /// </summary>
    /// <param name="tokenizerJsonPath">Path to the tokenizer.json file.</param>
    public ParakeetCTCTokenizer(string tokenizerJsonPath)
    {
        if (!File.Exists(tokenizerJsonPath))
            throw new FileNotFoundException($"Tokenizer file not found: {tokenizerJsonPath}");

        var tokenizerData = LoadTokenizerJson(tokenizerJsonPath);

        _vocab = [];
        _reverseVocab = [];
        _addedTokens = [];
        _intArrayPool = ArrayPool<int>.Shared;
        _charArrayPool = ArrayPool<char>.Shared;

        LoadVocabulary(tokenizerData);
        LoadAddedTokens(tokenizerData);
        _merges = LoadMergeRules(tokenizerData);

        _preTokenizeRegex = new Regex(@"\S+", RegexOptions.Compiled);
        _whitespaceRegex = new Regex(@"\s+", RegexOptions.Compiled);
    }

    private JsonDocument LoadTokenizerJson(string path)
    {
        var json = File.ReadAllText(path);
        return JsonDocument.Parse(json);
    }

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
                    if (!_vocab.ContainsKey(content))
                    {
                        _vocab[content] = id;
                        _reverseVocab[id] = content;
                    }
                }
            }
        }
    }

    private (string, string)[] LoadMergeRules(JsonDocument tokenizerData)
    {
        var mergesList = new List<(string, string)>();

        if (tokenizerData.RootElement.TryGetProperty("model", out var model) &&
            model.TryGetProperty("merges", out var mergesElement))
        {
            foreach (var merge in mergesElement.EnumerateArray())
            {
                // Merge entries can be an array pair or a space-separated string.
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

        return [.. mergesList];
    }

    /// <summary>
    /// Converts text to lowercase and normalizes punctuation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public string NormalizeText(string text)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        return NormalizeTextSpan(text.AsSpan());
    }

    private string NormalizeTextSpan(ReadOnlySpan<char> text)
    {
        var buffer = _charArrayPool.Rent(text.Length * 2);

        try
        {
            int written = 0;

            for (int i = 0; i < text.Length; i++)
            {
                char c = text[i];
                char lower = char.ToLowerInvariant(c);

                char normalized = NormalizePunctuationChar(lower);

                if (normalized != '\0')
                {
                    buffer[written++] = normalized;
                }
            }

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

        text = NormalizeText(text);

        Span<Range> wordRanges = stackalloc Range[128];
        int wordCount = text.AsSpan().Split(wordRanges, ' ', StringSplitOptions.RemoveEmptyEntries);

        int tokenCount = 0;
        var tempList = new List<int>(wordCount * 4);

        for (int i = 0; i < wordCount; i++)
        {
            var wordSpan = text.AsSpan(wordRanges[i]);
            if (wordSpan.IsEmpty || wordSpan.IsWhiteSpace())
                continue;

            var prefixedWord = string.Concat(SpacePrefix, wordSpan);
            EncodeWord(prefixedWord, tempList);
        }

        tokenCount = Math.Min(tempList.Count, output.Length);
        for (int i = 0; i < tokenCount; i++)
        {
            output[i] = tempList[i];
        }

        return tempList.Count;
    }

    /// <summary>
    /// Encodes text to token IDs and allocates the result array.
    /// </summary>
    /// <param name="text">Input text to encode</param>
    /// <returns>Array of token IDs</returns>
    public int[] Encode(string text)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrEmpty(text))
            return [];

        text = NormalizeText(text);

        Span<Range> wordRanges = stackalloc Range[128];
        int wordCount = text.AsSpan().Split(wordRanges, ' ', StringSplitOptions.RemoveEmptyEntries);

        var tokenIds = new List<int>(wordCount * 4);

        for (int i = 0; i < wordCount; i++)
        {
            var wordSpan = text.AsSpan(wordRanges[i]);
            if (wordSpan.IsEmpty || wordSpan.IsWhiteSpace())
                continue;

            var prefixedWord = string.Concat(SpacePrefix, wordSpan);
            EncodeWord(prefixedWord, tokenIds);
        }

        return [.. tokenIds];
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

        text = NormalizeText(text);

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

            if (tempList.Count > output.Length)
                break;
        }

        tokensWritten = Math.Min(tempList.Count, output.Length);
        for (int i = 0; i < tokensWritten; i++)
        {
            output[i] = tempList[i];
        }

        return tempList.Count <= output.Length;
    }

    /// <summary>
    /// Encodes multiple texts.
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
    /// Encodes multiple texts from a list.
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
        if (_vocab.TryGetValue(word, out var directTokenId))
        {
            output.Add(directTokenId);
            return;
        }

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
            return [token];

        if (_vocab.ContainsKey(token))
            return [token];

        var word = new List<string>(token.Length);
        foreach (char c in token)
        {
            word.Add(char.ToString(c));
        }

        while (word.Count > 1)
        {
            var bestMergeIndex = FindBestMergeIndexFast(word);
            if (bestMergeIndex < 0)
                break;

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

        for (int i = 0; i < word.Count - 1; i++)
        {
            var first = word[i];
            var second = word[i + 1];

            // Linear search through merges
            for (int mergeIdx = 0; mergeIdx < bestIndex && mergeIdx < _merges.Length; mergeIdx++)
            {
                ref readonly var merge = ref _merges[mergeIdx];
                if (merge.Item1 == first && merge.Item2 == second)
                {
                    bestIndex = mergeIdx;
                    break;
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
        for (int i = 0; i < word.Count - 1;)
        {
            if (word[i] == merge.first && word[i + 1] == merge.second)
            {
                word[i] = string.Concat(word[i], word[i + 1]);
                word.RemoveAt(i + 1);
                // Recheck the merge at the current position after combining tokens.
            }
            else
            {
                i++;
            }
        }
    }

    /// <summary>
    /// Decodes token IDs from a span to text.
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
                if (skipSpecialTokens && _addedTokens.ContainsKey(token))
                    continue;

                sb.Append(token);
            }
        }

        // Post-process: remove space prefixes and restore spaces
        var text = sb.ToString();
        text = text.Replace(SpacePrefix, " ");

        text = _whitespaceRegex.Replace(text, " ").Trim();

        return text;
    }

    /// <summary>
    /// Decodes token IDs from an array to text.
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
    /// Decodes a sequence of logits with greedy CTC argmax.
    /// </summary>
    /// <param name="logits">Logits tensor [time_steps, vocab_size]</param>
    /// <param name="inputLengths">Actual lengths of each sequence</param>
    /// <returns>Decoded text</returns>
    public string DecodeCTC(float[,] logits, int[]? inputLengths = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int timeSteps = logits.GetLength(0);
        int vocabSize = logits.GetLength(1);

        var path = _intArrayPool.Rent(timeSteps);

        try
        {
            // Select the highest-scoring token for each timestep.
            for (int t = 0; t < timeSteps; t++)
            {
                int bestToken = 0;
                float bestScore = logits[t, 0];

                // Check the first four vocabulary entries explicitly.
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

            return DecodeCTCPath(path.AsSpan(0, timeSteps));
        }
        finally
        {
            _intArrayPool.Return(path);
        }
    }

    /// <summary>
    /// Decodes multiple CTC sequences.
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

        var tokens = _intArrayPool.Rent(path.Length);
        int tokenCount = 0;

        try
        {
            int previousToken = -1;

            // Remove consecutive duplicates and blank tokens
            foreach (var token in path)
            {
                if (token != previousToken && token != PadTokenId)
                {
                    tokens[tokenCount++] = token;
                }
                previousToken = token;
            }

            return Decode(tokens.AsSpan(0, tokenCount), skipSpecialTokens: true);
        }
        finally
        {
            _intArrayPool.Return(tokens);
        }
    }

    /// <summary>
    /// Reports the token count and occurrences of special tokens.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public TokenInfo GetTokenInfo(int[] tokenIds)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GetTokenInfo(tokenIds.AsSpan());
    }

    /// <summary>
    /// Reports token count and special-token occurrences using a span.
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
    /// Reports whether a token ID exists in the vocabulary.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsValidTokenId(int tokenId)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _reverseVocab.ContainsKey(tokenId);
    }

    /// <summary>
    /// Gets the token string for an ID, or null if the ID is not in the vocabulary.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public string? GetTokenString(int tokenId)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _reverseVocab.GetValueOrDefault(tokenId);
    }

    /// <summary>
    /// Gets the token ID for a string, or null if the string is not in the vocabulary.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int? GetTokenId(string token)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _vocab.TryGetValue(token, out var id) ? id : null;
    }

    /// <summary>
    /// Creates a character-level vocabulary for testing when tokenizer.json is unavailable.
    /// </summary>
    public static ParakeetCTCTokenizer CreateTestTokenizer()
    {
        const string chars = "abcdefghijklmnopqrstuvwxyz0123456789.,!?-' ";
        var charsSpan = chars.AsSpan();

        var testVocab = new Dictionary<string, int>(3 + chars.Length * 2);
        var testReverse = new Dictionary<int, string>(3 + chars.Length * 2);

        testVocab[UnkToken] = UnkTokenId;
        testVocab[PadToken] = PadTokenId;
        testReverse[UnkTokenId] = UnkToken;
        testReverse[PadTokenId] = PadToken;

        testVocab[SpacePrefix] = 2;
        testReverse[2] = SpacePrefix;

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

    private ParakeetCTCTokenizer(Dictionary<string, int> vocab, Dictionary<int, string> reverseVocab)
    {
        _vocab = vocab;
        _reverseVocab = reverseVocab;
        _addedTokens = new Dictionary<string, int>
        {
            [UnkToken] = UnkTokenId,
            [PadToken] = PadTokenId
        };
        _merges = [];
        _preTokenizeRegex = new Regex(@"\S+", RegexOptions.Compiled);
        _whitespaceRegex = new Regex(@"\s+", RegexOptions.Compiled);
        _intArrayPool = ArrayPool<int>.Shared;
        _charArrayPool = ArrayPool<char>.Shared;
    }

    private bool _disposed;

    /// <summary>
    /// Marks the tokenizer as disposed. The tokenizer has no unmanaged resources.
    /// </summary>
    public void Dispose()
    {
        _disposed = true;
        GC.SuppressFinalize(this);
    }
}