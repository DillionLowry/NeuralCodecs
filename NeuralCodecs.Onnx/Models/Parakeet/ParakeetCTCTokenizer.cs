using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Counts tokens and occurrences of special tokens in a sequence.
/// </summary>
internal readonly struct TokenInfo
{
    public int TotalTokens { get; init; }
    public Dictionary<string, int> SpecialTokenCounts { get; init; }
}

/// <summary>
/// Loads the vocabulary of a Parakeet CTC export and decodes its token ids.
/// </summary>
internal sealed partial class ParakeetCTCTokenizer : IDisposable
{
    public const string UnkToken = "<unk>";

    public const string PadToken = "<pad>";
    public const string SpacePrefix = "▁";

    public const int UnkTokenId = 0;

    // Names a tokenizer.json gives the CTC blank.
    private static readonly string[] BlankTokens = [PadToken, "<blk>", "<blank>"];

    private const int TestPadTokenId = 1024;

    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<int, string> _reverseVocab;
    private readonly Dictionary<string, int> _addedTokens;
    private readonly Regex _whitespaceRegex;
    private readonly ArrayPool<int> _intArrayPool;

    public int VocabSize => _vocab.Count;

    /// <summary>
    /// Id of the CTC blank: the id of the tokenizer's padding token.
    /// </summary>
    public int BlankTokenId { get; }

    public int UnknownTokenId => UnkTokenId;

    /// <summary>
    /// Initializes the tokenizer from a tokenizer.json file.
    /// </summary>
    /// <param name="tokenizerJsonPath">Path to the tokenizer.json file.</param>
    public ParakeetCTCTokenizer(string tokenizerJsonPath)
    {
        if (!File.Exists(tokenizerJsonPath))
            throw new FileNotFoundException($"Tokenizer file not found: {tokenizerJsonPath}");

        using var tokenizerData = LoadTokenizerJson(tokenizerJsonPath);

        _vocab = [];
        _reverseVocab = [];
        _addedTokens = [];
        _intArrayPool = ArrayPool<int>.Shared;

        LoadVocabulary(tokenizerData);
        LoadAddedTokens(tokenizerData);

        var blank = BlankTokens.FirstOrDefault(_vocab.ContainsKey)
            ?? throw new InvalidDataException(
                $"{tokenizerJsonPath} has no blank token ({string.Join(", ", BlankTokens)}).");
        BlankTokenId = _vocab[blank];

        _whitespaceRegex = new Regex(@"\s+", RegexOptions.Compiled);
    }

    private static JsonDocument LoadTokenizerJson(string path)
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
                if (token != previousToken && token != BlankTokenId)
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
        testVocab[PadToken] = TestPadTokenId;
        testReverse[UnkTokenId] = UnkToken;
        testReverse[TestPadTokenId] = PadToken;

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
            [PadToken] = TestPadTokenId
        };
        BlankTokenId = TestPadTokenId;
        _whitespaceRegex = WhiteSpaceRegex();
        _intArrayPool = ArrayPool<int>.Shared;
    }

    private bool _disposed;

    /// <summary>
    /// Marks the tokenizer as disposed. The tokenizer has no unmanaged resources.
    /// </summary>
    public void Dispose()
    {
        _disposed = true;
    }

    [GeneratedRegex(@"\s+", RegexOptions.Compiled)]
    private static partial Regex WhiteSpaceRegex();
}