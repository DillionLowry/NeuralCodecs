using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Globalization;

namespace NeuralCodecs.Onnx.Modules.Chatterbox;

/// <summary>
/// Chatterbox tokenizer implementation based on the HuggingFace tokenizer format.
/// Handles text normalization, encoding, and decoding for the Chatterbox TTS model.
/// </summary>
public class ChatterboxTokenizer : IDisposable
{
    // Special tokens from tokenizer.json and Python source
    public const string StartToken = "[START]";
    public const string StopToken = "[STOP]";
    public const string UnknownToken = "[UNK]";
    public const string SpaceToken = "[SPACE]";
    public const string PadToken = "[PAD]";
    public const string SepToken = "[SEP]";
    public const string ClsToken = "[CLS]";
    public const string MaskToken = "[MASK]";

    // Token IDs from tokenizer_config.json and analysis
    public const int StartTokenId = 255;
    public const int StopTokenId = 0;
    public const int UnknownTokenId = 1;
    public const int BosTokenId = 1;   // From config: <s>
    public const int EosTokenId = 2;   // From config: </s>

    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<int, string> _reverseVocab;
    private readonly Dictionary<string, int> _addedTokens;
    private readonly List<string> _mergesList;
    private readonly Regex _preTokenizeRegex;
    
    public int VocabSize => _vocab.Count;
    public int ModelMaxLength { get; } = 131072; // From tokenizer_config.json
    
    // Properties for accessing special token IDs
    public int BosToken => BosTokenId;
    public int EosToken => EosTokenId; 
    public int PadTokenId => BosTokenId; // Use BOS as PAD (common pattern)
    public int UnkToken => UnknownTokenId;

    /// <summary>
    /// Initializes the tokenizer from tokenizer.json file.
    /// </summary>
    /// <param name="tokenizerJsonPath">Path to tokenizer.json file</param>
    public ChatterboxTokenizer(string tokenizerJsonPath)
    {
        if (!File.Exists(tokenizerJsonPath))
            throw new FileNotFoundException($"Tokenizer file not found: {tokenizerJsonPath}");

        var tokenizerData = LoadTokenizerJson(tokenizerJsonPath);
        
        _vocab = new Dictionary<string, int>();
        _reverseVocab = new Dictionary<int, string>();
        _addedTokens = new Dictionary<string, int>();
        _mergesList = new List<string>();

        // Load vocabulary
        LoadVocabulary(tokenizerData);
        
        // Load added tokens (special tokens)
        LoadAddedTokens(tokenizerData);
        
        // Load merge rules for BPE
        LoadMergeRules(tokenizerData);
        
        // Create pre-tokenization regex (handles punctuation and whitespace)
        _preTokenizeRegex = new Regex(@"\w+|[^\w\s]", RegexOptions.Compiled);

        Console.WriteLine($"Tokenizer loaded: {VocabSize} tokens, {_addedTokens.Count} special tokens");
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
                    _vocab[content] = id;
                    _reverseVocab[id] = content;
                }
            }
        }
    }

    /// <summary>
    /// Loads BPE merge rules from tokenizer data.
    /// </summary>
    private void LoadMergeRules(JsonDocument tokenizerData)
    {
        if (tokenizerData.RootElement.TryGetProperty("model", out var model) &&
            model.TryGetProperty("merges", out var mergesElement))
        {
            foreach (var merge in mergesElement.EnumerateArray())
            {
                var mergeRule = merge.GetString();
                if (!string.IsNullOrEmpty(mergeRule))
                {
                    _mergesList.Add(mergeRule);
                }
            }
        }
    }

    /// <summary>
    /// Normalizes text according to Chatterbox requirements.
    /// Based on the punc_norm function from tts.py and preprocessing in tokenizer.py
    /// </summary>
    public string NormalizeText(string text)
    {
        if (string.IsNullOrEmpty(text))
            return "You need to add some text for me to talk.";

        // Apply punctuation normalization from tts.py
        text = ApplyPunctuationNormalization(text);
        
        // Apply Unicode NFKD normalization (from tokenizer.py)
        text = text.Normalize(NormalizationForm.FormKD);
        
        // Convert to lowercase
        text = text.ToLowerInvariant();
        
        return text;
    }

    /// <summary>
    /// Applies punctuation normalization rules from the Python tts.py file.
    /// </summary>
    private string ApplyPunctuationNormalization(string text)
    {
        // Capitalize first letter
        if (text.Length > 0 && char.IsLower(text[0]))
        {
            text = char.ToUpper(text[0]) + text[1..];
        }

        // Remove multiple space characters
        text = Regex.Replace(text, @"\s+", " ");

        // Replace uncommon/LLM punctuation (from tts.py)
        var punctuationReplacements = new Dictionary<string, string>
        {
            ["..."] = ", ",
            ["…"] = ", ",
            [":"] = ",",
            [" - "] = ", ",
            [";"] = ", ",
            ["—"] = "-",
            ["–"] = "-",
            [" ,"] = ",",
            ["\u201c"] = "\"",  // Left double quotation mark
            ["\u201d"] = "\"",  // Right double quotation mark
            ["\u2018"] = "'",   // Left single quotation mark
            ["\u2019"] = "'"    // Right single quotation mark
        };

        foreach (var (oldPunc, newPunc) in punctuationReplacements)
        {
            text = text.Replace(oldPunc, newPunc);
        }

        // Trim trailing spaces
        text = text.TrimEnd();

        // Add full stop if no ending punctuation
        var sentenceEnders = new[] { ".", "!", "?", "-", "," };
        if (!sentenceEnders.Any(text.EndsWith))
        {
            text += ".";
        }

        return text;
    }

    /// <summary>
    /// Encodes text to token IDs.
    /// </summary>
    /// <param name="text">Input text to encode</param>
    /// <param name="addBosToken">Whether to add BOS token (from tokenizer_config.json)</param>
    /// <param name="addEosToken">Whether to add EOS token (from tokenizer_config.json)</param>
    /// <returns>Array of token IDs</returns>
    public long[] Encode(string text, bool addBosToken = true, bool addEosToken = true)
    {
        // Normalize text
        text = NormalizeText(text);

        // Replace spaces with SPACE token (from Python tokenizer)
        text = text.Replace(" ", SpaceToken);

        // Apply BPE encoding
        var tokens = ApplyBpeEncoding(text);

        var result = new List<long>();

        // Add BOS token if required
        if (addBosToken)
        {
            result.Add(BosTokenId);
        }

        // Convert tokens to IDs
        foreach (var token in tokens)
        {
            if (_vocab.TryGetValue(token, out var tokenId))
            {
                result.Add(tokenId);
            }
            else
            {
                // Use unknown token for out-of-vocabulary words
                result.Add(UnknownTokenId);
            }
        }

        // Add EOS token if required
        if (addEosToken)
        {
            result.Add(EosTokenId);
        }

        return result.ToArray();
    }

    /// <summary>
    /// Applies Byte-Pair Encoding to text.
    /// </summary>
    private List<string> ApplyBpeEncoding(string text)
    {
        // Pre-tokenize: split into words and punctuation
        var preTokens = _preTokenizeRegex.Matches(text)
            .Cast<Match>()
            .Select(m => m.Value)
            .ToList();

        var result = new List<string>();

        foreach (var preToken in preTokens)
        {
            // Check if it's a special token first
            if (_addedTokens.ContainsKey(preToken))
            {
                result.Add(preToken);
                continue;
            }

            // Apply BPE to the token
            var bpeTokens = ApplyBpeToToken(preToken);
            result.AddRange(bpeTokens);
        }

        return result;
    }

    /// <summary>
    /// Applies BPE encoding to a single token.
    /// </summary>
    private List<string> ApplyBpeToToken(string token)
    {
        if (token.Length <= 1)
            return new List<string> { token };

        // Start with character-level tokens
        var pairs = new List<string>();
        for (int i = 0; i < token.Length; i++)
        {
            pairs.Add(token[i].ToString());
        }

        // Apply merge rules
        while (pairs.Count > 1)
        {
            var bestMerge = FindBestMerge(pairs);
            if (bestMerge == null)
                break;

            var newPairs = new List<string>();
            var i = 0;
            while (i < pairs.Count)
            {
                if (i < pairs.Count - 1 && bestMerge.HasValue && 
                    pairs[i] == bestMerge.Value.Item1 && 
                    pairs[i + 1] == bestMerge.Value.Item2)
                {
                    // Merge the pair
                    newPairs.Add(pairs[i] + pairs[i + 1]);
                    i += 2;
                }
                else
                {
                    newPairs.Add(pairs[i]);
                    i++;
                }
            }
            pairs = newPairs;
        }

        return pairs;
    }

    /// <summary>
    /// Finds the best merge to apply based on the merge rules.
    /// </summary>
    private (string, string)? FindBestMerge(List<string> pairs)
    {
        var candidatePairs = new Dictionary<(string, string), int>();

        // Find all adjacent pairs
        for (int i = 0; i < pairs.Count - 1; i++)
        {
            var pair = (pairs[i], pairs[i + 1]);
            if (!candidatePairs.ContainsKey(pair))
            {
                // Find this pair in merge rules
                var mergeRule = $"{pair.Item1} {pair.Item2}";
                var index = _mergesList.IndexOf(mergeRule);
                if (index >= 0)
                {
                    candidatePairs[pair] = index;
                }
            }
        }

        if (!candidatePairs.Any())
            return null;

        // Return the pair with the lowest index (highest priority)
        return candidatePairs.OrderBy(kvp => kvp.Value).First().Key;
    }

    /// <summary>
    /// Decodes token IDs back to text.
    /// </summary>
    /// <param name="tokenIds">Array of token IDs</param>
    /// <param name="skipSpecialTokens">Whether to skip special tokens in output</param>
    /// <returns>Decoded text</returns>
    public string Decode(long[] tokenIds, bool skipSpecialTokens = false)
    {
        var tokens = new List<string>();

        foreach (var tokenId in tokenIds)
        {
            if (_reverseVocab.TryGetValue((int)tokenId, out var token))
            {
                // Skip special tokens if requested
                if (skipSpecialTokens && _addedTokens.ContainsKey(token))
                    continue;

                tokens.Add(token);
            }
        }

        // Join tokens and post-process
        var text = string.Join("", tokens);
        
        // Replace SPACE tokens with actual spaces (from Python tokenizer)
        text = text.Replace(SpaceToken, " ");
        
        // Remove special tokens that shouldn't appear in output
        text = text.Replace(StopToken, "");
        text = text.Replace(UnknownToken, "");
        text = text.Replace(StartToken, "");

        return text.Trim();
    }

    /// <summary>
    /// Encodes text to a 2D tensor format suitable for the model.
    /// </summary>
    /// <param name="text">Input text</param>
    /// <param name="addBosToken">Whether to add BOS token</param>
    /// <param name="addEosToken">Whether to add EOS token</param>
    /// <returns>2D token array [batch_size=1, sequence_length]</returns>
    public long[,] EncodeToTensor(string text, bool addBosToken = true, bool addEosToken = true)
    {
        var tokens = Encode(text, addBosToken, addEosToken);
        var result = new long[1, tokens.Length];
        
        for (int i = 0; i < tokens.Length; i++)
        {
            result[0, i] = tokens[i];
        }
        
        return result;
    }

    /// <summary>
    /// Creates attention mask for the input tokens.
    /// </summary>
    /// <param name="tokenIds">Input token IDs</param>
    /// <returns>Attention mask (1s for valid tokens, 0s for padding)</returns>
    public long[,] CreateAttentionMask(long[,] tokenIds)
    {
        var batchSize = tokenIds.GetLength(0);
        var seqLength = tokenIds.GetLength(1);
        var mask = new long[batchSize, seqLength];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < seqLength; j++)
            {
                // All tokens are valid (no padding in this implementation)
                mask[i, j] = 1;
            }
        }

        return mask;
    }

    /// <summary>
    /// Gets token information for debugging.
    /// </summary>
    public (int totalTokens, Dictionary<string, int> specialTokenCounts) GetTokenInfo(long[] tokenIds)
    {
        var specialTokenCounts = new Dictionary<string, int>();
        
        foreach (var tokenId in tokenIds)
        {
            if (_reverseVocab.TryGetValue((int)tokenId, out var token))
            {
                if (_addedTokens.ContainsKey(token))
                {
                    specialTokenCounts[token] = specialTokenCounts.GetValueOrDefault(token, 0) + 1;
                }
            }
        }

        return (tokenIds.Length, specialTokenCounts);
    }

    /// <summary>
    /// Validates if a token ID is valid.
    /// </summary>
    public bool IsValidTokenId(int tokenId)
    {
        return _reverseVocab.ContainsKey(tokenId);
    }

    /// <summary>
    /// Gets the token string for a given ID.
    /// </summary>
    public string? GetTokenString(int tokenId)
    {
        return _reverseVocab.GetValueOrDefault(tokenId);
    }

    /// <summary>
    /// Gets the token ID for a given string.
    /// </summary>
    public int? GetTokenId(string token)
    {
        return _vocab.TryGetValue(token, out var id) ? id : null;
    }

    public void Dispose()
    {
        // Nothing to dispose in this implementation
    }
}