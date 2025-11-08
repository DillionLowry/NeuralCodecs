using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Modules.OuteTTS;

/// <summary>
/// OuteTTS tokenizer implementation.
/// Uses HuggingFace tokenizer.json format with special tokens for TTS.
/// </summary>
public class OuteTTSTokenizer : IDisposable
{
    // Special tokens - based on OuteTTS tokenizer configuration
    public const string BosToken = "<|im_start|>";
    public const string EosToken = "<|im_end|>";
    public const string TextStartToken = "<|text_start|>";
    public const string TextEndToken = "<|text_end|>";
    public const string AudioStartToken = "<|audio_start|>";
    public const string AudioEndToken = "<|audio_end|>";
    public const string WordStartToken = "<|word_start|>";
    public const string WordEndToken = "<|word_end|>";
    public const string FeaturesToken = "<|features|>";
    public const string CodeToken = "<|code|>";
    public const string GlobalFeaturesStartToken = "<|global_features_start|>";
    public const string GlobalFeaturesEndToken = "<|global_features_end|>";
    
    // Token IDs discovered from testing
    public const int BosTokenId = 133309;
    public const int EosTokenId = 133310;
    public const int TextStartTokenId = 133311;
    public const int TextEndTokenId = 133312;
    public const int AudioStartTokenId = 133317;
    public const int AudioEndTokenId = 133318;
    
    // DAC token ranges (c1 and c2 codebooks)
    public const int C1TokenStart = 128256;
    public const int C1TokenEnd = 129279;
    public const int C2TokenStart = 129280;
    public const int C2TokenEnd = 130303;

    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<int, string> _reverseVocab;
    private readonly Dictionary<string, int> _addedTokens;
    private bool _disposed = false;

    public int VocabSize => _vocab.Count;

    /// <summary>
    /// Initializes the tokenizer from tokenizer.json file.
    /// </summary>
    /// <param name="tokenizerJsonPath">Path to tokenizer.json file</param>
    public OuteTTSTokenizer(string tokenizerJsonPath)
    {
        if (!File.Exists(tokenizerJsonPath))
            throw new FileNotFoundException($"Tokenizer file not found: {tokenizerJsonPath}");

        var tokenizerData = LoadTokenizerJson(tokenizerJsonPath);
        
        _vocab = new Dictionary<string, int>();
        _reverseVocab = new Dictionary<int, string>();
        _addedTokens = new Dictionary<string, int>();

        // Load vocabulary
        LoadVocabulary(tokenizerData);
        
        // Load added tokens (special tokens)
        LoadAddedTokens(tokenizerData);

        Console.WriteLine($"OuteTTS Tokenizer loaded: {VocabSize} tokens, {_addedTokens.Count} special tokens");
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
                    
                    // Also add to main vocab if not already present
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
    /// Encodes text to token IDs using simple character-based encoding.
    /// For OuteTTS, we rely on the model's internal tokenization via the transformers library.
    /// This method is mainly used for encoding special tokens and prompts.
    /// </summary>
    /// <param name="text">Input text to encode</param>
    /// <returns>Array of token IDs</returns>
    public long[] Encode(string text)
    {
        // For now, return special token IDs for known tokens
        // In practice, this should use the full BPE tokenization
        // but for OuteTTS we'll delegate to the ONNX Runtime GenAI tokenizer
        var result = new List<long>();
        
        // Simple special token matching
        if (text.Contains(BosToken))
        {
            result.Add(BosTokenId);
        }
        if (text.Contains(TextStartToken))
        {
            result.Add(TextStartTokenId);
        }
        if (text.Contains(TextEndToken))
        {
            result.Add(TextEndTokenId);
        }
        if (text.Contains(AudioStartToken))
        {
            result.Add(AudioStartTokenId);
        }
        if (text.Contains(AudioEndToken))
        {
            result.Add(AudioEndTokenId);
        }
        if (text.Contains(EosToken))
        {
            result.Add(EosTokenId);
        }

        return result.ToArray();
    }

    /// <summary>
    /// Decodes token IDs back to text.
    /// </summary>
    /// <param name="tokenIds">Array of token IDs</param>
    /// <param name="skipSpecialTokens">Whether to skip special tokens in output</param>
    /// <returns>Decoded text</returns>
    public string Decode(ReadOnlySpan<long> tokenIds, bool skipSpecialTokens = false)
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
            else
            {
                // Unknown token
                tokens.Add($"<unk_{tokenId}>");
            }
        }

        return string.Join("", tokens);
    }

    /// <summary>
    /// Checks if a token ID is a special token.
    /// </summary>
    public bool IsSpecialToken(int tokenId)
    {
        return tokenId == BosTokenId || 
               tokenId == EosTokenId || 
               tokenId == TextStartTokenId || 
               tokenId == TextEndTokenId || 
               tokenId == AudioStartTokenId || 
               tokenId == AudioEndTokenId;
    }

    /// <summary>
    /// Checks if a token ID is a DAC audio token (c1 or c2).
    /// </summary>
    public bool IsDacToken(int tokenId)
    {
        return (tokenId >= C1TokenStart && tokenId <= C1TokenEnd) ||
               (tokenId >= C2TokenStart && tokenId <= C2TokenEnd);
    }

    /// <summary>
    /// Converts a DAC token ID to its codebook and code value.
    /// </summary>
    /// <param name="tokenId">Token ID</param>
    /// <returns>Tuple of (codebook_number, code_value), or null if not a DAC token</returns>
    public (int codebook, int code)? TokenToDacCode(int tokenId)
    {
        if (tokenId >= C1TokenStart && tokenId <= C1TokenEnd)
        {
            // Codebook 1 (c1)
            return (1, tokenId - C1TokenStart);
        }
        else if (tokenId >= C2TokenStart && tokenId <= C2TokenEnd)
        {
            // Codebook 2 (c2)
            return (2, tokenId - C2TokenStart);
        }
        return null;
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

    /// <summary>
    /// Validates if a token ID is valid.
    /// </summary>
    public bool IsValidTokenId(int tokenId)
    {
        return _reverseVocab.ContainsKey(tokenId);
    }

    public void Dispose()
    {
        if (!_disposed)
        {
            // No unmanaged resources to dispose
            _disposed = true;
        }
    }
}
