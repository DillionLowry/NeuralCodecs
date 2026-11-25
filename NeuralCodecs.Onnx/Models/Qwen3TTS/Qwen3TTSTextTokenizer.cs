using Microsoft.ML.Tokenizers;
using NeuralCodecs.Onnx.Models.Qwen3;
using NeuralCodecs.Onnx.Models.Qwen3TTS;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.Qwen3TTS;
/// <summary>
/// BPE (Byte-Pair Encoding) tokenizer for Qwen3-TTS text processing.
/// </summary>
public sealed partial class TextTokenizer
{
    private readonly Dictionary<string, int> _bpeMergeRanks;
    private readonly Dictionary<string, int> _specialTokens;
    private readonly Microsoft.ML.Tokenizers.BpeTokenizer _inner;

    // GPT-2 style regex pattern for pre-tokenization
    [GeneratedRegex(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", RegexOptions.Compiled)]
    private static partial Regex PreTokenizePattern();

    private TextTokenizer(Microsoft.ML.Tokenizers.BpeTokenizer inner)
    {
        _inner = inner;
    }
    public TextTokenizer(string vocabPath, string mergesPath, string? tokenizerConfigPath = null) 
        => Create(new TokenizerConfig() { VocabPath = vocabPath, MergesPath = mergesPath, TokenizerConfigPath = tokenizerConfigPath });

    /// <summary>
    /// Creates a new BPE tokenizer from model files.
    /// </summary>
    /// <param name="vocabPath">Path to vocab.json</param>
    /// <param name="mergesPath">Path to merges.txt</param>
    /// <param name="tokenizerConfigPath">Path to tokenizer_config.json (optional)</param>
    public static TextTokenizer Create(TokenizerConfig config)
    {
        if (!File.Exists(config.VocabPath))
            throw new FileNotFoundException($"Vocab file not found: {config.VocabPath}");
        if (!File.Exists(config.MergesPath))
            throw new FileNotFoundException($"Merges file not found: {config.MergesPath}");

        TokenizerConfigFile? tokenizerConfigFile = null;
        if (!string.IsNullOrEmpty(config.TokenizerConfigPath) && File.Exists(config.TokenizerConfigPath))
        {
            tokenizerConfigFile = LoadTokenizerConfig(config.TokenizerConfigPath);
        }

        // Build special tokens dictionary from config
        Dictionary<string, int>? specialTokens = null;
        if (tokenizerConfigFile?.AddedTokensDecoder != null)
        {
            specialTokens = new Dictionary<string, int>();
            foreach (var kvp in tokenizerConfigFile.AddedTokensDecoder)
            {
                if (int.TryParse(kvp.Key, out int id))
                {
                    specialTokens[kvp.Value.Content] = id;
                }
            }
        }

        // Create the pre-tokenizer with GPT-2 ByteLevel regex pattern
        var preTokenizer = new RegexPreTokenizer(PreTokenizePattern(), specialTokens);
        BpeOptions bpeOptions = new BpeOptions(config.VocabPath, config.MergesPath)
        {
            ByteLevel = true,
            SpecialTokens = specialTokens,
            PreTokenizer = preTokenizer,
        };
        // Create the BPE tokenizer with RegexPreTokenizer for byte-level encoding (GPT-2 style)
        var bpeTokenizer = Microsoft.ML.Tokenizers.BpeTokenizer.Create(bpeOptions);
        return new TextTokenizer(bpeTokenizer);
    }

    private static TokenizerConfigFile? LoadTokenizerConfig(string path)
    {
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
            return null;

        var json = File.ReadAllText(path);
        var options = new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true,
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
        };
        return JsonSerializer.Deserialize<TokenizerConfigFile>(json, options);
    }
    /// <summary>
    /// Creates a tokenizer from a directory containing vocab.json, merges.txt, tokenizer_config.json.
    /// </summary>
    public static TextTokenizer FromDirectory(string modelDirectory)
    {
        var vocabPath = Path.Combine(modelDirectory, "vocab.json");
        var mergesPath = Path.Combine(modelDirectory, "merges.txt");
        var configPath = Path.Combine(modelDirectory, "tokenizer_config.json");

        return new TextTokenizer(
            vocabPath,
            mergesPath,
            File.Exists(configPath) ? configPath : null);
    }

    /// <summary>
    /// Encodes text to token IDs with batch dimension [1, seq_len].
    /// </summary>
    public long[,] EncodeBatch(string text)
    {
        var ids = _inner.EncodeToIds(text);
        var idArray = ids.Select(id => (long)id).ToArray();
        var result = new long[1, idArray.Length];
        for (int i = 0; i < idArray.Length; i++)
            result[0, i] = idArray[i];
        return result;
    }
    public long[] Encode(string text)
    {
        var ids = _inner.EncodeToIds(text);
        return [.. ids.Select(id => (long)id)];
    }

    /// <summary>
    /// Encodes the input text into token IDs.
    /// </summary>
    /// <param name="text">The text to encode.</param>
    /// <returns>A list of token IDs as integers.</returns>
    public IReadOnlyList<int> EncodeToIds(string text)
        => _inner.EncodeToIds(text);
    /// <summary>
    /// Encodes the input text and returns detailed token information.
    /// </summary>
    /// <param name="text">The text to encode.</param>
    /// <param name="normalizedText">The normalized text after processing.</param>
    /// <returns>A list of encoded tokens with their IDs and values.</returns>
    public IReadOnlyList<EncodedToken> EncodeToTokens(string text, out string? normalizedText)
        => _inner.EncodeToTokens(text, out normalizedText);

    /// <summary>
    /// Decodes token IDs back to text.
    /// </summary>
    public string Decode(IEnumerable<int> ids)
    {
        return _inner.Decode(ids);
    }

    /// <summary>
    /// Decodes token IDs back to text.
    /// </summary>
    public string Decode(IEnumerable<long> ids)
    {
        return Decode(ids.Select(id => (int)id));
    }

    /// <summary>
    /// Pre-tokenizes text using GPT-2 pattern.
    /// </summary>
    private static List<string> PreTokenize(string text)
    {
        var matches = PreTokenizePattern().Matches(text);
        return matches.Select(m => m.Value).ToList();
    }
}
