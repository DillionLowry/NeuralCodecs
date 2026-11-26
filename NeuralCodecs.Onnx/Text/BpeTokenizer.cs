using Microsoft.ML.Tokenizers;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Text
{
    /// <summary>
    /// BPE (Byte Pair Encoding) tokenizer for encoding text into token IDs.
    /// Supports UTF-8 character encoding and GPT-2 style byte-level processing.
    /// </summary>
    public partial class BpeTokenizer
    {
        private readonly Microsoft.ML.Tokenizers.BpeTokenizer _inner;

        private BpeTokenizer(Microsoft.ML.Tokenizers.BpeTokenizer inner)
        {
            _inner = inner;
        }

        /// <summary>
        /// Initializes a BPE tokenizer from separate vocab and merges files.
        /// </summary>
        /// <param name="vocabPath">Path to vocabulary file.</param>
        /// <param name="mergesPath">Path to merges file.</param>
        /// <param name="tokenizerConfigPath">Optional path to tokenizer configuration JSON.</param>
        public BpeTokenizer(string vocabPath, string mergesPath, string? tokenizerConfigPath = null)
            : this(CreateInner(new TokenizerConfig { VocabPath = vocabPath, MergesPath = mergesPath, TokenizerConfigPath = tokenizerConfigPath }))
        {
        }

        /// <summary>
        /// Creates a BPE tokenizer from configuration.
        /// </summary>
        /// <param name="config">Tokenizer configuration.</param>
        /// <returns>Initialized BpeTokenizer instance.</returns>
        public static BpeTokenizer Create(TokenizerConfig config) => new(CreateInner(config));

        private static Microsoft.ML.Tokenizers.BpeTokenizer CreateInner(TokenizerConfig config)
        {
            ArgumentNullException.ThrowIfNull(config);
            if (!File.Exists(config.VocabPath))
                throw new FileNotFoundException($"Vocabulary file not found: {config.VocabPath}", config.VocabPath);
            if (!File.Exists(config.MergesPath))
                throw new FileNotFoundException($"Merges file not found: {config.MergesPath}", config.MergesPath);

            // Load tokenizer config if provided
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
            var preTokenizer = new RegexPreTokenizer(Gpt2ByteLevelPattern(), specialTokens);
            BpeOptions bpeOptions = new BpeOptions(config.VocabPath, config.MergesPath)
            {
                ByteLevel = true,
                SpecialTokens = specialTokens,
                PreTokenizer = preTokenizer,
            };
            // Create the BPE tokenizer with RegexPreTokenizer for byte-level encoding (GPT-2 style)
            return Microsoft.ML.Tokenizers.BpeTokenizer.Create(bpeOptions);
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
        /// Encodes text to long array of token IDs.
        /// </summary>
        /// <param name="text">Text to encode.</param>
        /// <returns>Array of token IDs.</returns>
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
        {
            return _inner.EncodeToIds(text);
        }

        /// <summary>
        /// Encodes the input text and returns detailed token information.
        /// </summary>
        /// <param name="text">The text to encode.</param>
        /// <param name="normalizedText">The normalized text after processing.</param>
        /// <returns>A list of encoded tokens with their IDs and values.</returns>
        public IReadOnlyList<EncodedToken> EncodeToTokens(string text, out string? normalizedText)
        {
            return _inner.EncodeToTokens(text, out normalizedText);
        }

        /// <summary>
        /// Decodes token IDs to text.
        /// </summary>
        /// <param name="ids">Token IDs.</param>
        /// <returns>The decoded text.</returns>
        public string Decode(long[] ids)
        {
            var intIds = ids.Select(id => (int)id);
            return _inner.Decode(intIds) ?? string.Empty;
        }

        [GeneratedRegex(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", RegexOptions.Compiled)]
        private static partial Regex Gpt2ByteLevelPattern();
    }

    /// <summary>
    /// Paths to the files of a byte-level BPE tokenizer.
    /// </summary>
    public class TokenizerConfig
    {
        /// <summary>
        /// Path to the vocabulary JSON file.
        /// </summary>
        public required string VocabPath { get; init; }

        /// <summary>
        /// Path to the merges text file.
        /// </summary>
        public required string MergesPath { get; init; }

        /// <summary>
        /// Optional path to the tokenizer_config.json file for loading additional settings.
        /// </summary>
        public string? TokenizerConfigPath { get; init; }
    }

    /// <summary>
    /// The parts of a Hugging Face tokenizer_config.json that <see cref="BpeTokenizer"/> reads.
    /// </summary>
    public class TokenizerConfigFile
    {
        /// <summary>Whether a space is prepended to the input.</summary>
        [JsonPropertyName("add_prefix_space")]
        public bool AddPrefixSpace { get; set; }

        /// <summary>Added tokens keyed by token ID.</summary>
        [JsonPropertyName("added_tokens_decoder")]
        public Dictionary<string, AddedTokenInfo>? AddedTokensDecoder { get; set; }
    }

    /// <summary>
    /// An entry of added_tokens_decoder in tokenizer_config.json.
    /// </summary>
    public class AddedTokenInfo
    {
        /// <summary>Token text.</summary>
        [JsonPropertyName("content")]
        public string Content { get; set; } = string.Empty;

        /// <summary>Whether the token is a special token.</summary>
        [JsonPropertyName("special")]
        public bool Special { get; set; }

        /// <summary>Whether whitespace on the left is stripped.</summary>
        [JsonPropertyName("lstrip")]
        public bool Lstrip { get; set; }

        /// <summary>Whether whitespace on the right is stripped.</summary>
        [JsonPropertyName("rstrip")]
        public bool Rstrip { get; set; }

        /// <summary>Whether the token only matches whole words.</summary>
        [JsonPropertyName("single_word")]
        public bool SingleWord { get; set; }
    }
}
