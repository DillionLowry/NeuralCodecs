using Microsoft.ML.Tokenizers;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// BPE (Byte Pair Encoding) tokenizer for encoding text into token IDs.
    /// Supports UTF-8 character encoding and GPT-2 style byte-level processing.
    /// </summary>
    public class BpeTokenizer
    {
        private readonly Microsoft.ML.Tokenizers.BpeTokenizer _inner;

        private static readonly Regex Gpt2ByteLevelPattern = new(
            @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
            RegexOptions.Compiled);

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
        public BpeTokenizer(string vocabPath, string mergesPath, string tokenizerConfigPath = null) => Create(new TokenizerConfig() { VocabPath = vocabPath, MergesPath = mergesPath, TokenizerConfigPath = tokenizerConfigPath });

        /// <summary>
        /// Creates a BPE tokenizer from configuration.
        /// </summary>
        /// <param name="config">Tokenizer configuration.</param>
        /// <returns>Initialized BpeTokenizer instance.</returns>
        public static BpeTokenizer Create(TokenizerConfig config)
        {
            //EnsureExists(config.VocabPath);
            //EnsureExists(config.MergesPath);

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
            var preTokenizer = new RegexPreTokenizer(Gpt2ByteLevelPattern, specialTokens);
            BpeOptions bpeOptions = new BpeOptions(config.VocabPath, config.MergesPath)
            {
                ByteLevel = true,
                SpecialTokens = specialTokens,
                PreTokenizer = preTokenizer,
            };
            // Create the BPE tokenizer with RegexPreTokenizer for byte-level encoding (GPT-2 style)
            var bpeTokenizer = Microsoft.ML.Tokenizers.BpeTokenizer.Create(bpeOptions);

            return new BpeTokenizer(bpeTokenizer);
        }


        private static TokenizerConfigFile LoadTokenizerConfig(string path)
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

        public string Decode(long[] ids)
        {
            var intIds = ids.Select(id => (int)id);
            return _inner.Decode(intIds) ?? string.Empty;
        }
    }
}