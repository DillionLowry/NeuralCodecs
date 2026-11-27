using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.Chatterbox;

/// <summary>
/// Chatterbox tokenizer implementation supporting both Standard and Turbo models.
/// Standard: Uses custom BPE with special tokens (vocab ~6561)
/// Turbo: Uses GPT-2 tokenizer (vocab 50276)
/// </summary>
public partial class ChatterboxTokenizer
{
    /// <summary>
    /// Tokenizer family, detected from the vocabulary size.
    /// </summary>
    public enum TokenizerType
    {
        /// <summary>
        /// BPE tokenizer of the original Chatterbox model, with a vocabulary of about 6500 tokens.
        /// </summary>
        Standard,

        /// <summary>
        /// GPT-2 tokenizer of Chatterbox Turbo.
        /// </summary>
        Turbo
    }

    /// <summary>Standard text start token.</summary>
    public const string StartToken = "[START]";

    /// <summary>Standard text stop token.</summary>
    public const string StopToken = "[STOP]";

    /// <summary>Standard unknown token.</summary>
    public const string UnknownToken = "[UNK]";

    /// <summary>Standard token for a space. <see cref="Decode"/> turns it back into a space.</summary>
    public const string SpaceToken = "[SPACE]";

    /// <summary>Standard padding token.</summary>
    public const string PadToken = "[PAD]";

    /// <summary>Standard separator token.</summary>
    public const string SepToken = "[SEP]";

    /// <summary>Standard classification token.</summary>
    public const string ClsToken = "[CLS]";

    /// <summary>Standard mask token.</summary>
    public const string MaskToken = "[MASK]";

    /// <summary>ID of <see cref="StartToken"/> in the Standard vocabulary.</summary>
    public const int StandardStartTokenId = 255;

    /// <summary>ID of <see cref="StopToken"/> in the Standard vocabulary.</summary>
    public const int StandardStopTokenId = 0;

    /// <summary>ID of <see cref="UnknownToken"/> in the Standard vocabulary.</summary>
    public const int StandardUnknownTokenId = 1;

    /// <summary>Beginning-of-sequence ID that <see cref="Encode"/> adds for the Standard tokenizer.</summary>
    public const int StandardBosTokenId = 1;

    /// <summary>End-of-sequence ID that <see cref="Encode"/> adds for the Standard tokenizer.</summary>
    public const int StandardEosTokenId = 2;

    /// <summary>Start-of-speech ID that ends the Standard generation prompt.</summary>
    public const int StandardStartSpeechTokenId = 6561;

    /// <summary>Exaggeration ID that begins the Standard generation prompt.</summary>
    public const int StandardExaggerationTokenId = 6563;

    /// <summary>GPT-2 &lt;|endoftext|&gt; ID, used as the Turbo beginning-of-sequence token.</summary>
    public const int TurboBosTokenId = 50256;

    /// <summary>GPT-2 &lt;|endoftext|&gt; ID, used as the Turbo end-of-sequence token.</summary>
    public const int TurboEosTokenId = 50256;

    /// <summary>GPT-2 &lt;|endoftext|&gt; ID, used as the Turbo padding token.</summary>
    public const int TurboPadTokenId = 50256;

    private readonly Dictionary<string, int> _vocab;
    private readonly Dictionary<int, string> _reverseVocab;
    private readonly Dictionary<string, int> _addedTokens;
    private readonly List<string> _mergesList;
    private Regex? _addedTokenRegex;
    private readonly Regex _preTokenizeRegex;

    /// <summary>
    /// Tokenizer family. Vocabularies above 40000 tokens are Turbo.
    /// </summary>
    public TokenizerType Type { get; }

    /// <summary>
    /// Number of tokens in the vocabulary.
    /// </summary>
    public int VocabSize => _vocab.Count;

    /// <summary>
    /// Maximum sequence length from the model's tokenizer config: 8196 for Turbo and 131072 for
    /// Standard.
    /// </summary>
    public int ModelMaxLength { get; }

    /// <summary>
    /// Beginning-of-sequence token ID.
    /// </summary>
    public int BosToken { get; }

    /// <summary>
    /// End-of-sequence token ID.
    /// </summary>
    public int EosToken { get; }

    /// <summary>
    /// Padding token ID.
    /// </summary>
    public int PadTokenId { get; }

    /// <summary>
    /// Unknown token ID. Turbo uses &lt;|endoftext|&gt;.
    /// </summary>
    public int UnkToken { get; }

    [GeneratedRegex(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+", RegexOptions.Compiled)]
    private static partial Regex TurboPreTokenizer();

    [GeneratedRegex(@"\s+")]
    private static partial Regex MultipleSpaces();

    [GeneratedRegex(@"\w+|[^\w\s]", RegexOptions.Compiled)]
    private static partial Regex StandardPreTokenizer();

    /// <summary>
    /// Initializes the tokenizer from tokenizer.json file. Auto-detects whether it's Standard or
    /// Turbo based on vocabulary size.
    /// </summary>
    public ChatterboxTokenizer(string tokenizerJsonPath)
    {
        if (!File.Exists(tokenizerJsonPath))
            throw new FileNotFoundException($"Tokenizer file not found: {tokenizerJsonPath}");

        using var tokenizerData = LoadTokenizerJson(tokenizerJsonPath);

        _vocab = [];
        _reverseVocab = [];
        _addedTokens = [];
        _mergesList = [];

        LoadVocabulary(tokenizerData);
        LoadAddedTokens(tokenizerData);
        LoadMergeRules(tokenizerData);

        if (VocabSize > 40000)
        {
            Type = TokenizerType.Turbo;
            ModelMaxLength = 8196; // From Turbo config
            BosToken = TurboBosTokenId;
            EosToken = TurboEosTokenId;
            PadTokenId = TurboPadTokenId;
            UnkToken = TurboBosTokenId; // GPT-2 uses same token

            _preTokenizeRegex = TurboPreTokenizer();
        }
        else
        {
            Type = TokenizerType.Standard;
            ModelMaxLength = 131072; // From Standard config
            BosToken = StandardBosTokenId;
            EosToken = StandardEosTokenId;
            PadTokenId = StandardBosTokenId;
            UnkToken = StandardUnknownTokenId;

            _preTokenizeRegex = StandardPreTokenizer();
        }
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
                    _vocab[content] = id;
                    _reverseVocab[id] = content;
                }
            }
        }
    }

    private void LoadMergeRules(JsonDocument tokenizerData)
    {
        if (tokenizerData.RootElement.TryGetProperty("model", out var model) &&
            model.TryGetProperty("merges", out var mergesElement))
        {
            foreach (var merge in mergesElement.EnumerateArray())
            {
                string? mergeRule = null;

                if (merge.ValueKind == JsonValueKind.String)
                {
                    mergeRule = merge.GetString();
                }
                else if (merge.ValueKind == JsonValueKind.Array)
                {
                    var parts = merge.EnumerateArray().ToArray();
                    if (parts.Length == 2)
                    {
                        var part1 = parts[0].GetString();
                        var part2 = parts[1].GetString();
                        if (!string.IsNullOrEmpty(part1) && !string.IsNullOrEmpty(part2))
                        {
                            mergeRule = $"{part1} {part2}";
                        }
                    }
                }

                if (!string.IsNullOrEmpty(mergeRule))
                {
                    _mergesList.Add(mergeRule);
                }
            }
        }
    }

    /// <summary>
    /// Normalizes text according to Chatterbox requirements. Based on the punc_norm function from tts_turbo.py
    /// </summary>
    public static string NormalizeText(string text)
    {
        if (string.IsNullOrEmpty(text))
            return "You need to add some text for me to talk.";

        text = ApplyPunctuationNormalization(text);

        // Both vocabularies are case-sensitive. The tokenizer JSON defines no lowercase or NFKD step.
        return text;
    }

    /// <summary>
    /// Applies punctuation normalization rules from tts_turbo.py
    /// </summary>
    private static string ApplyPunctuationNormalization(string text)
    {
        if (text.Length > 0 && char.IsLower(text[0]))
        {
            text = char.ToUpper(text[0]) + text[1..];
        }

        text = MultipleSpaces().Replace(text, " ");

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
            ["\u201c"] = "\"",
            ["\u201d"] = "\"",
            ["\u2018"] = "'",
            ["\u2019"] = "'"
        };

        foreach (var (oldPunc, newPunc) in punctuationReplacements)
        {
            text = text.Replace(oldPunc, newPunc);
        }

        text = text.TrimEnd();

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
    public long[] Encode(string text, bool addBosToken = true, bool addEosToken = true)
    {
        text = NormalizeText(text);

        var tokens = new List<string>();
        foreach (var (segment, isAddedToken) in SplitOnAddedTokens(text))
        {
            if (isAddedToken)
                tokens.Add(segment);
            else if (Type == TokenizerType.Standard)
                tokens.AddRange(ApplyBpeToToken(segment)); // No pre-tokenizer: BPE runs across spaces.
            else
                tokens.AddRange(ApplyGpt2BpeEncoding(segment));
        }

        var result = new List<long>();

        if (addBosToken)
        {
            result.Add(BosToken);
        }

        foreach (var token in tokens)
        {
            if (_vocab.TryGetValue(token, out var tokenId))
            {
                result.Add(tokenId);
            }
            else
            {
                result.Add(UnkToken);
            }
        }

        if (addEosToken)
        {
            result.Add(EosToken);
        }

        return [.. result];
    }

    /// <summary>
    /// Splits text around added tokens such as [laughter], which must stay atomic. Longer tokens
    /// are matched first so overlapping names resolve correctly.
    /// </summary>
    private IEnumerable<(string Segment, bool IsAddedToken)> SplitOnAddedTokens(string text)
    {
        _addedTokenRegex ??= new Regex(
            string.Join("|", _addedTokens.Keys.OrderByDescending(k => k.Length).Select(Regex.Escape)),
            RegexOptions.Compiled);

        var position = 0;
        foreach (Match match in _addedTokenRegex.Matches(text))
        {
            if (match.Index > position)
                yield return (text[position..match.Index], false);
            yield return (match.Value, true);
            position = match.Index + match.Length;
        }

        if (position < text.Length)
            yield return (text[position..], false);
    }

    /// <summary>
    /// Applies GPT-2 style BPE encoding (for Turbo model).
    /// </summary>
    private List<string> ApplyGpt2BpeEncoding(string text)
    {
        var preTokens = _preTokenizeRegex.Matches(text)
            .Cast<Match>()
            .Select(m => m.Value)
            .ToList();

        var result = new List<string>();

        foreach (var preToken in preTokens)
        {
            if (_addedTokens.ContainsKey(preToken))
            {
                result.Add(preToken);
                continue;
            }

            // Convert to bytes for GPT-2 style encoding
            var bytes = Encoding.UTF8.GetBytes(preToken);
            var byteTokens = bytes.Select(b => ByteEncoder[b]).ToList();

            var bpeTokens = ApplyBpeToTokenList(byteTokens);
            result.AddRange(bpeTokens);
        }

        return result;
    }

    /// <summary>
    /// GPT-2 byte encoder for handling all possible byte values.
    /// </summary>
    private static readonly Dictionary<byte, string> ByteEncoder = CreateByteEncoder();

    private static Dictionary<byte, string> CreateByteEncoder()
    {
        var encoder = new Dictionary<byte, string>();
        var n = 0;

        // Printable ASCII
        for (int b = 33; b <= 126; b++)
        {
            encoder[(byte)b] = ((char)b).ToString();
        }
        for (int b = 161; b <= 172; b++)
        {
            encoder[(byte)b] = ((char)b).ToString();
        }
        for (int b = 174; b <= 255; b++)
        {
            encoder[(byte)b] = ((char)b).ToString();
        }

        // Non-printable bytes mapped to high Unicode range
        n = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!encoder.ContainsKey((byte)b))
            {
                encoder[(byte)b] = ((char)(256 + n)).ToString();
                n++;
            }
        }

        return encoder;
    }

    /// <summary>
    /// Applies BPE to a single token.
    /// </summary>
    private List<string> ApplyBpeToToken(string token)
    {
        if (token.Length <= 1)
            return [token];

        var pairs = new List<string>();
        for (int i = 0; i < token.Length; i++)
        {
            pairs.Add(token[i].ToString());
        }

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
    /// Applies BPE to a list of tokens (used for GPT-2 style).
    /// </summary>
    private List<string> ApplyBpeToTokenList(List<string> tokens)
    {
        if (tokens.Count <= 1)
            return tokens;

        var pairs = new List<string>(tokens);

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

        for (int i = 0; i < pairs.Count - 1; i++)
        {
            var pair = (pairs[i], pairs[i + 1]);
            if (!candidatePairs.ContainsKey(pair))
            {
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

        return candidatePairs.OrderBy(kvp => kvp.Value).First().Key;
    }

    /// <summary>
    /// Decodes token IDs back to text.
    /// </summary>
    public string Decode(long[] tokenIds, bool skipSpecialTokens = false)
    {
        var tokens = new List<string>();

        foreach (var tokenId in tokenIds)
        {
            if (_reverseVocab.TryGetValue((int)tokenId, out var token))
            {
                if (skipSpecialTokens && _addedTokens.ContainsKey(token))
                    continue;

                tokens.Add(token);
            }
        }

        var text = string.Join("", tokens);

        if (Type == TokenizerType.Standard)
        {
            text = text.Replace(SpaceToken, " ");

            text = text.Replace(StopToken, "");
            text = text.Replace(UnknownToken, "");
            text = text.Replace(StartToken, "");
        }
        else
        {
            text = DecodeGpt2Bytes(text);
        }

        return text.Trim();
    }

    /// <summary>
    /// Decodes GPT-2 byte-encoded text.
    /// </summary>
    private static string DecodeGpt2Bytes(string text)
    {
        var byteDecoder = ByteEncoder.ToDictionary(kvp => kvp.Value, kvp => kvp.Key);
        var bytes = new List<byte>();

        foreach (var c in text)
        {
            var charStr = c.ToString();
            if (byteDecoder.TryGetValue(charStr, out var b))
            {
                bytes.Add(b);
            }
        }

        try
        {
            return Encoding.UTF8.GetString([.. bytes]);
        }
        catch
        {
            return text;
        }
    }

    /// <summary>
    /// Encodes text with the post-processing template from the model's tokenizer JSON. Standard
    /// uses [EXAGGERATION] [START] text [STOP] [START_SPEECH] [START_SPEECH]. Turbo uses text
    /// &lt;|endoftext|&gt; &lt;|endoftext|&gt;.
    /// </summary>
    public long[] EncodeForGeneration(string text)
    {
        var body = Encode(text, addBosToken: false, addEosToken: false);
        var result = new List<long>(body.Length + 5);

        if (Type == TokenizerType.Standard)
        {
            result.Add(StandardExaggerationTokenId);
            result.Add(StandardStartTokenId);
            result.AddRange(body);
            result.Add(StandardStopTokenId);
            result.Add(StandardStartSpeechTokenId);
            result.Add(StandardStartSpeechTokenId);
        }
        else
        {
            result.AddRange(body);
            result.Add(TurboBosTokenId);
            result.Add(TurboBosTokenId);
        }

        return [.. result];
    }

    /// <summary>
    /// Encodes text for generation as a tensor of shape [1, tokenCount].
    /// </summary>
    public long[,] EncodeForGenerationToTensor(string text)
    {
        var tokens = EncodeForGeneration(text);
        var result = new long[1, tokens.Length];
        for (int i = 0; i < tokens.Length; i++)
            result[0, i] = tokens[i];
        return result;
    }

    /// <summary>
    /// Encodes text as <see cref="Encode"/> does and returns a tensor of shape [1, tokenCount].
    /// </summary>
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
    /// Gets token information for debugging.
    /// </summary>
    public (int totalTokens, Dictionary<string, int> specialTokenCounts) GetTokenInfo(long[] tokenIds)
    {
        var specialTokenCounts = new Dictionary<string, int>();

        foreach (var tokenId in tokenIds)
        {
            if (_reverseVocab.TryGetValue((int)tokenId, out var token) && _addedTokens.ContainsKey(token))
            {
                specialTokenCounts[token] = specialTokenCounts.GetValueOrDefault(token, 0) + 1;
            }
        }

        return (tokenIds.Length, specialTokenCounts);
    }

    /// <summary>
    /// Returns whether <paramref name="tokenId"/> is in the vocabulary.
    /// </summary>
    public bool IsValidTokenId(int tokenId)
    {
        return _reverseVocab.ContainsKey(tokenId);
    }

    /// <summary>
    /// Returns the token string for <paramref name="tokenId"/>, or null when it is not in the
    /// vocabulary.
    /// </summary>
    public string? GetTokenString(int tokenId)
    {
        return _reverseVocab.GetValueOrDefault(tokenId);
    }

    /// <summary>
    /// Returns the ID of <paramref name="token"/>, or null when it is not in the vocabulary.
    /// </summary>
    public int? GetTokenId(string token)
    {
        return _vocab.TryGetValue(token, out var id) ? id : null;
    }
}