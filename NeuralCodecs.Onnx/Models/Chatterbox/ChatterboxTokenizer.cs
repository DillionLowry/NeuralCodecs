using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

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
    // Merge rank by pair. A lower rank merges first; a pair listed twice keeps its first rank.
    private readonly Dictionary<(string Left, string Right), int> _mergeRanks;
    // Null when the tokenizer has no added tokens.
    private readonly Regex? _addedTokenRegex;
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
        _mergeRanks = [];

        LoadVocabulary(tokenizerData);
        LoadAddedTokens(tokenizerData);
        LoadMergeRules(tokenizerData);

        // Longer tokens are matched first so overlapping names resolve correctly. An empty pattern
        // would match between every character.
        if (_addedTokens.Count > 0)
        {
            _addedTokenRegex = new Regex(
                string.Join("|", _addedTokens.Keys.OrderByDescending(k => k.Length).Select(Regex.Escape)),
                RegexOptions.Compiled);
        }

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
            var rank = 0;
            foreach (var merge in mergesElement.EnumerateArray())
            {
                string? left = null, right = null;

                if (merge.ValueKind == JsonValueKind.String)
                {
                    // The legacy "left right" form. Hugging Face rejects any other number of parts.
                    var parts = merge.GetString()?.Split(' ');
                    if (parts is { Length: 2 })
                        (left, right) = (parts[0], parts[1]);
                }
                else if (merge.ValueKind == JsonValueKind.Array)
                {
                    var parts = merge.EnumerateArray().ToArray();
                    if (parts.Length == 2)
                        (left, right) = (parts[0].GetString(), parts[1].GetString());
                }

                if (!string.IsNullOrEmpty(left) && !string.IsNullOrEmpty(right))
                    _mergeRanks.TryAdd((left, right), rank);
                rank++;
            }
        }
    }

    // Replacements from punc_norm in the upstream tts.py (Standard) and tts_turbo.py (Turbo),
    // applied in this order. Turbo keeps "...", " - " and ";".
    private static readonly (string Old, string New)[] StandardPunctuation =
    [
        ("...", ", "), ("\u2026", ", "), (":", ","), (" - ", ", "), (";", ", "), ("\u2014", "-"), ("\u2013", "-"),
        (" ,", ","), ("\u201c", "\""), ("\u201d", "\""), ("\u2018", "'"), ("\u2019", "'")
    ];

    private static readonly (string Old, string New)[] TurboPunctuation =
    [
        ("\u2026", ", "), (":", ","), ("\u2014", "-"), ("\u2013", "-"),
        (" ,", ","), ("\u201c", "\""), ("\u201d", "\""), ("\u2018", "'"), ("\u2019", "'")
    ];

    // Both upstream English pipelines accept these as sentence ends. The CJK enders exist only in
    // the multilingual pipeline, which neither model uses.
    private static readonly char[] SentenceEnders = ['.', '!', '?', '-', ','];

    /// <summary>
    /// Normalizes text with the Standard rules of punc_norm in the upstream tts.py.
    /// </summary>
    public static string NormalizeText(string text) => NormalizeText(text, TokenizerType.Standard);

    /// <summary>
    /// Normalizes text with the punc_norm rules of the given model: tts.py for Standard and
    /// tts_turbo.py for Turbo. <see cref="Encode"/> applies the rules of this tokenizer's type.
    /// </summary>
    /// <remarks>
    /// Capitalizes the first character, collapses whitespace runs to single spaces and trims the
    /// ends, replaces uncommon punctuation, and appends a period when the text does not end with
    /// one of . ! ? - ,
    /// </remarks>
    public static string NormalizeText(string text, TokenizerType type)
    {
        if (string.IsNullOrEmpty(text))
            return "You need to add some text for me to talk.";

        // Upstream capitalizes before it collapses whitespace, so a leading space blocks it.
        if (char.IsLower(text[0]))
            text = char.ToUpperInvariant(text[0]) + text[1..];

        // Upstream uses " ".join(text.split()), which also drops leading and trailing whitespace.
        text = MultipleSpaces().Replace(text, " ").Trim();

        foreach (var (oldText, newText) in type == TokenizerType.Turbo ? TurboPunctuation : StandardPunctuation)
            text = text.Replace(oldText, newText, StringComparison.Ordinal);

        text = text.TrimEnd(' ');
        if (text.Length == 0 || Array.IndexOf(SentenceEnders, text[^1]) < 0)
            text += ".";

        return text;
    }

    /// <summary>
    /// Encodes text to token IDs.
    /// </summary>
    public long[] Encode(string text, bool addBosToken = true, bool addEosToken = true)
    {
        text = NormalizeText(text, Type);

        var tokens = new List<string>();
        foreach (var (segment, isAddedToken) in SplitOnAddedTokens(text))
        {
            if (isAddedToken)
                tokens.Add(segment);
            else if (Type == TokenizerType.Standard)
                tokens.AddRange(ApplyBpe(SplitCodePoints(segment))); // No pre-tokenizer: BPE runs across spaces.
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
    /// Splits text around added tokens such as [laughter], which must stay atomic.
    /// </summary>
    private IEnumerable<(string Segment, bool IsAddedToken)> SplitOnAddedTokens(string text)
    {
        var position = 0;
        foreach (Match match in (IEnumerable<Match>?)_addedTokenRegex?.Matches(text) ?? [])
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
        var result = new List<string>();

        foreach (Match match in _preTokenizeRegex.Matches(text))
        {
            var preToken = match.Value;
            if (_addedTokens.ContainsKey(preToken))
            {
                result.Add(preToken);
                continue;
            }

            // GPT-2 runs BPE over the UTF-8 bytes, each mapped to one printable character.
            var bytes = Encoding.UTF8.GetBytes(preToken);
            var symbols = new List<string>(bytes.Length);
            foreach (var b in bytes)
                symbols.Add(ByteEncoder[b]);

            result.AddRange(ApplyBpe(symbols));
        }

        return result;
    }

    /// <summary>
    /// GPT-2 byte encoder: the printable character for each byte value, indexed by byte.
    /// </summary>
    private static readonly string[] ByteEncoder = CreateByteEncoder();

    private static readonly Dictionary<char, byte> ByteDecoder =
        Enumerable.Range(0, 256).ToDictionary(b => ByteEncoder[b][0], b => (byte)b);

    private static string[] CreateByteEncoder()
    {
        var encoder = new string?[256];

        // Printable bytes map to themselves.
        for (int b = 33; b <= 126; b++)
            encoder[b] = ((char)b).ToString();
        for (int b = 161; b <= 172; b++)
            encoder[b] = ((char)b).ToString();
        for (int b = 174; b <= 255; b++)
            encoder[b] = ((char)b).ToString();

        // The others map to U+0100 onwards, in byte order.
        var n = 0;
        for (int b = 0; b < 256; b++)
        {
            if (encoder[b] is null)
                encoder[b] = ((char)(256 + n++)).ToString();
        }

        return encoder!;
    }

    /// <summary>
    /// Splits text into one symbol per Unicode code point, as the Hugging Face BPE model does, so
    /// a surrogate pair stays one symbol.
    /// </summary>
    private static List<string> SplitCodePoints(string text)
    {
        var symbols = new List<string>(text.Length);
        for (int i = 0; i < text.Length;)
        {
            var length = char.IsSurrogatePair(text, i) ? 2 : 1;
            symbols.Add(text.Substring(i, length));
            i += length;
        }
        return symbols;
    }

    /// <summary>
    /// Merges symbols with the lowest-ranked merge rule until no rule applies. Each round merges
    /// every non-overlapping occurrence of the best pair, left to right.
    /// </summary>
    private List<string> ApplyBpe(List<string> symbols)
    {
        while (symbols.Count > 1)
        {
            if (FindBestMerge(symbols) is not var (left, right))
                break;

            var merged = new List<string>(symbols.Count);
            var i = 0;
            while (i < symbols.Count)
            {
                if (i < symbols.Count - 1 && symbols[i] == left && symbols[i + 1] == right)
                {
                    merged.Add(left + right);
                    i += 2;
                }
                else
                {
                    merged.Add(symbols[i]);
                    i++;
                }
            }
            symbols = merged;
        }

        return symbols;
    }

    /// <summary>
    /// Returns the adjacent pair with the lowest merge rank, or null when no pair has a rule.
    /// </summary>
    private (string Left, string Right)? FindBestMerge(List<string> symbols)
    {
        (string, string)? best = null;
        var bestRank = int.MaxValue;

        for (int i = 0; i < symbols.Count - 1; i++)
        {
            if (_mergeRanks.TryGetValue((symbols[i], symbols[i + 1]), out var rank) && rank < bestRank)
            {
                bestRank = rank;
                best = (symbols[i], symbols[i + 1]);
            }
        }

        return best;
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
    /// Decodes GPT-2 byte-encoded text. Characters outside the byte alphabet are dropped, and
    /// invalid UTF-8 becomes U+FFFD.
    /// </summary>
    private static string DecodeGpt2Bytes(string text)
    {
        var bytes = new List<byte>(text.Length);

        foreach (var c in text)
        {
            if (ByteDecoder.TryGetValue(c, out var b))
                bytes.Add(b);
        }

        return Encoding.UTF8.GetString([.. bytes]);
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