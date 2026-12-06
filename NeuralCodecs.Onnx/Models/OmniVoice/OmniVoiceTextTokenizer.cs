using System.Collections.Concurrent;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Reads the Qwen byte-level BPE tokenizer from a Hugging Face tokenizer.json file.
/// </summary>
internal sealed class OmniVoiceTextTokenizer
{
    private const char AstralLetter = '一';
    private const char AstralNumber = '٠';
    private const char AstralSymbol = '☃';

    private static readonly string[] ByteToSymbol = BuildByteSymbols();

    private readonly Dictionary<string, int> _vocabulary;
    private readonly Dictionary<(string Left, string Right), int> _mergeRanks;
    private readonly Dictionary<string, int> _addedTokens;
    private readonly Regex _addedTokenPattern;
    private readonly Regex _splitPattern;
    // Shared by concurrent calls. Two calls that miss on the same piece both encode it, with the same result.
    private readonly ConcurrentDictionary<string, int[]> _cache = new(StringComparer.Ordinal);

    public OmniVoiceTextTokenizer(string tokenizerJsonPath)
    {
        using var stream = File.OpenRead(tokenizerJsonPath);
        using var document = JsonDocument.Parse(stream);
        var root = document.RootElement;
        var model = root.GetProperty("model");

        _vocabulary = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var entry in model.GetProperty("vocab").EnumerateObject())
            _vocabulary[entry.Name] = entry.Value.GetInt32();

        _mergeRanks = [];
        var rank = 0;
        foreach (var merge in model.GetProperty("merges").EnumerateArray())
            _mergeRanks[(merge[0].GetString()!, merge[1].GetString()!)] = rank++;

        _addedTokens = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var token in root.GetProperty("added_tokens").EnumerateArray())
            _addedTokens[token.GetProperty("content").GetString()!] = token.GetProperty("id").GetInt32();

        var alternatives = _addedTokens.Keys
            .OrderByDescending(token => token.Length)
            .Select(Regex.Escape);
        _addedTokenPattern = new Regex(string.Join('|', alternatives), RegexOptions.Compiled | RegexOptions.CultureInvariant);

        var splitRegex = root.GetProperty("pre_tokenizer").GetProperty("pretokenizers")[0]
            .GetProperty("pattern").GetProperty("Regex").GetString()!;
        _splitPattern = new Regex(splitRegex, RegexOptions.Compiled | RegexOptions.CultureInvariant);
    }

    /// <summary>
    /// Qwen adds no implicit special tokens.
    /// </summary>
    public long[] Encode(string text)
    {
        var ids = new List<long>(text.Length / 2 + 4);
        var position = 0;
        foreach (Match match in _addedTokenPattern.Matches(text))
        {
            if (match.Index > position)
                EncodeOrdinary(text[position..match.Index], ids);
            ids.Add(_addedTokens[match.Value]);
            position = match.Index + match.Length;
        }

        if (position < text.Length)
            EncodeOrdinary(text[position..], ids);
        return [.. ids];
    }

    private void EncodeOrdinary(string text, List<long> ids)
    {
        var normalized = Sanitize(text).Normalize(NormalizationForm.FormC);
        foreach (var piece in SplitPieces(normalized))
        {
            foreach (var id in EncodePiece(piece))
                ids.Add(id);
        }
    }

    private static string Sanitize(string text) => Encoding.UTF8.GetString(Encoding.UTF8.GetBytes(text));

    /// <summary>
    /// Applies the tokenizer regex by code point. .NET regexes see surrogate halves, so
    /// supplementary characters are matched through a same-class BMP stand-in.
    /// </summary>
    private IEnumerable<string> SplitPieces(string text)
    {
        var shadow = new StringBuilder(text.Length);
        var offsets = new List<int>(text.Length + 1);
        var index = 0;
        foreach (var rune in text.EnumerateRunes())
        {
            offsets.Add(index);
            shadow.Append(rune.IsBmp ? (char)rune.Value : StandIn(rune));
            index += rune.Utf16SequenceLength;
        }
        offsets.Add(index);

        var shadowText = shadow.ToString();
        var position = 0;
        foreach (Match match in _splitPattern.Matches(shadowText))
        {
            if (match.Length == 0)
                continue;
            if (match.Index > position)
                yield return text[offsets[position]..offsets[match.Index]];
            yield return text[offsets[match.Index]..offsets[match.Index + match.Length]];
            position = match.Index + match.Length;
        }

        if (position < shadowText.Length)
            yield return text[offsets[position]..offsets[shadowText.Length]];
    }

    private static char StandIn(Rune rune)
    {
        if (Rune.IsLetter(rune))
            return AstralLetter;
        return Rune.IsNumber(rune) ? AstralNumber : AstralSymbol;
    }

    private int[] EncodePiece(string piece)
    {
        if (_cache.TryGetValue(piece, out var cached))
            return cached;

        var symbols = Encoding.UTF8.GetBytes(piece).Select(value => ByteToSymbol[value]).ToList();
        while (symbols.Count > 1)
        {
            var bestRank = int.MaxValue;
            (string Left, string Right) bestPair = default;
            for (var i = 0; i < symbols.Count - 1; i++)
            {
                if (_mergeRanks.TryGetValue((symbols[i], symbols[i + 1]), out var pairRank) && pairRank < bestRank)
                {
                    bestRank = pairRank;
                    bestPair = (symbols[i], symbols[i + 1]);
                }
            }

            if (bestRank == int.MaxValue)
                break;

            var merged = new List<string>(symbols.Count);
            for (var i = 0; i < symbols.Count; i++)
            {
                if (i < symbols.Count - 1 && symbols[i] == bestPair.Left && symbols[i + 1] == bestPair.Right)
                {
                    merged.Add(bestPair.Left + bestPair.Right);
                    i++;
                }
                else
                {
                    merged.Add(symbols[i]);
                }
            }
            symbols = merged;
        }

        var ids = new int[symbols.Count];
        for (var i = 0; i < ids.Length; i++)
        {
            if (!_vocabulary.TryGetValue(symbols[i], out ids[i]))
                throw new InvalidDataException($"Token '{symbols[i]}' is missing from the OmniVoice vocabulary.");
        }

        _cache[piece] = ids;
        return ids;
    }

    private static string[] BuildByteSymbols()
    {
        var symbols = new string[256];
        var extra = 0;
        for (var value = 0; value < 256; value++)
        {
            var printable = value is >= '!' and <= '~' or >= 0xA1 and <= 0xAC or >= 0xAE and <= 0xFF;
            symbols[value] = ((char)(printable ? value : 256 + extra++)).ToString();
        }
        return symbols;
    }
}