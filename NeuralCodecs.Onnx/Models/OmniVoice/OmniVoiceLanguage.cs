using System.Diagnostics;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Resolves language IDs and names using the table shipped with OmniVoice.
/// </summary>
internal sealed class OmniVoiceLanguageMap
{
    private const string ResourceSuffix = "omnivoice_languages.json";

    private readonly HashSet<string> _ids;
    private readonly Dictionary<string, string> _nameToId;

    private OmniVoiceLanguageMap(Dictionary<string, string> nameToId)
    {
        _nameToId = nameToId;
        _ids = new HashSet<string>(nameToId.Values, StringComparer.Ordinal);
    }

    public IReadOnlySet<string> LanguageIds => _ids;
    public IReadOnlyCollection<string> LanguageNames => _nameToId.Keys;

    public static OmniVoiceLanguageMap LoadEmbedded()
    {
        var assembly = typeof(OmniVoiceLanguageMap).Assembly;
        var resource = assembly.GetManifestResourceNames().Single(name => name.EndsWith(ResourceSuffix, StringComparison.Ordinal));
        using var stream = assembly.GetManifestResourceStream(resource)!;
        var table = JsonSerializer.Deserialize<Dictionary<string, string>>(stream)
            ?? throw new InvalidDataException("The OmniVoice language table is empty.");
        return new OmniVoiceLanguageMap(new Dictionary<string, string>(table, StringComparer.Ordinal));
    }

    /// <summary>
    /// Returns a language ID, or null for language-agnostic generation.
    /// </summary>
    public string? Resolve(string? language)
    {
        if (language is null || language.Equals("none", StringComparison.OrdinalIgnoreCase))
            return null;
        if (_ids.Contains(language))
            return language;
        if (_nameToId.TryGetValue(language.ToLowerInvariant(), out var id))
            return id;

        Trace.TraceWarning(
            $"Language '{language}' is not recognized. Use an ID such as 'en' or a name such as 'English'. " +
            "Falling back to language-agnostic mode.");
        return null;
    }
}

/// <summary>
/// Validates and normalizes voice-design instructions.
/// </summary>
internal sealed class VoiceDesignResolver
{
    private static readonly (string English, string Chinese)[][] PairedCategories =
    [
        [("male", "男"), ("female", "女")],
        [("child", "儿童"), ("teenager", "少年"), ("young adult", "青年"), ("middle-aged", "中年"), ("elderly", "老年")],
        [("very low pitch", "极低音调"), ("low pitch", "低音调"), ("moderate pitch", "中音调"), ("high pitch", "高音调"), ("very high pitch", "极高音调")],
        [("whisper", "耳语")],
    ];

    private static readonly string[] Accents =
    [
        "american accent", "british accent", "australian accent", "chinese accent", "canadian accent",
        "indian accent", "korean accent", "portuguese accent", "russian accent", "japanese accent",
    ];

    private static readonly string[] Dialects =
    [
        "河南话", "陕西话", "四川话", "贵州话", "云南话", "桂林话",
        "济南话", "石家庄话", "甘肃话", "宁夏话", "青岛话", "东北话",
    ];

    private readonly Dictionary<string, string> _englishToChinese = new(StringComparer.Ordinal);
    private readonly Dictionary<string, string> _chineseToEnglish = new(StringComparer.Ordinal);
    private readonly List<HashSet<string>> _exclusiveCategories = [];
    private readonly HashSet<string> _valid = new(StringComparer.Ordinal);

    public VoiceDesignResolver()
    {
        foreach (var category in PairedCategories)
        {
            var members = new HashSet<string>(StringComparer.Ordinal);
            foreach (var (english, chinese) in category)
            {
                _englishToChinese[english] = chinese;
                _chineseToEnglish[chinese] = english;
                members.Add(english);
                members.Add(chinese);
            }
            _exclusiveCategories.Add(members);
            _valid.UnionWith(members);
        }

        _exclusiveCategories.Add(new HashSet<string>(Accents, StringComparer.Ordinal));
        _exclusiveCategories.Add(new HashSet<string>(Dialects, StringComparer.Ordinal));
        _valid.UnionWith(Accents);
        _valid.UnionWith(Dialects);
    }

    public string? Resolve(string? instruct, bool useChinese)
    {
        var value = instruct?.Trim();
        if (string.IsNullOrEmpty(value))
            return null;

        var normalized = new List<string>();
        var unknown = new List<string>();
        foreach (var raw in Regex.Split(value, @"\s*[,，]\s*").Where(item => item.Length > 0))
        {
            var item = raw.Trim().ToLowerInvariant();
            if (_valid.Contains(item))
            {
                normalized.Add(item);
                continue;
            }

            var suggestion = ClosestMatch(item);
            unknown.Add(suggestion is null
                ? $"  '{raw}' -> '{item}' (unsupported)"
                : $"  '{raw}' -> '{item}' (unsupported; did you mean '{suggestion}'?)");
        }

        if (unknown.Count > 0)
        {
            var english = _valid.Where(item => !OmniVoiceText.ContainsChinese(item)).Order(StringComparer.Ordinal);
            var chinese = _valid.Where(OmniVoiceText.ContainsChinese).Order(StringComparer.Ordinal);
            throw new ArgumentException(
                $"Unsupported instruct items found in {value}:\n{string.Join('\n', unknown)}\n\n" +
                $"Valid English items: {string.Join(", ", english)}\nValid Chinese items: {string.Join("，", chinese)}\n\n" +
                "Tip: Use only English or only Chinese instructs. English instructs should use comma + space " +
                "(e.g. 'male, indian accent'),\nChinese instructs should use full-width comma (e.g. '男，河南话').");
        }

        var hasDialect = normalized.Any(item => item.EndsWith('话'));
        var hasAccent = normalized.Any(item => item.Contains(" accent", StringComparison.Ordinal));
        if (hasDialect && hasAccent)
        {
            throw new ArgumentException(
                "Cannot mix Chinese dialect and English accent in a single instruct. " +
                "Dialects are for Chinese speech, accents for English speech.");
        }

        if (hasDialect)
            useChinese = true;
        else if (hasAccent)
            useChinese = false;

        var map = useChinese ? _englishToChinese : _chineseToEnglish;
        normalized = [.. normalized.Select(item => map.GetValueOrDefault(item, item))];

        var conflicts = _exclusiveCategories
            .Select(category => normalized.Where(category.Contains).ToList())
            .Where(hits => hits.Count > 1)
            .Select(hits => string.Join(" vs ", hits.Select(hit => $"'{hit}'")))
            .ToList();
        if (conflicts.Count > 0)
        {
            throw new ArgumentException(
                $"Conflicting instruct items within the same category: {string.Join("; ", conflicts)}. " +
                "Each category (gender, age, pitch, style, accent, dialect) allows at most one item.");
        }

        return string.Join(normalized.Any(OmniVoiceText.ContainsChinese) ? "，" : ", ", normalized);
    }

    private string? ClosestMatch(string candidate)
    {
        string? best = null;
        var bestScore = 0.6;
        foreach (var valid in _valid)
        {
            var score = SequenceRatio(candidate, valid);
            if (score > bestScore || (score == bestScore && best is not null && string.CompareOrdinal(valid, best) > 0))
            {
                bestScore = score;
                best = valid;
            }
        }
        return best;
    }

    private static double SequenceRatio(string first, string second)
    {
        var total = first.Length + second.Length;
        return total == 0 ? 1.0 : 2.0 * MatchingCharacters(first, 0, first.Length, second, 0, second.Length) / total;
    }

    private static int MatchingCharacters(string a, int aLow, int aHigh, string b, int bLow, int bHigh)
    {
        int bestA = aLow, bestB = bLow, bestSize = 0;
        for (var i = aLow; i < aHigh; i++)
        {
            for (var j = bLow; j < bHigh; j++)
            {
                var size = 0;
                while (i + size < aHigh && j + size < bHigh && a[i + size] == b[j + size])
                    size++;
                if (size > bestSize)
                    (bestA, bestB, bestSize) = (i, j, size);
            }
        }

        if (bestSize == 0)
            return 0;
        return bestSize
            + MatchingCharacters(a, aLow, bestA, b, bLow, bestB)
            + MatchingCharacters(a, bestA + bestSize, aHigh, b, bestB + bestSize, bHigh);
    }
}