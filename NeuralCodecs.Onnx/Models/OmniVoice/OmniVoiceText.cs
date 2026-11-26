using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.OmniVoice;

/// <summary>
/// Text preparation matching omnivoice.utils.text and the OmniVoice model helpers.
/// </summary>
public static class OmniVoiceText
{
    private static readonly Regex NonverbalPattern = new(
        @"\[(laughter|sigh|confirmation-en|question-en|question-ah|question-oh|" +
        @"question-ei|question-yi|surprise-ah|surprise-oh|surprise-wa|" +
        @"surprise-yo|dissatisfaction-hnn)\]",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private static readonly Regex NewLines = new(@"[\r\n]+", RegexOptions.Compiled);
    private static readonly Regex SpacesAndTabs = new(@"[ \t]+", RegexOptions.Compiled);

    private static readonly Regex SpaceAroundChinese = new(
        @"(?<=[一-鿿])\s+|\s+(?=[一-鿿])", RegexOptions.Compiled);

    private static readonly HashSet<string> SplitPunctuation = Characters(".,;:!?。，；：！？");
    private static readonly HashSet<string> ClosingMarks = Characters("\"'“”‘’）]》>」】");
    private static readonly HashSet<string> EndPunctuation = Characters(";:,.!?…)]}\"'“”‘’；：，。！？、）】");

    private static readonly HashSet<string> Abbreviations = new(StringComparer.Ordinal)
    {
        "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Rev.", "Fr.", "Hon.", "Pres.", "Gov.",
        "Capt.", "Gen.", "Sen.", "Rep.", "Col.", "Maj.", "Lt.", "Cmdr.", "Sgt.", "Cpl.", "Co.",
        "Corp.", "Inc.", "Ltd.", "Est.", "Dept.", "St.", "Ave.", "Blvd.", "Rd.", "Mt.", "Ft.", "No.",
        "Jan.", "Feb.", "Mar.", "Apr.", "Aug.", "Sep.", "Sept.", "Oct.", "Nov.", "Dec.", "i.e.",
        "e.g.", "vs.", "Vs.", "Etc.", "approx.", "fig.", "def.",
    };

    public static bool ContainsChinese(string text) => text.Any(c => c is >= '一' and <= '鿿');

    public static int CodePointLength(string text)
    {
        var count = 0;
        foreach (var _ in text.EnumerateRunes())
            count++;
        return count;
    }

    public static string CombineText(string text, string? refText = null)
    {
        var full = string.IsNullOrEmpty(refText) ? text.Trim() : refText.Trim() + " " + text.Trim();
        full = NewLines.Replace(full, "");
        full = full.Replace('（', '(').Replace('）', ')');
        full = SpacesAndTabs.Replace(full, " ");
        return SpaceAroundChinese.Replace(full, "");
    }

    public static string AddPunctuation(string text)
    {
        var trimmed = text.Trim();
        if (trimmed.Length == 0)
            return trimmed;

        var last = trimmed.EnumerateRunes().Last().ToString();
        if (EndPunctuation.Contains(last))
            return trimmed;
        return trimmed + (ContainsChinese(trimmed) ? "。" : ".");
    }

    /// <summary>
    /// Splits at punctuation, avoids common abbreviations, and merges short sentences.
    /// </summary>
    public static List<string> ChunkTextPunctuation(string text, int chunkLength, int? minChunkLength = null)
    {
        var sentences = new List<List<string>>();
        var current = new List<string>();
        foreach (var rune in text.EnumerateRunes())
        {
            var token = rune.ToString();
            if (current.Count == 0 && sentences.Count != 0
                && (SplitPunctuation.Contains(token) || ClosingMarks.Contains(token)))
            {
                sentences[^1].Add(token);
                continue;
            }

            current.Add(token);
            if (!SplitPunctuation.Contains(token))
                continue;

            var isAbbreviation = false;
            if (token == ".")
            {
                var words = string.Concat(current).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
                isAbbreviation = words.Length > 0 && Abbreviations.Contains(words[^1]);
            }

            if (!isAbbreviation)
            {
                sentences.Add(current);
                current = [];
            }
        }

        if (current.Count != 0)
            sentences.Add(current);

        var merged = new List<List<string>>();
        var chunk = new List<string>();
        foreach (var sentence in sentences)
        {
            if (chunk.Count + sentence.Count <= chunkLength)
            {
                chunk.AddRange(sentence);
            }
            else
            {
                if (chunk.Count > 0)
                    merged.Add(chunk);
                chunk = sentence;
            }
        }

        if (chunk.Count > 0)
            merged.Add(chunk);

        var final = merged;
        if (minChunkLength is { } minimum)
        {
            var firstIsShort = merged.Count > 0 && merged[0].Count < minimum;
            final = [];
            for (var i = 0; i < merged.Count; i++)
            {
                if (i == 1 && firstIsShort)
                    final[^1].AddRange(merged[i]);
                else if (merged[i].Count >= minimum || final.Count == 0)
                    final.Add(merged[i]);
                else
                    final[^1].AddRange(merged[i]);
            }
        }

        return [.. final.Select(pieces => string.Concat(pieces).Trim()).Where(value => value.Length > 0)];
    }

    /// <summary>
    /// Tokenizes text while encoding each non-verbal tag independently of its context.
    /// </summary>
    public static long[] TokenizeWithNonverbalTags(string text, OmniVoiceTextTokenizer tokenizer)
    {
        var ids = new List<long>();
        var lastEnd = 0;
        foreach (Match match in NonverbalPattern.Matches(text))
        {
            if (match.Index > lastEnd)
                ids.AddRange(tokenizer.Encode(text[lastEnd..match.Index]));
            ids.AddRange(tokenizer.Encode(match.Value));
            lastEnd = match.Index + match.Length;
        }

        if (lastEnd < text.Length)
            ids.AddRange(tokenizer.Encode(text[lastEnd..]));
        return ids.Count > 0 ? [.. ids] : tokenizer.Encode(text);
    }

    private static HashSet<string> Characters(string values)
    {
        var set = new HashSet<string>(StringComparer.Ordinal);
        foreach (var rune in values.EnumerateRunes())
            set.Add(rune.ToString());
        return set;
    }
}

/// <summary>
/// Estimates output frames from per-script phonetic weights, matching RuleDurationEstimator.
/// </summary>
public sealed class RuleDurationEstimator
{
    private const double Cjk = 3.0, Hangul = 2.5, Kana = 2.2, Ethiopic = 3.0, Yi = 3.0, Indic = 1.8;
    private const double ThaiLao = 1.5, KhmerMyanmar = 1.8, Arabic = 1.5, Hebrew = 1.5, Latin = 1.0;
    private const double Cyrillic = 1.0, Greek = 1.0, Armenian = 1.0, Georgian = 1.0, Punctuation = 0.5;
    private const double Space = 0.2, Digit = 3.5, Mark = 0.0, Default = 1.0;

    private static readonly (int End, double Weight)[] Ranges =
    [
        (0x02AF, Latin), (0x03FF, Greek), (0x052F, Cyrillic), (0x058F, Armenian), (0x05FF, Hebrew),
        (0x077F, Arabic), (0x089F, Arabic), (0x08FF, Arabic), (0x097F, Indic), (0x09FF, Indic),
        (0x0A7F, Indic), (0x0AFF, Indic), (0x0B7F, Indic), (0x0BFF, Indic), (0x0C7F, Indic),
        (0x0CFF, Indic), (0x0D7F, Indic), (0x0DFF, Indic), (0x0EFF, ThaiLao), (0x0FFF, Indic),
        (0x109F, KhmerMyanmar), (0x10FF, Georgian), (0x11FF, Hangul), (0x137F, Ethiopic), (0x139F, Ethiopic),
        (0x13FF, Default), (0x167F, Default), (0x169F, Default), (0x16FF, Default), (0x171F, Default),
        (0x173F, Default), (0x175F, Default), (0x177F, Default), (0x17FF, KhmerMyanmar), (0x18AF, Default),
        (0x18FF, Default), (0x194F, Indic), (0x19DF, Indic), (0x19FF, KhmerMyanmar), (0x1A1F, Indic),
        (0x1AAF, Indic), (0x1B7F, Indic), (0x1BBF, Indic), (0x1BFF, Indic), (0x1C4F, Indic),
        (0x1C7F, Indic), (0x1C8F, Cyrillic), (0x1CBF, Georgian), (0x1CCF, Indic), (0x1CFF, Indic),
        (0x1D7F, Latin), (0x1DBF, Latin), (0x1DFF, Default), (0x1EFF, Latin), (0x309F, Kana),
        (0x30FF, Kana), (0x312F, Cjk), (0x318F, Hangul), (0x9FFF, Cjk), (0xA4CF, Yi),
        (0xA4FF, Default), (0xA63F, Default), (0xA69F, Cyrillic), (0xA6FF, Default), (0xA7FF, Latin),
        (0xA82F, Indic), (0xA87F, Default), (0xA8DF, Indic), (0xA8FF, Indic), (0xA92F, Indic),
        (0xA95F, Indic), (0xA97F, Hangul), (0xA9DF, Indic), (0xA9FF, KhmerMyanmar), (0xAA5F, Indic),
        (0xAA7F, KhmerMyanmar), (0xAADF, Indic), (0xAAFF, Indic), (0xAB2F, Ethiopic), (0xAB6F, Latin),
        (0xABBF, Default), (0xABFF, Indic), (0xD7AF, Hangul), (0xFAFF, Cjk), (0xFDFF, Arabic),
        (0xFE6F, Default), (0xFEFF, Arabic), (0xFFEF, Latin),
    ];

    public double CalculateTotalWeight(string text)
    {
        var total = 0.0;
        foreach (var rune in text.EnumerateRunes())
            total += CharacterWeight(rune);
        return total;
    }

    public double EstimateDuration(
        string targetText, string refText, double refDuration, double lowThreshold = 50, double boostStrength = 3)
    {
        if (refDuration <= 0 || string.IsNullOrEmpty(refText))
            return 0;

        var refWeight = CalculateTotalWeight(refText);
        if (refWeight == 0)
            return 0;

        var speedFactor = refWeight / refDuration;
        var estimated = CalculateTotalWeight(targetText) / speedFactor;
        return estimated < lowThreshold
            ? lowThreshold * Math.Pow(estimated / lowThreshold, 1.0 / boostStrength)
            : estimated;
    }

    private static double CharacterWeight(Rune rune)
    {
        var code = rune.Value;
        if (code is >= 65 and <= 90 or >= 97 and <= 122)
            return Latin;
        if (code == 32)
            return Space;
        if (code == 0x0640)
            return Mark;

        switch (Rune.GetUnicodeCategory(rune))
        {
            case UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark:
                return Mark;

            case UnicodeCategory.ConnectorPunctuation or UnicodeCategory.DashPunctuation or UnicodeCategory.OpenPunctuation
                or UnicodeCategory.ClosePunctuation or UnicodeCategory.InitialQuotePunctuation
                or UnicodeCategory.FinalQuotePunctuation or UnicodeCategory.OtherPunctuation
                or UnicodeCategory.MathSymbol or UnicodeCategory.CurrencySymbol
                or UnicodeCategory.ModifierSymbol or UnicodeCategory.OtherSymbol:
                return Punctuation;

            case UnicodeCategory.SpaceSeparator or UnicodeCategory.LineSeparator or UnicodeCategory.ParagraphSeparator:
                return Space;

            case UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber or UnicodeCategory.OtherNumber:
                return Digit;
        }

        var low = 0;
        var high = Ranges.Length;
        while (low < high)
        {
            var middle = (low + high) / 2;
            if (Ranges[middle].End < code)
                low = middle + 1;
            else
                high = middle;
        }

        if (low < Ranges.Length)
            return Ranges[low].Weight;
        return code > 0x20000 ? Cjk : Default;
    }
}