using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

internal sealed record NormalizedSpan(
    int OriginalStartChar, int OriginalEndChar,
    int NormalizedStartChar, int NormalizedEndChar, string Reason)
{
    public int NormalizedStartChar { get; set; } = NormalizedStartChar;
    public int NormalizedEndChar { get; set; } = NormalizedEndChar;
}

internal sealed record NormalizedTextResult(string Text, List<NormalizedSpan> Spans);

internal static partial class TextNormalizer
{
    private static readonly Dictionary<string, string> CurrencySymbols = new()
    {
        ["$"] = "dollar",
        ["€"] = "euro",
        ["£"] = "pound",
        ["¥"] = "yen",
        ["₹"] = "rupee",
        ["₩"] = "won",
        ["₿"] = "bitcoin"
    };

    private static readonly Dictionary<string, string> Months = new()
    {
        ["jan"] = "January",
        ["january"] = "January",
        ["feb"] = "February",
        ["february"] = "February",
        ["mar"] = "March",
        ["march"] = "March",
        ["apr"] = "April",
        ["april"] = "April",
        ["may"] = "May",
        ["jun"] = "June",
        ["june"] = "June",
        ["jul"] = "July",
        ["july"] = "July",
        ["aug"] = "August",
        ["august"] = "August",
        ["sep"] = "September",
        ["sept"] = "September",
        ["september"] = "September",
        ["oct"] = "October",
        ["october"] = "October",
        ["nov"] = "November",
        ["november"] = "November",
        ["dec"] = "December",
        ["december"] = "December"
    };

    private static readonly Dictionary<string, string> CommonAbbreviations = new()
    {
        ["dr"] = "Doctor",
        ["prof"] = "Professor",
        ["mr"] = "Mister",
        ["mrs"] = "Misses",
        ["ms"] = "Ms",
        ["fig"] = "Figure",
        ["figs"] = "Figures",
        ["pp"] = "pages",
        ["p"] = "page",
        ["ch"] = "chapter",
        ["sec"] = "section"
    };

    private static readonly Dictionary<char, string> DigitWords = new()
    {
        ['0'] = "zero",
        ['1'] = "one",
        ['2'] = "two",
        ['3'] = "three",
        ['4'] = "four",
        ['5'] = "five",
        ['6'] = "six",
        ['7'] = "seven",
        ['8'] = "eight",
        ['9'] = "nine"
    };

    [GeneratedRegex(@"https?://\S+|www\.\S+")]
    private static partial Regex UrlRegex();

    [GeneratedRegex(@"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", RegexOptions.IgnoreCase)]
    private static partial Regex EmailRegex();

    [GeneratedRegex(@"#\w+")]
    private static partial Regex HashtagRegex();

    [GeneratedRegex(@"@\w+")]
    private static partial Regex MentionRegex();

    [GeneratedRegex(@"<[^>]+>")]
    private static partial Regex HtmlRegex();

    [GeneratedRegex(@"[^\w\s.,?!;:\-\u2014\u2013\u2026]")]
    private static partial Regex PunctRegex();

    [GeneratedRegex(@"\s+")]
    private static partial Regex SpacesRegex();

    [GeneratedRegex(@"(?<![a-zA-Z])-?[\d,]+(?:\.\d+)?")]
    private static partial Regex NumberRegex();

    [GeneratedRegex(@"\b(\d+)(st|nd|rd|th)\b", RegexOptions.IgnoreCase)]
    private static partial Regex OrdinalRegex();

    [GeneratedRegex(@"(-?[\d,]+(?:\.\d+)?)\s*%")]
    private static partial Regex PercentRegex();

    [GeneratedRegex(@"([$€£¥₹₩₿])\s*([\d,]+(?:\.\d+)?)\s*([KMBT])?(?![a-zA-Z\d])")]
    private static partial Regex CurrencyRegex();

    [GeneratedRegex(@"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)?\b", RegexOptions.IgnoreCase)]
    private static partial Regex TimeRegex();

    [GeneratedRegex(@"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?\b", RegexOptions.IgnoreCase)]
    private static partial Regex ReadAloudTimeRegex();

    [GeneratedRegex(@"(?<!\w)(\d+)-(\d+)(?!\w)")]
    private static partial Regex RangeRegex();

    [GeneratedRegex(@"\b([a-zA-Z][a-zA-Z0-9]*)-(\d[\d.]*)(?=[^\d.]|$)")]
    private static partial Regex ModelVerRegex();

    [GeneratedRegex(@"(\d+(?:\.\d+)?)\s*(km|kg|mg|ml|gb|mb|kb|tb|hz|khz|mhz|ghz|mph|kph|°[cCfF]|[cCfF]°|ms|ns|µs)\b",
        RegexOptions.IgnoreCase)]
    private static partial Regex UnitRegex();

    [GeneratedRegex(@"(?<![a-zA-Z])(\d+(?:\.\d+)?)\s*([KMBT])(?![a-zA-Z\d])")]
    private static partial Regex ScaleSuffixRegex();

    [GeneratedRegex(@"(?<![a-zA-Z\d])(-?\d+(?:\.\d+)?)[eE]([+-]?\d+)(?![a-zA-Z\d])")]
    private static partial Regex SciRegex();

    [GeneratedRegex(@"\b(\d+)\s*/\s*(\d+)\b")]
    private static partial Regex FractionRegex();

    [GeneratedRegex(@"\b(\d{1,3})0s\b")]
    private static partial Regex DecadeRegex();

    [GeneratedRegex(@"(?<!\d)\.([\d])")]
    private static partial Regex LeadingDecimalRegex();

    [GeneratedRegex(@"\b(M{0,4})(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})\b")]
    private static partial Regex RomanRegex();

    [GeneratedRegex(@"(?<!\d)(-)\.([\d])")]
    private static partial Regex NegativeLeadingDecimalRegex();

    [GeneratedRegex(@"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b")]
    private static partial Regex IpAddressRegex();

    [GeneratedRegex(@"(?<!\d-)(?<!\d)\b(\d{1,2})-(\d{3})-(\d{3})-(\d{4})\b(?!-\d)")]
    private static partial Regex InternationalPhoneRegex();

    [GeneratedRegex(@"(?<!\d-)(?<!\d)\b(\d{3})-(\d{3})-(\d{4})\b(?!-\d)")]
    private static partial Regex TenDigitPhoneRegex();

    [GeneratedRegex(@"(?<!\d-)\b(\d{3})-(\d{4})\b(?!-\d)")]
    private static partial Regex SevenDigitPhoneRegex();

    [GeneratedRegex("^https?://", RegexOptions.IgnoreCase)]
    private static partial Regex UrlSchemeRegex();

    [GeneratedRegex(@"^www\.", RegexOptions.IgnoreCase)]
    private static partial Regex UrlWwwRegex();

    private const string MonthAlternatives =
        @"Jan\.?|January|Feb\.?|February|Mar\.?|March|Apr\.?|April|May|" +
        @"Jun\.?|June|Jul\.?|July|Aug\.?|August|Sep\.?|Sept\.?|September|" +
        @"Oct\.?|October|Nov\.?|November|Dec\.?|December";

    [GeneratedRegex(@"\b(" + MonthAlternatives + @")\s+(\d{1,2})(?:st|nd|rd|th)?(?:,)?\s+(\d{4})\b", RegexOptions.IgnoreCase)]
    private static partial Regex MonthDayYearRegex();

    [GeneratedRegex(@"\b(" + MonthAlternatives + @")\s+(\d{4})\b", RegexOptions.IgnoreCase)]
    private static partial Regex MonthYearRegex();

    [GeneratedRegex(@"\bet\s+al\.", RegexOptions.IgnoreCase)]
    private static partial Regex EtAlRegex();

    [GeneratedRegex(@"\b(Dr|Prof|Mr|Mrs|Ms|Fig|Figs|pp|p|ch|sec)\.", RegexOptions.IgnoreCase)]
    private static partial Regex AbbreviationRegex();

    [GeneratedRegex(@"\b[vV]?\d+(?:\.\d+){2,}\b")]
    private static partial Regex DottedVersionRegex();

    [GeneratedRegex(
        @"\b(war|chapter|part|volume|act|scene|book|section|article|" +
        @"king|queen|pope|louis|henry|edward|george|william|james|" +
        @"phase|round|level|stage|class|type|version|episode|season)\b",
        RegexOptions.IgnoreCase)]
    private static partial Regex TitleWordsRegex();

    public static string NormalizeUnicode(string text, NormalizationForm form = NormalizationForm.FormC)
        => text.Normalize(form);

    public static string RemoveAccents(string text)
    {
        string nfd = text.Normalize(NormalizationForm.FormD);
        var sb = new StringBuilder();
        foreach (char c in nfd)
        {
            if (CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark)
                sb.Append(c);
        }

        return sb.ToString().Normalize(NormalizationForm.FormC);
    }

    public static string RemoveUrls(string text) => UrlRegex().Replace(text, "").Trim();

    public static string RemoveEmails(string text) => EmailRegex().Replace(text, "").Trim();

    public static string RemoveHtmlTags(string text) => HtmlRegex().Replace(text, " ");

    public static string RemoveHashtags(string text) => HashtagRegex().Replace(text, "");

    public static string RemoveMentions(string text) => MentionRegex().Replace(text, "");

    public static string RemovePunctuation(string text) => PunctRegex().Replace(text, " ");

    public static string RemoveExtraWhitespace(string text) => SpacesRegex().Replace(text, " ").Trim();

    public static string ExpandOrdinals(string text) =>
        OrdinalRegex().Replace(text, m => NumberWords.OrdinalSuffix(int.Parse(m.Groups[1].Value)));

    public static string ExpandPercentages(string text) =>
        PercentRegex().Replace(text, m =>
        {
            string raw = m.Groups[1].Value.Replace(",", "");
            return (raw.Contains('.') ? NumberWords.FloatToWords(raw) : NumberWords.ToWords(long.Parse(raw))) + " percent";
        });

    private static readonly Dictionary<string, string> ScaleMap = new()
    { ["K"] = "thousand", ["M"] = "million", ["B"] = "billion", ["T"] = "trillion" };

    public static string ExpandCurrency(string text) =>
        CurrencyRegex().Replace(text, m =>
        {
            string symbol = m.Groups[1].Value;
            string raw = m.Groups[2].Value.Replace(",", "");
            string? scaleSuffix = m.Groups[3].Success ? m.Groups[3].Value : null;
            string unit = CurrencySymbols.GetValueOrDefault(symbol, "");

            if (scaleSuffix != null)
            {
                string scaleWord = ScaleMap[scaleSuffix];
                string num = raw.Contains('.') ? NumberWords.FloatToWords(raw) : NumberWords.ToWords(long.Parse(raw));
                return $"{num} {scaleWord} {unit}{(unit.Length > 0 ? "s" : "")}".Trim();
            }

            if (raw.Contains('.'))
            {
                int dot = raw.IndexOf('.');
                string intPart = raw[..dot];
                string decPart = raw[(dot + 1)..];
                int decVal = int.Parse(decPart.PadRight(2, '0')[..2]);
                string intWords = NumberWords.ToWords(long.Parse(intPart));
                string result = unit.Length > 0 ? $"{intWords} {unit}s" : intWords;
                if (decVal != 0)
                {
                    string cents = NumberWords.ToWords(decVal);
                    result += $" and {cents} cent{(decVal != 1 ? "s" : "")}";
                }
                return result;
            }
            else
            {
                long val = long.Parse(raw);
                string words = NumberWords.ToWords(val);
                return unit.Length > 0 ? $"{words} {unit}{(val != 1 ? "s" : "")}" : words;
            }
        });

    public static string ExpandTime(string text) =>
        TimeRegex().Replace(text, m =>
        {
            int h = int.Parse(m.Groups[1].Value);
            int mins = int.Parse(m.Groups[2].Value);
            string suffix = m.Groups[4].Success ? " " + m.Groups[4].Value.ToLowerInvariant() : "";
            string hWords = NumberWords.ToWords(h);

            if (mins == 0) return m.Groups[4].Success ? $"{hWords}{suffix}" : $"{hWords} hundred{suffix}";
            if (mins < 10) return $"{hWords} oh {NumberWords.ToWords(mins)}{suffix}";
            return $"{hWords} {NumberWords.ToWords(mins)}{suffix}";
        });

    public static string ExpandRanges(string text) =>
        RangeRegex().Replace(text, m =>
            $"{NumberWords.ToWords(long.Parse(m.Groups[1].Value))} to {NumberWords.ToWords(long.Parse(m.Groups[2].Value))}");

    public static string ExpandModelNames(string text) =>
        ModelVerRegex().Replace(text, m => $"{m.Groups[1].Value} {m.Groups[2].Value}");

    private static readonly Dictionary<string, string> UnitMap = new()
    {
        ["km"] = "kilometers",
        ["kg"] = "kilograms",
        ["mg"] = "milligrams",
        ["ml"] = "milliliters",
        ["gb"] = "gigabytes",
        ["mb"] = "megabytes",
        ["kb"] = "kilobytes",
        ["tb"] = "terabytes",
        ["hz"] = "hertz",
        ["khz"] = "kilohertz",
        ["mhz"] = "megahertz",
        ["ghz"] = "gigahertz",
        ["mph"] = "miles per hour",
        ["kph"] = "kilometers per hour",
        ["ms"] = "milliseconds",
        ["ns"] = "nanoseconds",
        ["µs"] = "microseconds",
        ["°c"] = "degrees Celsius",
        ["c°"] = "degrees Celsius",
        ["°f"] = "degrees Fahrenheit",
        ["f°"] = "degrees Fahrenheit"
    };

    public static string ExpandUnits(string text) =>
        UnitRegex().Replace(text, m =>
        {
            string raw = m.Groups[1].Value;
            string unit = m.Groups[2].Value.ToLowerInvariant();
            string expanded = UnitMap.GetValueOrDefault(unit, m.Groups[2].Value);
            string num = raw.Contains('.') ? NumberWords.FloatToWords(raw) : NumberWords.ToWords(long.Parse(raw));
            return $"{num} {expanded}";
        });

    public static string ExpandRomanNumerals(string text) =>
        RomanRegex().Replace(text, m =>
        {
            string roman = m.Value;
            if (roman.Length == 0) return roman;
            if (roman.Length == 1 && "IVX".Contains(roman))
            {
                int start = m.Index;
                string preceding = text[Math.Max(0, start - 30)..start];
                if (!TitleWordsRegex().IsMatch(preceding)) return roman;
            }
            try
            {
                int val = NumberWords.RomanToInt(roman);
                return val == 0 ? roman : NumberWords.ToWords(val);
            }
            catch { return roman; }
        });

    public static string NormalizeLeadingDecimals(string text)
    {
        text = NegativeLeadingDecimalRegex().Replace(text, "${1}0.$2");
        return LeadingDecimalRegex().Replace(text, "0.$1");
    }

    public static string ExpandScientificNotation(string text) =>
        SciRegex().Replace(text, m =>
        {
            string coeffRaw = m.Groups[1].Value;
            int exp = int.Parse(m.Groups[2].Value);
            string coeffWords = coeffRaw.Contains('.') ? NumberWords.FloatToWords(coeffRaw) : NumberWords.ToWords(long.Parse(coeffRaw));
            string expWords = NumberWords.ToWords(Math.Abs(exp));
            string sign = exp < 0 ? "negative " : "";
            return $"{coeffWords} times ten to the {sign}{expWords}";
        });

    public static string ExpandScaleSuffixes(string text) =>
        ScaleSuffixRegex().Replace(text, m =>
        {
            string raw = m.Groups[1].Value;
            string suffix = m.Groups[2].Value;
            string scaleWord = ScaleMap.GetValueOrDefault(suffix, suffix);
            string num = raw.Contains('.') ? NumberWords.FloatToWords(raw) : NumberWords.ToWords(long.Parse(raw));
            return $"{num} {scaleWord}";
        });

    public static string ExpandFractions(string text) =>
        FractionRegex().Replace(text, m =>
        {
            int num = int.Parse(m.Groups[1].Value);
            int den = int.Parse(m.Groups[2].Value);
            if (den == 0) return m.Value;
            string numWords = NumberWords.ToWords(num);
            string denomWord = den switch
            {
                2 => num == 1 ? "half" : "halves",
                4 => num == 1 ? "quarter" : "quarters",
                _ => NumberWords.OrdinalSuffix(den) + (num != 1 ? "s" : "")
            };
            return $"{numWords} {denomWord}";
        });

    private static readonly string[] DecadeWords =
        ["hundreds", "tens", "twenties", "thirties", "forties", "fifties", "sixties", "seventies", "eighties", "nineties"];

    public static string ExpandDecades(string text) =>
        DecadeRegex().Replace(text, m =>
        {
            int b = int.Parse(m.Groups[1].Value);
            int decadeDigit = b % 10;
            string decadeWord = DecadeWords[decadeDigit];
            if (b < 10) return decadeWord;
            int century = b / 10;
            return $"{NumberWords.ToWords(century)} {decadeWord}";
        });

    public static string ExpandIpAddresses(string text)
    {
        static string Octet(string s) => string.Join(" ", s.Select(c => DigitWords[c]));
        return IpAddressRegex().Replace(text,
            m => string.Join(" dot ", new[] { m.Groups[1], m.Groups[2], m.Groups[3], m.Groups[4] }
                .Select(g => Octet(g.Value))));
    }

    public static string ExpandPhoneNumbers(string text)
    {
        static string Digits(string s) => string.Join(" ", s.Select(c => DigitWords[c]));
        static string Join(params string[] groups) => string.Join(" ", groups.Select(Digits));

        text = InternationalPhoneRegex().Replace(text,
            m => Join(m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Value, m.Groups[4].Value));
        text = TenDigitPhoneRegex().Replace(text,
            m => Join(m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Value));
        text = SevenDigitPhoneRegex().Replace(text,
            m => Join(m.Groups[1].Value, m.Groups[2].Value));
        return text;
    }

    private static string YearToWords(int year)
    {
        if (year is >= 1900 and <= 1999)
        {
            int rest = year % 100;
            return rest != 0 ? $"nineteen {NumberWords.ToWords(rest)}" : "nineteen hundred";
        }
        if (year is >= 2000 and <= 2009)
        {
            int rest = year % 100;
            return rest != 0 ? $"two thousand {NumberWords.ToWords(rest)}" : "two thousand";
        }
        if (year is >= 2010 and <= 2099)
        {
            int rest = year % 100;
            return rest != 0 ? $"twenty {NumberWords.ToWords(rest)}" : "twenty hundred";
        }
        return NumberWords.ToWords(year);
    }

    private static string NumberOrYearToWords(string raw)
    {
        string cleaned = raw.Replace(",", "");
        if (cleaned.Contains('.')) return NumberWords.FloatToWords(cleaned);
        long value = long.Parse(cleaned);
        return value is >= 1900 and <= 2099 ? YearToWords((int)value) : NumberWords.ToWords(value);
    }

    private static string SpellCharacters(string text)
    {
        var parts = new List<string>();
        foreach (char c in text)
        {
            char lower = char.ToLowerInvariant(c);
            if (char.IsLetter(lower)) parts.Add(lower.ToString());
            else if (char.IsDigit(c)) parts.Add(DigitWords[c]);
            else if (c == '.') parts.Add("dot");
            else if (c == '-') parts.Add("dash");
            else if (c == '_') parts.Add("underscore");
            else if (c == '@') parts.Add("at");
            else if (c == '/') parts.Add("slash");
            else if (c == '?') parts.Add("question mark");
            else if (c == '&') parts.Add("and");
            else if (c == '=') parts.Add("equals");
        }
        return string.Join(" ", parts);
    }

    private static string UrlToWords(string raw)
    {
        string text = UrlSchemeRegex().Replace(raw, "");
        text = UrlWwwRegex().Replace(text, "www dot ");
        return SpellCharacters(text);
    }

    private static string EmailToWords(string raw)
    {
        int at = raw.IndexOf('@');
        string local = raw[..at];
        string domain = raw[(at + 1)..];
        return $"{SpellCharacters(local)} at {SpellCharacters(domain)}";
    }

    private static string VersionToWords(string raw)
    {
        string prefix = "";
        string version = raw;
        if (char.ToLowerInvariant(raw[0]) == 'v')
        {
            prefix = "v ";
            version = raw[1..];
        }
        return prefix + string.Join(" point ", version.Split('.').Select(p => NumberWords.ToWords(long.Parse(p))));
    }

    private static string MonthName(string raw) => Months[raw.TrimEnd('.').ToLowerInvariant()];

    private static string ReplaceReadAloudTime(Match m)
    {
        int h = int.Parse(m.Groups[1].Value);
        int mins = int.Parse(m.Groups[2].Value);
        string? seconds = m.Groups[3].Success ? m.Groups[3].Value : null;
        string? suffixRaw = m.Groups[4].Success ? m.Groups[4].Value : null;
        string suffix = "";
        if (suffixRaw != null)
        {
            char suffixLetter = char.ToLowerInvariant(suffixRaw[0]);
            suffix = suffixLetter == 'a' ? " a m" : " p m";
        }

        if (suffixRaw != null && h > 12) h -= 12;
        string hWords = NumberWords.ToWords(h);
        string result = mins == 0 ? hWords
            : mins < 10 ? $"{hWords} oh {NumberWords.ToWords(mins)}"
            : $"{hWords} {NumberWords.ToWords(mins)}";

        if (seconds != null)
            result += $" and {NumberWords.ToWords(int.Parse(seconds))} seconds";

        return result + suffix;
    }

    private static string ReplaceReadAloudRange(Match m)
    {
        int left = int.Parse(m.Groups[1].Value);
        int right = int.Parse(m.Groups[2].Value);
        if (left is >= 1900 and <= 2099 && right is >= 1900 and <= 2099)
            return $"{YearToWords(left)} to {YearToWords(right)}";
        return $"{NumberWords.ToWords(left)} to {NumberWords.ToWords(right)}";
    }

    public static string ReplaceNumbers(string text, bool replaceFloats = true) =>
        NumberRegex().Replace(text, m =>
        {
            string raw = m.Value.Replace(",", "");
            try
            {
                if (raw.Contains('.') && replaceFloats) return NumberWords.FloatToWords(raw);
                return NumberWords.ToWords((long)double.Parse(raw, CultureInfo.InvariantCulture));
            }
            catch { return m.Value; }
        });

    private sealed record Replacement(int Start, int End, string Text, string Reason);

    private static (string Text, List<int?> Origins) SubWithSpans(
        string text, List<int?> origins, List<NormalizedSpan> spans,
        Regex pattern, Func<Match, string> replace, string reason)
    {
        var matches = pattern.Matches(text).Cast<Match>().ToList();
        if (matches.Count == 0) return (text, origins);

        var replacements = new List<Replacement>();
        foreach (var m in matches)
        {
            string replacement = replace(m);
            if (replacement != m.Value)
                replacements.Add(new Replacement(m.Index, m.Index + m.Length, replacement, reason));
        }
        if (replacements.Count == 0) return (text, origins);

        int MapPos(int pos)
        {
            int shift = 0;
            foreach (var repl in replacements)
            {
                int delta = repl.Text.Length - (repl.End - repl.Start);
                if (pos >= repl.End) shift += delta;
                else if (repl.Start < pos && pos < repl.End) return repl.Start + shift + repl.Text.Length;
                else break;
            }
            return pos + shift;
        }

        foreach (var span in spans)
        {
            span.NormalizedStartChar = MapPos(span.NormalizedStartChar);
            span.NormalizedEndChar = MapPos(span.NormalizedEndChar);
        }

        var output = new StringBuilder();
        var newOrigins = new List<int?>();
        int cursor = 0, shiftAcc = 0;

        foreach (var repl in replacements)
        {
            output.Append(text, cursor, repl.Start - cursor);
            newOrigins.AddRange(origins.GetRange(cursor, repl.Start - cursor));

            int normalizedStart = repl.Start + shiftAcc;
            int normalizedEnd = normalizedStart + repl.Text.Length;
            var sourcePositions = origins.GetRange(repl.Start, repl.End - repl.Start)
                .Where(p => p.HasValue).Select(p => p!.Value).ToList();

            if (sourcePositions.Count > 0)
            {
                spans.Add(new NormalizedSpan(
                    sourcePositions.Min(), sourcePositions.Max() + 1,
                    normalizedStart, normalizedEnd, repl.Reason));
            }

            output.Append(repl.Text);
            newOrigins.AddRange(Enumerable.Repeat((int?)null, repl.Text.Length));
            shiftAcc += repl.Text.Length - (repl.End - repl.Start);
            cursor = repl.End;
        }

        output.Append(text, cursor, text.Length - cursor);
        newOrigins.AddRange(origins.GetRange(cursor, text.Length - cursor));
        return (output.ToString(), newOrigins);
    }

    public static string NormalizeText(string text, string locale = "en-US") =>
        NormalizeTextResult(text, locale).Text;

    public static NormalizedTextResult NormalizeTextResult(string text, string locale = "en-US")
    {
        if (locale.ToLowerInvariant() is not ("en-us" or "en"))
            throw new ArgumentException("Only en-US text normalization is currently supported");

        text = NormalizeUnicode(text);
        var origins = Enumerable.Range(0, text.Length).Select(i => (int?)i).ToList();
        var spans = new List<NormalizedSpan>();

        var steps = new (Regex Pattern, Func<Match, string> Replace, string Reason)[]
        {
            (HtmlRegex(), _ => " ", "other"),
            (UrlRegex(), m => UrlToWords(m.Value), "url"),
            (EmailRegex(), m => EmailToWords(m.Value), "url"),
            (MonthDayYearRegex(),
                m => $"{MonthName(m.Groups[1].Value)} {NumberWords.OrdinalSuffix(int.Parse(m.Groups[2].Value))}, {YearToWords(int.Parse(m.Groups[3].Value))}",
                "date"),
            (MonthYearRegex(),
                m => $"{MonthName(m.Groups[1].Value)} {YearToWords(int.Parse(m.Groups[2].Value))}",
                "date"),
            (ReadAloudTimeRegex(), ReplaceReadAloudTime, "time"),
            (CurrencyRegex(), m => ExpandCurrency(m.Value), "currency"),
            (PercentRegex(), m => ExpandPercentages(m.Value), "number"),
            (OrdinalRegex(), m => NumberWords.OrdinalSuffix(int.Parse(m.Groups[1].Value)), "ordinal"),
            (EtAlRegex(), _ => "et al", "citation"),
            (AbbreviationRegex(),
                m => CommonAbbreviations[m.Groups[1].Value.ToLowerInvariant()], "abbreviation"),
            (DottedVersionRegex(), m => VersionToWords(m.Value), "number"),
            (RangeRegex(), ReplaceReadAloudRange, "number"),
            (ModelVerRegex(), m => $"{m.Groups[1].Value} {VersionToWords(m.Groups[2].Value)}", "number"),
            (NumberRegex(), m => NumberOrYearToWords(m.Value), "number"),
        };

        foreach (var (pattern, replace, reason) in steps)
            (text, origins) = SubWithSpans(text, origins, spans, pattern, replace, reason);

        (text, origins) = SubWithSpans(text, origins, spans, PunctRegex(), _ => " ", "punctuation");
        (text, origins) = SubWithSpans(text, origins, spans, SpacesRegex(), _ => " ", "internal");

        int leading = text.Length - text.TrimStart().Length;
        string trailingText = text.TrimEnd();
        if (leading > 0)
        {
            foreach (var span in spans)
            {
                span.NormalizedStartChar = Math.Max(0, span.NormalizedStartChar - leading);
                span.NormalizedEndChar = Math.Max(0, span.NormalizedEndChar - leading);
            }
            origins = origins.GetRange(leading, origins.Count - leading);
        }
        text = trailingText.TrimStart();
        if (origins.Count > text.Length) origins = origins.GetRange(0, text.Length);

        spans.Sort((a, b) =>
        {
            int c = a.OriginalStartChar.CompareTo(b.OriginalStartChar);
            if (c != 0) return c;
            c = a.OriginalEndChar.CompareTo(b.OriginalEndChar);
            return c != 0 ? c : string.CompareOrdinal(a.Reason, b.Reason);
        });

        return new NormalizedTextResult(text, spans);
    }
}