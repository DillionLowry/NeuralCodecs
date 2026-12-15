namespace NeuralCodecs.Onnx.Models;

internal static class NumberWords
{
    private static readonly string[] Ones =
    [
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"
    ];

    private static readonly string[] Tens =
        ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];

    private static readonly string[] Scale = ["", "thousand", "million", "billion", "trillion"];

    private static readonly Dictionary<string, string> OrdinalExceptions = new()
    {
        ["one"] = "first",
        ["two"] = "second",
        ["three"] = "third",
        ["four"] = "fourth",
        ["five"] = "fifth",
        ["six"] = "sixth",
        ["seven"] = "seventh",
        ["eight"] = "eighth",
        ["nine"] = "ninth",
        ["twelve"] = "twelfth"
    };

    private static string ThreeDigitsToWords(int n)
    {
        if (n == 0) return "";
        var parts = new List<string>();
        int hundreds = n / 100;
        int remainder = n % 100;

        if (hundreds > 0) parts.Add($"{Ones[hundreds]} hundred");

        if (remainder < 20)
        {
            if (remainder > 0) parts.Add(Ones[remainder]);
        }
        else
        {
            string tensWord = Tens[remainder / 10];
            string onesWord = Ones[remainder % 10];
            parts.Add(onesWord.Length > 0 ? $"{tensWord}-{onesWord}" : tensWord);
        }

        return string.Join(" ", parts);
    }

    public static string ToWords(long n)
    {
        if (n == 0) return "zero";
        if (n < 0) return $"negative {ToWords(-n)}";

        if (n is >= 100 and <= 9999 && n % 100 == 0 && n % 1000 != 0)
        {
            long hundreds = n / 100;
            if (hundreds < 20) return $"{Ones[hundreds]} hundred";
        }

        var parts = new List<string>();
        for (int i = 0; i < Scale.Length; i++)
        {
            long chunk = n % 1000;
            if (chunk != 0)
            {
                string chunkWords = ThreeDigitsToWords((int)chunk);
                parts.Add(Scale[i].Length > 0 ? $"{chunkWords} {Scale[i]}".Trim() : chunkWords);
            }

            n /= 1000;
            if (n == 0) break;
        }

        parts.Reverse();
        return string.Join(" ", parts);
    }

    public static string FloatToWords(string value, string decimalSep = "point")
    {
        bool negative = value.StartsWith('-');
        if (negative) value = value[1..];

        string result;
        int dot = value.IndexOf('.');
        if (dot >= 0)
        {
            string intPart = value[..dot];
            string decPart = value[(dot + 1)..];
            string intWords = intPart.Length > 0 ? ToWords(long.Parse(intPart)) : "zero";
            var digitMap = new[] { "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine" };
            string decWords = string.Join(" ", decPart.Select(d => digitMap[d - '0']));
            result = $"{intWords} {decimalSep} {decWords}";
        }
        else
        {
            result = ToWords(long.Parse(value));
        }

        return negative ? $"negative {result}" : result;
    }

    public static string OrdinalSuffix(int n)
    {
        string word = ToWords(n);
        string prefix, last, joiner;

        int dash = word.LastIndexOf('-');
        if (dash >= 0)
        {
            prefix = word[..dash];
            last = word[(dash + 1)..];
            joiner = "-";
        }
        else
        {
            int space = word.LastIndexOf(' ');
            if (space >= 0)
            {
                prefix = word[..space];
                last = word[(space + 1)..];
                joiner = " ";
            }
            else
            {
                prefix = "";
                last = word;
                joiner = "";
            }
        }

        string lastOrd = OrdinalExceptions.TryGetValue(last, out var exc)
            ? exc
            : last.EndsWith('t') ? last + "h"
            : last.EndsWith('e') ? last[..^1] + "th"
            : last + "th";

        return prefix.Length > 0 ? $"{prefix}{joiner}{lastOrd}" : lastOrd;
    }

    public static int RomanToInt(string s)
    {
        var val = new Dictionary<char, int>
        {
            ['I'] = 1,
            ['V'] = 5,
            ['X'] = 10,
            ['L'] = 50,
            ['C'] = 100,
            ['D'] = 500,
            ['M'] = 1000
        };

        int result = 0, prev = 0;
        for (int i = s.Length - 1; i >= 0; i--)
        {
            int curr = val[char.ToUpperInvariant(s[i])];
            result += curr >= prev ? curr : -curr;
            prev = curr;
        }

        return result;
    }
}