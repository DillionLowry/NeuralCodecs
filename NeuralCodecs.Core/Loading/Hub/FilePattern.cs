using System.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Core.Loading;

/// <summary>
/// Matches repository paths against the patterns of a <see cref="ModelSource"/>. Paths use <c>/</c>.
/// <c>*</c> and <c>?</c> match within one path segment, and <c>**</c> matches across segments.
/// </summary>
internal static class FilePattern
{
    private static readonly TimeSpan MatchTimeout = TimeSpan.FromSeconds(1);

    /// <summary>Gets whether <paramref name="pattern"/> contains a wildcard.</summary>
    public static bool HasWildcard(string pattern) => pattern.AsSpan().IndexOfAny('*', '?') >= 0;

    /// <summary>Gets whether <paramref name="path"/> matches <paramref name="pattern"/>. Matching is case sensitive, as on Hugging Face.</summary>
    public static bool IsMatch(string pattern, string path) =>
        HasWildcard(pattern)
            ? ToRegex(pattern).IsMatch(path)
            : string.Equals(pattern, path, StringComparison.Ordinal);

    /// <summary>
    /// Gets the directory to list for <paramref name="pattern"/>: the segments before the first one with a
    /// wildcard. <paramref name="recursive"/> is true when the rest of the pattern spans directories.
    /// </summary>
    public static string ListingDirectory(string pattern, out bool recursive)
    {
        var segments = pattern.Split('/');
        var fixedCount = 0;
        while (fixedCount < segments.Length - 1 && !HasWildcard(segments[fixedCount]))
            fixedCount++;

        recursive = fixedCount < segments.Length - 1 || segments[^1].Contains("**", StringComparison.Ordinal);
        return string.Join('/', segments, 0, fixedCount);
    }

    /// <summary>Throws when <paramref name="pattern"/> is empty, rooted or leaves the repository.</summary>
    public static void Validate(string pattern)
    {
        if (string.IsNullOrWhiteSpace(pattern))
            throw new ArgumentException("A file pattern is empty.", nameof(pattern));
        if (pattern.StartsWith('/') || pattern.Contains('\\') || pattern.Contains(':'))
            throw new ArgumentException($"File pattern '{pattern}' must be a relative path with '/' separators.", nameof(pattern));
        if (pattern.Split('/').Any(segment => segment is "" or "." or ".."))
            throw new ArgumentException($"File pattern '{pattern}' has an empty, '.' or '..' segment.", nameof(pattern));
    }

    private static Regex ToRegex(string pattern)
    {
        var builder = new StringBuilder("^");
        var i = 0;
        while (i < pattern.Length)
        {
            var c = pattern[i];
            if (c == '*' && i + 1 < pattern.Length && pattern[i + 1] == '*')
            {
                // "**/" also matches no directory, so "a/**/b" matches "a/b".
                var slash = i + 2 < pattern.Length && pattern[i + 2] == '/';
                builder.Append(slash ? "(?:.*/)?" : ".*");
                i += slash ? 3 : 2;
                continue;
            }

            builder.Append(c switch
            {
                '*' => "[^/]*",
                '?' => "[^/]",
                _ => Regex.Escape(c.ToString()),
            });
            i++;
        }
        builder.Append('$');
        return new Regex(builder.ToString(), RegexOptions.CultureInvariant, MatchTimeout);
    }
}
