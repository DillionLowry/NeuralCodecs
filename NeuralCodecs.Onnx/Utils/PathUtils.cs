using System.Text;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Helpers for building output file names.
/// </summary>
public static class PathUtils
{
    /// <summary>
    /// Builds a file-name fragment from text: letters and digits are kept, every other character
    /// becomes an underscore, and the result is cut to <paramref name="maxLength"/> characters.
    /// </summary>
    /// <param name="text">Source text, such as the sentence being synthesized.</param>
    /// <param name="maxLength">Maximum length of the result.</param>
    /// <returns>A string safe to use in a file name on every platform.</returns>
    public static string SanitizeFileName(string text, int maxLength = 20)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentOutOfRangeException.ThrowIfNegative(maxLength);

        var length = Math.Min(text.Length, maxLength);
        var result = new StringBuilder(length);
        for (var i = 0; i < length; i++)
            result.Append(char.IsLetterOrDigit(text[i]) ? text[i] : '_');
        return result.ToString();
    }
}
