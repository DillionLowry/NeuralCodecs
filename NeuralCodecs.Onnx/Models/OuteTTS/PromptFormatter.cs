using System.Globalization;
using System.Text;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Special tokens used by OuteTTS prompt formatting.
/// </summary>
internal static class SpecialTokens
{
    public const string BOS = "<|im_start|>";
    public const string EOS = "<|im_end|>";
    public const string TextStart = "<|text_start|>";
    public const string TextEnd = "<|text_end|>";
    public const string AudioStart = "<|audio_start|>";
    public const string AudioEnd = "<|audio_end|>";
    public const string WordStart = "<|word_start|>";
    public const string WordEnd = "<|word_end|>";
    public const string Features = "<|features|>";
    public const string Code = "<|code|>";
    public const string GlobalFeaturesStart = "<|global_features_start|>";
    public const string GlobalFeaturesEnd = "<|global_features_end|>";

    public const string C1Template = "<|c1_{0}|>";

    public const string C2Template = "<|c2_{0}|>";
    public const string TimeTemplate = "<|t_{0:0.00}|>";
    public const string EnergyTemplate = "<|energy_{0}|>";
    public const string SpectralCentroidTemplate = "<|spectral_centroid_{0}|>";
    public const string PitchTemplate = "<|pitch_{0}|>";

    private static readonly CompositeFormat C1CompositeFormat = CompositeFormat.Parse(C1Template);
    private static readonly CompositeFormat C2CompositeFormat = CompositeFormat.Parse(C2Template);
    private static readonly CompositeFormat TimeCompositeFormat = CompositeFormat.Parse(TimeTemplate);
    private static readonly CompositeFormat EnergyCompositeFormat = CompositeFormat.Parse(EnergyTemplate);
    private static readonly CompositeFormat SpectralCentroidCompositeFormat = CompositeFormat.Parse(SpectralCentroidTemplate);
    private static readonly CompositeFormat PitchCompositeFormat = CompositeFormat.Parse(PitchTemplate);

    public static string FormatC1Token(int code) => string.Format(CultureInfo.InvariantCulture, C1CompositeFormat, code);

    public static string FormatC2Token(int code) => string.Format(CultureInfo.InvariantCulture, C2CompositeFormat, code);

    public static string FormatTimeToken(double duration) => string.Format(CultureInfo.InvariantCulture, TimeCompositeFormat, duration);

    public static string FormatFeatures(OuteTTSAudioFeatures features)
    {
        return string.Format(CultureInfo.InvariantCulture, EnergyCompositeFormat, features.Energy) +
               string.Format(CultureInfo.InvariantCulture, SpectralCentroidCompositeFormat, features.SpectralCentroid) +
               string.Format(CultureInfo.InvariantCulture, PitchCompositeFormat, features.Pitch);
    }
}

/// <summary>
/// Formats prompts for OuteTTS model generation.
/// </summary>
internal static partial class PromptFormatter
{
    /// <summary>
    /// Creates a basic prompt for text-only generation (no speaker).
    /// </summary>
    public static string CreateBasicPrompt(string text)
    {
        var normalized = NormalizeText(text);

        var sb = new StringBuilder();
        sb.Append(SpecialTokens.BOS).Append('\n');
        sb.Append(SpecialTokens.TextStart);
        sb.Append(normalized);
        sb.Append(SpecialTokens.TextEnd).Append('\n');
        sb.Append(SpecialTokens.AudioStart).Append('\n');
        sb.Append(SpecialTokens.WordStart);

        return sb.ToString();
    }

    public static string CreatePromptWithSpeaker(string text, string speakerJson)
    {
        OuteTTSSpeakerProfile speakerProfile = OuteTTSSpeakerProfile.FromJson(speakerJson);
        return CreatePromptWithSpeaker(text, speakerProfile);
    }

    /// <summary>
    /// Creates a prompt with speaker codes for voice cloning.
    /// </summary>
    /// <exception cref="ArgumentException">The profile fails <see cref="OuteTTSSpeakerProfile.Validate"/>.</exception>
    public static string CreatePromptWithSpeaker(string text, OuteTTSSpeakerProfile speaker)
    {
        speaker.Validate();
        var normalized = NormalizeText(text);

        var (mergedText, separator) = MergeSpeakerText(normalized, speaker.Text);

        var sb = new StringBuilder();
        sb.Append(SpecialTokens.BOS).Append('\n');
        sb.Append(SpecialTokens.TextStart);
        sb.Append(mergedText);
        sb.Append(SpecialTokens.TextEnd).Append('\n');
        sb.Append(SpecialTokens.AudioStart).Append('\n');

        // Global features appear only in training prompts
        for (int i = 0; i < speaker.Words.Count; i++)
        {
            var word = speaker.Words[i];

            if (i == speaker.Words.Count - 1 && !string.IsNullOrEmpty(separator))
            {
                sb.Append(FormatWordWithSuffix(word, separator));
            }
            else
            {
                sb.Append(FormatWord(word));
            }
            sb.Append('\n');
        }

        sb.Append(SpecialTokens.WordStart);

        return sb.ToString();
    }

    /// <summary>
    /// Gets either a basic prompt or a prompt with speaker codes 
    /// if a speaker profile is provided.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="speaker">Optional speaker profile</param>
    /// <returns>Formatted prompt string</returns>
    public static string GetCompletionPrompt(string text, OuteTTSSpeakerProfile? speaker = null)
    {
        if (speaker == null)
        {
            return CreateBasicPrompt(text);
        }
        else
        {
            return CreatePromptWithSpeaker(text, speaker);
        }
    }

    public static string GetTrainingPrompt(OuteTTSSpeakerProfile speaker)
    {
        string text = NormalizeText(speaker.Text);

        var sb = new StringBuilder();
        sb.Append(SpecialTokens.BOS).Append('\n');
        sb.Append(SpecialTokens.TextStart);
        sb.Append(text);
        sb.Append(SpecialTokens.TextEnd).Append('\n');
        sb.Append(SpecialTokens.AudioStart).Append('\n');

        sb.Append(SpecialTokens.GlobalFeaturesStart);
        sb.Append(SpecialTokens.FormatFeatures(speaker.GlobalFeatures));
        sb.Append(SpecialTokens.GlobalFeaturesEnd).Append('\n');

        foreach (var word in speaker.Words)
        {
            sb.Append(FormatWord(word));
            sb.Append('\n');
        }

        sb.Append(SpecialTokens.AudioEnd);
        sb.Append('\n');
        sb.Append(SpecialTokens.EOS);
        sb.Append('\n');

        return sb.ToString();
    }

    /// <summary>
    /// Formats a single word with its features and codes.
    /// </summary>
    private static string FormatWord(OuteTTSWord word)
    {
        return FormatWordWithSuffix(word, "");
    }

    /// <summary>
    /// Formats a single word with its features and codes, appending a suffix if provided.
    /// </summary>
    private static string FormatWordWithSuffix(OuteTTSWord word, string suffix)
    {
        var sb = new StringBuilder();
        sb.Append(SpecialTokens.WordStart);

        sb.Append(word.Word);
        sb.Append(suffix);

        sb.Append(SpecialTokens.Features);
        sb.Append(SpecialTokens.FormatTimeToken(word.Duration));
        sb.Append(SpecialTokens.FormatFeatures(word.Features));

        sb.Append(SpecialTokens.Code);
        for (int i = 0; i < word.C1.Count; i++)
        {
            sb.Append(SpecialTokens.FormatC1Token(word.C1[i]));
            sb.Append(SpecialTokens.FormatC2Token(word.C2[i]));
        }

        sb.Append(SpecialTokens.WordEnd);
        return sb.ToString();
    }

    /// <summary>
    /// Merges speaker text with input text, adding the appropriate separator.
    /// </summary>
    private static (string mergedText, string separator) MergeSpeakerText(string inputText, string speakerText)
    {
        speakerText = speakerText.Trim();
        if (string.IsNullOrEmpty(speakerText))
        {
            return (inputText, "");
        }

        var separator = GetSeparator(speakerText);
        var allowedEnds = separator == "。"
            ? new[] { '。', '？', '！', '?', '!' }
            : ['.', '?', '!'];

        var resultSeparator = "";
        var lastChar = speakerText[^1];

        if (!allowedEnds.Contains(lastChar))
        {
            resultSeparator = separator;
        }
        else if (separator != "。")
        {
            resultSeparator = " ";
        }

        var merged = speakerText.Trim() + resultSeparator + inputText.Trim();
        return (merged, resultSeparator.Trim());
    }

    /// <summary>
    /// Determines appropriate sentence separator based on text language.
    /// </summary>
    private static string GetSeparator(string text)
    {
        bool hasHiragana = text.Any(c => c >= '\u3040' && c <= '\u309f');
        bool hasKatakana = text.Any(c => c >= '\u30a0' && c <= '\u30ff');
        bool hasHan = text.Any(c => c >= '\u4e00' && c <= '\u9fff');
        bool hasHangul = text.Any(c => c >= '\uac00' && c <= '\ud7af');

        if (hasHiragana || hasKatakana || hasHan)
            return "。";
        else if (hasHangul)
            return ". ";
        else
            return ". ";
    }

    /// <summary>
    /// Applies Unicode normalization, punctuation replacement, and whitespace cleanup.
    /// </summary>
    public static string NormalizeText(string text)
    {
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        text = text.Normalize(NormalizationForm.FormKC);
        text = text.Replace("…", "...");
        text = MultiplePeriods().Replace(text, "...");
        text = DoubleQuotes().Replace(text, "\"");
        text = SingleQuotes().Replace(text, "'");
        text = Dashes().Replace(text, "-");
        text = MultipleDashes().Replace(text, "-");
        text = ControlCharacters().Replace(text, "");
        text = Whitespace().Replace(text, " ");
        text = WhitespaceBeforePunctuation().Replace(text, "$1");
        text = MissingWhitespaceAfterPunctuation().Replace(text, "$1 ");
        text = WhitespaceAroundApostrophe().Replace(text, "$1'$2");
        text = WhitespaceAroundDanglingApostrophe().Replace(text, "$1'$2");
        text = WhitespaceInContractions().Replace(text, "$1'$2");
        text = RepeatedPunctuation().Replace(text, "$1");
        text = ExtraWhitespace().Replace(text, " ");
        text = text.Replace("\"", "").Trim();

        return text;
    }

    [System.Text.RegularExpressions.GeneratedRegex(@"\.{2,}")]
    private static partial System.Text.RegularExpressions.Regex MultiplePeriods();
    // Curly quotes are escaped so an encoding round-trip cannot turn them into ASCII.
    [System.Text.RegularExpressions.GeneratedRegex("[\"\u201C\u201D\u201E\u201F\u00AB\u00BB]")]
    private static partial System.Text.RegularExpressions.Regex DoubleQuotes();
    [System.Text.RegularExpressions.GeneratedRegex("['\u2018\u2019\u201B\u2039\u203A`\u00B4]")]
    private static partial System.Text.RegularExpressions.Regex SingleQuotes();
    [System.Text.RegularExpressions.GeneratedRegex(@"[–—―−‐]")]
    private static partial System.Text.RegularExpressions.Regex Dashes();
    [System.Text.RegularExpressions.GeneratedRegex(@"-{2,}")]
    private static partial System.Text.RegularExpressions.Regex MultipleDashes();
    [System.Text.RegularExpressions.GeneratedRegex(@"[\x00-\x1F\x7F-\x9F\u00AD\u200B-\u200D\uFEFF]")]
    private static partial System.Text.RegularExpressions.Regex ControlCharacters();
    [System.Text.RegularExpressions.GeneratedRegex(@"\s+")]
    private static partial System.Text.RegularExpressions.Regex Whitespace();
    [System.Text.RegularExpressions.GeneratedRegex(@"\s+([,.?!:;])")]
    private static partial System.Text.RegularExpressions.Regex WhitespaceBeforePunctuation();
    [System.Text.RegularExpressions.GeneratedRegex(@"([,.?!:;])(?=[^\s,.?!:;])")]
    private static partial System.Text.RegularExpressions.Regex MissingWhitespaceAfterPunctuation();
    [System.Text.RegularExpressions.GeneratedRegex(@"(\w)\s+'\s*(\w)")]
    private static partial System.Text.RegularExpressions.Regex WhitespaceAroundApostrophe();
    [System.Text.RegularExpressions.GeneratedRegex(@"(\w)\s+'\s*([,.?!:;\s]|$)")]
    private static partial System.Text.RegularExpressions.Regex WhitespaceAroundDanglingApostrophe();
    [System.Text.RegularExpressions.GeneratedRegex(@"(\w)\s*'\s*([tsdmreSNTDMRE])\b", System.Text.RegularExpressions.RegexOptions.IgnoreCase, "en-US")]
    private static partial System.Text.RegularExpressions.Regex WhitespaceInContractions();
    [System.Text.RegularExpressions.GeneratedRegex(@"([?!])\1+")]
    private static partial System.Text.RegularExpressions.Regex RepeatedPunctuation();
    [System.Text.RegularExpressions.GeneratedRegex(@"\s+")]
    private static partial System.Text.RegularExpressions.Regex ExtraWhitespace();
}