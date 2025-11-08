using System.Text;

namespace NeuralCodecs.Onnx.Modules.OuteTTS;

/// <summary>
/// Special tokens used by OuteTTS for prompt formatting.
/// Based on the OuteTTS v3 token structure.
/// </summary>
public static class SpecialTokens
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

    // Template tokens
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

    /// <summary>
    /// Formats a c1 codebook token.
    /// </summary>
    public static string FormatC1(int code) => string.Format(null, C1CompositeFormat, code);

    /// <summary>
    /// Formats a c2 codebook token.
    /// </summary>
    public static string FormatC2(int code) => string.Format(null, C2CompositeFormat, code);

    /// <summary>
    /// Formats a time token.
    /// </summary>
    public static string FormatTime(double duration) => string.Format(null, TimeCompositeFormat, duration);

    /// <summary>
    /// Formats feature tokens.
    /// </summary>
    public static string FormatFeatures(AudioFeatures features)
    {
        return string.Format(null, EnergyCompositeFormat, features.Energy) +
               string.Format(null, SpectralCentroidCompositeFormat, features.SpectralCentroid) +
               string.Format(null, PitchCompositeFormat, features.Pitch);
    }
}

/// <summary>
/// Formats prompts for OuteTTS model generation.
/// Handles text normalization and speaker code injection for voice cloning.
/// Based on the Python prompt_processor.py v3 implementation.
/// </summary>
public class PromptFormatter
{
    /// <summary>
    /// Creates a basic prompt for text-only generation (no speaker).
    /// This is the tested and working version.
    /// </summary>
    public static string CreateBasicPrompt(string text)
    {
        var normalized = NormalizeText(text);

        var sb = new StringBuilder();
        sb.AppendLine(SpecialTokens.BOS);
        sb.Append(SpecialTokens.TextStart);
        sb.Append(normalized);
        sb.AppendLine(SpecialTokens.TextEnd);
        sb.AppendLine(SpecialTokens.AudioStart);
        sb.Append(SpecialTokens.WordStart);

        return sb.ToString();
    }
    public static string CreatePromptWithSpeaker(string text, string speakerJson)
    {
        SpeakerProfile speakerProfile = SpeakerProfile.FromJson(speakerJson);
        return CreatePromptWithSpeaker(text, speakerProfile);
    }
    /// <summary>
    /// Creates a prompt with speaker codes for voice cloning.
    /// Updated to match Python v3 implementation exactly.
    /// </summary>
    public static string CreatePromptWithSpeaker(string text, SpeakerProfile speaker)
    {
        var normalized = NormalizeText(text);

        // Merge speaker text with input text
        var (mergedText, separator) = MergeSpeakerText(normalized, speaker.Text);

        // Build prompt
        var sb = new StringBuilder();
        sb.AppendLine(SpecialTokens.BOS);
        sb.Append(SpecialTokens.TextStart);
        sb.Append(mergedText);
        sb.AppendLine(SpecialTokens.TextEnd);
        sb.AppendLine(SpecialTokens.AudioStart);

        // NOTE: Python v3 does NOT include global features in completion prompts
        // Only in training prompts. Keeping this consistent with Python.

        // Add speaker codes (words)
        // Important: Don't mutate the original speaker profile
        for (int i = 0; i < speaker.Words.Count; i++)
        {
            var word = speaker.Words[i];
            
            // Add separator to last word if needed
            if (i == speaker.Words.Count - 1 && !string.IsNullOrEmpty(separator))
            {
                // Create a modified version for the last word
                sb.Append(FormatWordWithSuffix(word, separator));
            }
            else
            {
                sb.Append(FormatWord(word));
            }
            sb.AppendLine();
        }

        // Start generation
        sb.Append(SpecialTokens.WordStart);

        return sb.ToString();
    }

    /// <summary>
    /// Gets the completion prompt for OuteTTS generation.
    /// Convenience method that dispatches to CreateBasicPrompt or CreatePromptWithSpeaker.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="speaker">Optional speaker profile</param>
    /// <returns>Formatted prompt string</returns>
    public static string GetCompletionPrompt(string text, SpeakerProfile? speaker = null)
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

    /// <summary>
    /// Creates a training prompt with global features (not typically used for inference).
    /// This follows the Python implementation's training prompt format.
    /// </summary>
    public static string GetTrainingPrompt(SpeakerProfile speaker)
    {
        string text = NormalizeText(speaker.Text);
        
        var sb = new StringBuilder();
        sb.AppendLine(SpecialTokens.BOS);
        sb.Append(SpecialTokens.TextStart);
        sb.Append(text);
        sb.AppendLine(SpecialTokens.TextEnd);
        sb.AppendLine(SpecialTokens.AudioStart);
        
        // Add global features (training only)
        sb.Append(SpecialTokens.GlobalFeaturesStart);
        sb.Append(SpecialTokens.FormatFeatures(speaker.GlobalFeatures));
        sb.AppendLine(SpecialTokens.GlobalFeaturesEnd);
        
        // Add speaker codes
        foreach (var word in speaker.Words)
        {
            sb.Append(FormatWord(word));
            sb.AppendLine();
        }
        
        sb.Append(SpecialTokens.AudioEnd);
        sb.AppendLine();
        sb.Append(SpecialTokens.EOS);
        sb.AppendLine();
        
        return sb.ToString();
    }

    /// <summary>
    /// Formats a single word with its features and codes.
    /// </summary>
    private static string FormatWord(WordInfo word)
    {
        return FormatWordWithSuffix(word, "");
    }

    /// <summary>
    /// Formats a single word with its features and codes, with an optional suffix.
    /// </summary>
    private static string FormatWordWithSuffix(WordInfo word, string suffix)
    {
        var sb = new StringBuilder();
        sb.Append(SpecialTokens.WordStart);

        // Word text with optional suffix
        sb.Append(word.Word);
        sb.Append(suffix);

        // Features
        sb.Append(SpecialTokens.Features);
        sb.Append(SpecialTokens.FormatTime(word.Duration));
        sb.Append(SpecialTokens.FormatFeatures(word.Features));

        // Codes
        sb.Append(SpecialTokens.Code);
        int codeCount = Math.Min(word.C1.Count, word.C2.Count);
        for (int i = 0; i < codeCount; i++)
        {
            sb.Append(SpecialTokens.FormatC1(word.C1[i]));
            sb.Append(SpecialTokens.FormatC2(word.C2[i]));
        }

        sb.Append(SpecialTokens.WordEnd);
        return sb.ToString();
    }

    /// <summary>
    /// Merges speaker text with input text, adding appropriate separator.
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
            : new[] { '.', '?', '!' };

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
        // Check for Japanese/Chinese characters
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
    /// Normalizes text for OuteTTS processing.
    /// Based on the Python implementation's text_normalizations function.
    /// </summary>
    public static string NormalizeText(string text)
    {
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        // Unicode normalization
        text = text.Normalize(NormalizationForm.FormKC);

        // Replace ellipsis and multiple dots
        text = text.Replace("…", "...");
        text = System.Text.RegularExpressions.Regex.Replace(text, @"\.{2,}", "...");

        // Normalize quotation marks
        text = System.Text.RegularExpressions.Regex.Replace(text, @"[""„‟«»]", "\"");
        text = System.Text.RegularExpressions.Regex.Replace(text, @"[''‛‹›`´]", "'");

        // Normalize dashes
        text = System.Text.RegularExpressions.Regex.Replace(text, @"[–—―−‐]", "-");
        text = System.Text.RegularExpressions.Regex.Replace(text, @"-{2,}", "-");

        // Remove control characters
        text = System.Text.RegularExpressions.Regex.Replace(text, @"[\x00-\x1F\x7F-\x9F\u00AD\u200B-\u200D\uFEFF]", "");

        // Normalize whitespace
        text = System.Text.RegularExpressions.Regex.Replace(text, @"\s+", " ");

        // Fix spacing around punctuation
        text = System.Text.RegularExpressions.Regex.Replace(text, @"\s+([,.?!:;])", "$1");
        text = System.Text.RegularExpressions.Regex.Replace(text, @"([,.?!:;])(?=[^\s,.?!:;])", "$1 ");

        // Fix contractions
        text = System.Text.RegularExpressions.Regex.Replace(text, @"(\w)\s+'\s*(\w)", "$1'$2");
        text = System.Text.RegularExpressions.Regex.Replace(text, @"(\w)\s+'\s*([,.?!:;\s]|$)", "$1'$2");
        text = System.Text.RegularExpressions.Regex.Replace(text, @"(\w)\s*'\s*([tsdmreSNTDMRE])\b", "$1'$2", 
            System.Text.RegularExpressions.RegexOptions.IgnoreCase);

        // Remove repeated punctuation
        text = System.Text.RegularExpressions.Regex.Replace(text, @"([?!])\1+", "$1");

        // Final cleanup
        text = System.Text.RegularExpressions.Regex.Replace(text, @"\s+", " ");
        text = text.Replace("\"", "").Trim();

        return text;
    }
}