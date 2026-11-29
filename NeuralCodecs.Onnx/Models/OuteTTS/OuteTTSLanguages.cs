namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Languages in the OuteTTS 1.0 training data. The model reads the language from the text, so
/// these are for reference and need no setting.
/// </summary>
public static class OuteTTSLanguages
{
    /// <summary>English (en).</summary>
    public const string English = "en";

    /// <summary>Arabic (ar).</summary>
    public const string Arabic = "ar";
    /// <summary>Chinese (zh).</summary>
    public const string Chinese = "zh";
    /// <summary>Dutch (nl).</summary>
    public const string Dutch = "nl";
    /// <summary>French (fr).</summary>
    public const string French = "fr";
    /// <summary>German (de).</summary>
    public const string German = "de";
    /// <summary>Italian (it).</summary>
    public const string Italian = "it";
    /// <summary>Japanese (ja).</summary>
    public const string Japanese = "ja";
    /// <summary>Korean (ko).</summary>
    public const string Korean = "ko";
    /// <summary>Lithuanian (lt).</summary>
    public const string Lithuanian = "lt";
    /// <summary>Russian (ru).</summary>
    public const string Russian = "ru";
    /// <summary>Spanish (es).</summary>
    public const string Spanish = "es";

    /// <summary>Portuguese (pt).</summary>
    public const string Portuguese = "pt";

    /// <summary>Belarusian (be).</summary>
    public const string Belarusian = "be";
    /// <summary>Bengali (bn).</summary>
    public const string Bengali = "bn";
    /// <summary>Georgian (ka).</summary>
    public const string Georgian = "ka";
    /// <summary>Hungarian (hu).</summary>
    public const string Hungarian = "hu";
    /// <summary>Latvian (lv).</summary>
    public const string Latvian = "lv";
    /// <summary>Persian (fa).</summary>
    public const string Persian = "fa";
    /// <summary>Polish (pl).</summary>
    public const string Polish = "pl";
    /// <summary>Swahili (sw).</summary>
    public const string Swahili = "sw";
    /// <summary>Tamil (ta).</summary>
    public const string Tamil = "ta";
    /// <summary>Ukrainian (uk).</summary>
    public const string Ukrainian = "uk";

    /// <summary>
    /// Languages with the most training data, which the OuteTTS model card lists as high
    /// quality.
    /// </summary>
    public static IReadOnlyList<string> HighQuality { get; } = Array.AsReadOnly<string>([
        English, Arabic, Chinese, Dutch, French, German, Italian,
        Japanese, Korean, Lithuanian, Russian, Spanish
    ]);

    /// <summary>
    /// Languages with less training data, which the OuteTTS model card lists as moderate
    /// quality.
    /// </summary>
    public static IReadOnlyList<string> Moderate { get; } = Array.AsReadOnly<string>([
        Portuguese, Belarusian, Bengali, Georgian, Hungarian,
        Latvian, Persian, Polish, Swahili, Tamil, Ukrainian
    ]);

    /// <summary>
    /// Every language in <see cref="HighQuality"/> and <see cref="Moderate"/>.
    /// </summary>
    public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>([.. HighQuality, .. Moderate]);

    /// <summary>Returns whether <paramref name="language"/> is in <see cref="All"/>, ignoring case.</summary>
    public static bool IsValid(string? language) => language is not null && All.Contains(language.ToLowerInvariant());
}
