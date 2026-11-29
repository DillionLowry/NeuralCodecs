namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The built-in Orpheus voices, for <see cref="OrpheusGenerationOptions.Voice"/>.
/// </summary>
public static class OrpheusVoices
{
    /// <summary>The "tara" voice, the default.</summary>
    public const string Tara = "tara";
    /// <summary>The "leah" voice.</summary>
    public const string Leah = "leah";
    /// <summary>The "jess" voice.</summary>
    public const string Jess = "jess";
    /// <summary>The "leo" voice.</summary>
    public const string Leo = "leo";
    /// <summary>The "dan" voice.</summary>
    public const string Dan = "dan";
    /// <summary>The "mia" voice.</summary>
    public const string Mia = "mia";
    /// <summary>The "zac" voice.</summary>
    public const string Zac = "zac";
    /// <summary>The "zoe" voice.</summary>
    public const string Zoe = "zoe";

    /// <summary>Every voice name, in the order of the model card.</summary>
    public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>([Tara, Leah, Jess, Leo, Dan, Mia, Zac, Zoe]);

    /// <summary>Returns whether <paramref name="voice"/> is a built-in voice, ignoring case.</summary>
    public static bool IsValid(string? voice) => voice is not null && All.Contains(voice.ToLowerInvariant());
}
