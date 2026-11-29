namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Tags that can be placed in Orpheus input text for expressive speech, such as
/// "That was funny &lt;laugh&gt;". See <see cref="Orpheus.AddEmotiveTag"/>.
/// </summary>
public static class OrpheusEmotiveTags
{
    /// <summary>The &lt;laugh&gt; tag.</summary>
    public const string Laugh = "<laugh>";
    /// <summary>The &lt;chuckle&gt; tag.</summary>
    public const string Chuckle = "<chuckle>";
    /// <summary>The &lt;sigh&gt; tag.</summary>
    public const string Sigh = "<sigh>";
    /// <summary>The &lt;cough&gt; tag.</summary>
    public const string Cough = "<cough>";
    /// <summary>The &lt;sniffle&gt; tag.</summary>
    public const string Sniffle = "<sniffle>";
    /// <summary>The &lt;groan&gt; tag.</summary>
    public const string Groan = "<groan>";
    /// <summary>The &lt;yawn&gt; tag.</summary>
    public const string Yawn = "<yawn>";
    /// <summary>The &lt;gasp&gt; tag.</summary>
    public const string Gasp = "<gasp>";

    /// <summary>Every emotive tag.</summary>
    public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>([Laugh, Chuckle, Sigh, Cough, Sniffle, Groan, Yawn, Gasp]);
}
