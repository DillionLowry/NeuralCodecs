namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Maya1 special token IDs.
/// </summary>
internal static class Maya1SpecialTokens
{
    /// <summary>Beginning of sequence token.</summary>
    public const int BOS = 128000;

    /// <summary>Start of header token.</summary>
    public const int SOH = 128259;

    /// <summary>End of header token.</summary>
    public const int EOH = 128260;

    /// <summary>Start of audio token.</summary>
    public const int SOA = 128261;

    /// <summary>Start of SNAC sequence token.</summary>
    public const int CodeStart = 128257;

    /// <summary>End of SNAC sequence token.</summary>
    public const int CodeEnd = 128258;

    /// <summary>End of text token.</summary>
    public const int TextEOT = 128009;
}
