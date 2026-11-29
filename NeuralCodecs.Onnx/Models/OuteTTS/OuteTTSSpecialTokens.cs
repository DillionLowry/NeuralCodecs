namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// OuteTTS 1.0 special token IDs and context size.
/// </summary>
internal static class OuteTTSSpecialTokens
{
    /// <summary>Beginning-of-sequence marker.</summary>
    public const int BosTokenId = 133309;

    /// <summary>End-of-sequence marker.</summary>
    public const int EosTokenId = 133310;

    /// <summary>Text input start marker.</summary>
    public const int TextStartTokenId = 133311;

    /// <summary>Text input end marker.</summary>
    public const int TextEndTokenId = 133312;

    /// <summary>Audio output start marker.</summary>
    public const int AudioStartTokenId = 133317;

    /// <summary>Audio output end marker.</summary>
    public const int AudioEndTokenId = 133318;

    /// <summary>
    /// Context the model was trained with, before RoPE scaling. Prompt and generated tokens must
    /// fit in it.
    /// </summary>
    public const int TrainedContextLength = 8192;
}
