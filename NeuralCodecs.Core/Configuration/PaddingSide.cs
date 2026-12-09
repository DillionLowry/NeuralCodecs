namespace NeuralCodecs.Core.Configuration;

/// <summary>
/// Side on which shorter items of a batch are padded to the length of the longest.
/// </summary>
public enum PaddingSide
{
    /// <summary>
    /// Padding after the content.
    /// </summary>
    Right,

    /// <summary>
    /// Padding before the content.
    /// </summary>
    Left
}