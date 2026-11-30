using System.Diagnostics;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Reports generation that stopped at its length limit instead of at the end of speech. The audio
/// of such a generation is usually cut off, and nothing in the result shows it.
/// </summary>
internal static class GenerationLimit
{
    /// <summary>
    /// Warns when <paramref name="tokens"/> fill <paramref name="limit"/> without ending in
    /// <paramref name="stopTokenId"/>.
    /// </summary>
    /// <param name="model">Model name for the message.</param>
    /// <param name="tokens">The generated tokens, without the prompt and without end tokens.</param>
    /// <param name="limit">The number of tokens the generation could produce after the prompt.</param>
    /// <param name="stopTokenId">
    /// A token that ends speech and is kept in <paramref name="tokens"/>, or null if every end
    /// token is left out.
    /// </param>
    public static void WarnIfReached(string model, ReadOnlySpan<long> tokens, int limit, long? stopTokenId = null)
    {
        if (tokens.Length >= limit && (tokens.IsEmpty || tokens[^1] != stopTokenId))
            Warn(model, limit);
    }

    /// <summary>Warns that generation stopped after <paramref name="limit"/> new tokens.</summary>
    public static void Warn(string model, int limit) =>
        Trace.TraceWarning(
            $"{model} stopped at its limit of {limit} new tokens before the end of speech, so the audio is likely cut off. " +
            "Increase MaxNewTokens if the model's context allows it, or shorten the text.");
}
