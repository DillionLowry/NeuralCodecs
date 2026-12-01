using System.Diagnostics;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Reports generation that stopped at its length limit instead of at the end of speech. The audio
/// of such a generation is usually cut off. Callers set <see cref="NeuralCodecs.Core.AudioResult.ReachedLengthLimit"/>
/// from the result.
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
    /// <returns>True when the limit was reached.</returns>
    public static bool WarnIfReached(string model, ReadOnlySpan<long> tokens, int limit, long? stopTokenId = null)
    {
        bool reached = tokens.Length >= limit && (tokens.IsEmpty || tokens[^1] != stopTokenId);
        if (reached)
            Warn(model, limit);
        return reached;
    }

    /// <summary>Warns that generation stopped after <paramref name="limit"/> new tokens.</summary>
    public static void Warn(string model, int limit) =>
        Trace.TraceWarning(
            $"{model} stopped at its limit of {limit} new tokens before the end of speech, so the audio is likely cut off. " +
            "Increase MaxNewTokens if the model's context allows it, or shorten the text.");
}

/// <summary>
/// Carries how a generation ended out of an iterator, which cannot return it directly.
/// </summary>
internal sealed class GenerationOutcome
{
    private volatile bool _reachedLengthLimit;

    /// <summary>True once the generation has reached its length limit. Safe to set from several threads.</summary>
    public bool ReachedLengthLimit
    {
        get => _reachedLengthLimit;
        set => _reachedLengthLimit = value;
    }
}
