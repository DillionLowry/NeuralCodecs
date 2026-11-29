using Microsoft.ML.OnnxRuntimeGenAI;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Reads generated tokens from a GenAI generator the same way on every device.
/// </summary>
internal static class GenAiTokens
{
    /// <summary>
    /// The export's end tokens: <c>eos_token_id</c> in genai_config.json.
    /// </summary>
    public static int[] EndTokenIds(Tokenizer tokenizer) => tokenizer.GetEosTokenIds().ToArray();

    /// <summary>
    /// Reads the token that the last <see cref="Generator.GenerateNextToken"/> call added to
    /// sequence 0.
    /// </summary>
    /// <param name="generator">The generator after a <see cref="Generator.GenerateNextToken"/> call.</param>
    /// <param name="endTokenIds">The export's end tokens (see <see cref="EndTokenIds"/>).</param>
    /// <param name="sequenceLength">
    /// Length of sequence 0 before the call. Updated to its length after the call.
    /// </param>
    /// <param name="token">The new token, when the method returns true.</param>
    /// <returns>
    /// True for a new token. False when the step added nothing or added an end token, which
    /// means generation is done.
    /// </returns>
    /// <remarks>
    /// GenAI stops when it samples an end token. The CPU search appends that token to the
    /// sequence and the CUDA search does not, so end tokens are never returned, and both devices
    /// give the same tokens. The token that fills <c>max_length</c> is appended on both devices
    /// and is returned.
    /// </remarks>
    public static bool TryReadNewToken(Generator generator, int[] endTokenIds, ref int sequenceLength, out long token)
    {
        var sequence = generator.GetSequence(0);
        if (sequence.Length <= sequenceLength)
        {
            token = 0;
            return false;
        }

        sequenceLength = sequence.Length;
        int last = sequence[^1];
        token = last;
        return Array.IndexOf(endTokenIds, last) < 0;
    }

    /// <summary>
    /// Reads the generated part of each sequence of a finished beam search, best first.
    /// </summary>
    /// <param name="generator">A beam search generator whose <see cref="Generator.IsDone"/> is true.</param>
    /// <param name="count">Number of sequences, at most <c>num_return_sequences</c>.</param>
    /// <param name="promptLength">Number of prompt tokens, which are not returned.</param>
    /// <param name="endTokenIds">The export's end tokens (see <see cref="EndTokenIds"/>).</param>
    /// <param name="stopTokenId">A model token that ends a sequence and is returned, or null.</param>
    /// <remarks>
    /// Beams are reordered while they grow, and the first <see cref="Generator.GetSequence"/> call
    /// finalizes the search. Do not read a sequence before the search is done.
    /// </remarks>
    public static long[][] ReadBeamSequences(
        Generator generator, int count, int promptLength, int[] endTokenIds, int? stopTokenId)
    {
        var results = new long[count][];
        for (int i = 0; i < count; i++)
            results[i] = TrimBeamSequence(generator.GetSequence((ulong)i), promptLength, endTokenIds, stopTokenId);
        return results;
    }

    /// <summary>
    /// The generated part of a finished sequence. It stops before an end token (finished beams are
    /// padded after it) and after <paramref name="stopTokenId"/>, as the step by step loops do.
    /// </summary>
    internal static long[] TrimBeamSequence(
        ReadOnlySpan<int> sequence, int promptLength, int[] endTokenIds, int? stopTokenId)
    {
        var tokens = new List<long>(Math.Max(0, sequence.Length - promptLength));
        for (int i = promptLength; i < sequence.Length; i++)
        {
            int token = sequence[i];
            if (Array.IndexOf(endTokenIds, token) >= 0)
                break;

            tokens.Add(token);
            if (token == stopTokenId)
                break;
        }
        return [.. tokens];
    }
}
