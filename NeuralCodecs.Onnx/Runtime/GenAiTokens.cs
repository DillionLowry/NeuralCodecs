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
}
