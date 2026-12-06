using Microsoft.ML.OnnxRuntime;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Converts Orpheus TTS model tokens to SNAC audio codes. Orpheus is a Llama-3B based TTS model
/// that generates audio tokens in groups of 7. These tokens must be redistributed into SNAC's
/// 3-layer hierarchical structure.
/// </summary>
/// <remarks>
/// Audio tokens are those at or above <see cref="CODE_TOKEN_OFFSET"/>. The n-th audio token is
/// slot <c>n % 7</c> of frame <c>n / 7</c>, and its code is
/// <c>token - CODE_TOKEN_OFFSET - slot * 4096</c>. A frame with a code outside 0 to 4095 (a token
/// generated for the wrong slot) is skipped as a whole, so the frames after it keep their slots.
/// </remarks>
internal static class OrpheusTokenConverter
{
    public const int CODE_TOKEN_OFFSET = 128266;
    private const int TOKENS_PER_FRAME = SnacFrames.CodesPerFrame;
    private const int CODEBOOK_SIZE = SnacFrames.CodebookSize;

    /// <summary>
    /// Converts Orpheus TTS token IDs to SNAC audio codes. Tokens below
    /// <see cref="CODE_TOKEN_OFFSET"/> (stop tokens, padding) are ignored, an incomplete last
    /// frame is dropped, and frames with an invalid code are skipped.
    /// </summary>
    /// <param name="tokenIds">Token IDs from Orpheus TTS model</param>
    /// <returns>Array of 3 OrtValue objects representing SNAC codes at hierarchical levels</returns>
    /// <exception cref="ArgumentException">
    /// The tokens contain no complete frame, or no frame with valid codes.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static OrtValue[] ConvertTokensToSnacCodes(ReadOnlySpan<long> tokenIds)
    {
        int audioCount = 0;
        foreach (var token in tokenIds)
        {
            if (token >= CODE_TOKEN_OFFSET)
                audioCount++;
        }

        if (audioCount == 0)
            throw new ArgumentException("No audio tokens found in input", nameof(tokenIds));

        int numFrames = audioCount / TOKENS_PER_FRAME;

        if (numFrames == 0)
        {
            throw new ArgumentException(
                $"Not enough audio tokens to form a complete frame. Need at least {TOKENS_PER_FRAME}, got {audioCount}.",
                nameof(tokenIds));
        }

        // The OrtValues pin these arrays, so they are allocated rather than rented.
        var codes0 = new long[numFrames];
        var codes1 = new long[numFrames * 2];
        var codes2 = new long[numFrames * 4];

        Span<long> frameTokens = stackalloc long[TOKENS_PER_FRAME];
        Span<long> frameCodes = stackalloc long[TOKENS_PER_FRAME];
        int filled = 0;
        int framesRead = 0;
        int validFrames = 0;

        foreach (var token in tokenIds)
        {
            if (token < CODE_TOKEN_OFFSET)
                continue;

            frameTokens[filled++] = token;
            if (filled < TOKENS_PER_FRAME)
                continue;

            filled = 0;
            if (TryMapFrame(frameTokens, frameCodes))
                SnacFrames.Write(frameCodes, validFrames++, codes0, codes1, codes2);

            if (++framesRead == numFrames)
                break;
        }

        if (validFrames == 0)
            throw new ArgumentException($"None of the {numFrames} frames has valid SNAC codes.", nameof(tokenIds));

        if (validFrames < numFrames)
            Trace.TraceWarning($"Orpheus: skipped {numFrames - validFrames} of {numFrames} frames that contain a token for the wrong slot.");

        return SnacFrames.CreateOrtValues(codes0, codes1, codes2, validFrames);
    }

    public static OrtValue[] ConvertTokensToSnacCodes(long[] tokenIds)
        => ConvertTokensToSnacCodes(tokenIds.AsSpan());

    public static OrtValue[] ConvertTokensToSnacCodes(List<long> tokenIds)
        => ConvertTokensToSnacCodes(CollectionsMarshal.AsSpan(tokenIds));

    /// <summary>
    /// Maps the seven audio tokens of one frame to SNAC codes.
    /// </summary>
    /// <param name="frameTokens">Seven consecutive audio tokens, starting at slot 0.</param>
    /// <param name="frameCodes">Receives the seven codes.</param>
    /// <returns>False when a token's code is outside its slot's 0 to 4095 range.</returns>
    internal static bool TryMapFrame(ReadOnlySpan<long> frameTokens, Span<long> frameCodes)
    {
        for (int slot = 0; slot < TOKENS_PER_FRAME; slot++)
            frameCodes[slot] = frameTokens[slot] - CODE_TOKEN_OFFSET - (long)slot * CODEBOOK_SIZE;

        return SnacFrames.IsValid(frameCodes[..TOKENS_PER_FRAME]);
    }

    /// <summary>
    /// Validates that token IDs are within the expected range for Orpheus audio tokens.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool ValidateTokens(ReadOnlySpan<long> tokenIds)
    {
        ref long tokenRef = ref MemoryMarshal.GetReference(tokenIds);

        for (int i = 0; i < tokenIds.Length; i++)
        {
            long token = Unsafe.Add(ref tokenRef, i);

            if (token >= CODE_TOKEN_OFFSET)
            {
                long codeValue = token - CODE_TOKEN_OFFSET;
                if ((ulong)codeValue >= TOKENS_PER_FRAME * CODEBOOK_SIZE)
                {
                    return false;
                }
            }
        }
        return true;
    }

    /// <summary>
    /// Gets statistics about Orpheus tokens for debugging.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static (int totalTokens, int audioTokens, int frames) GetTokenStats(ReadOnlySpan<long> tokenIds)
    {
        int audioTokenCount = 0;
        ref long tokenRef = ref MemoryMarshal.GetReference(tokenIds);

        for (int i = 0; i < tokenIds.Length; i++)
        {
            long token = Unsafe.Add(ref tokenRef, i);
            if (token >= CODE_TOKEN_OFFSET)
            {
                audioTokenCount++;
            }
        }

        return (tokenIds.Length, audioTokenCount, audioTokenCount / TOKENS_PER_FRAME);
    }

    /// <summary>
    /// Batch converts multiple token sequences.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static OrtValue[][] ConvertTokensToSnacCodesBatch(ReadOnlySpan<long[]> tokenSequences)
    {
        var results = new OrtValue[tokenSequences.Length][];

        for (int i = 0; i < tokenSequences.Length; i++)
        {
            results[i] = ConvertTokensToSnacCodes(tokenSequences[i]);
        }

        return results;
    }

    /// <summary>
    /// Instance form of <see cref="ConvertTokensToSnacCodes(ReadOnlySpan{long})"/>, with the same
    /// results. The conversion no longer needs a filtering buffer, so there is nothing to reuse.
    /// </summary>
    internal sealed class ReusableConverter : IDisposable
    {
        private bool _disposed;

        /// <summary>Creates a converter.</summary>
        /// <param name="maxTokens">Unused. Kept for source compatibility.</param>
        public ReusableConverter(int maxTokens = 4096)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(maxTokens);
        }

        /// <inheritdoc cref="ConvertTokensToSnacCodes(ReadOnlySpan{long})"/>
        public OrtValue[] Convert(ReadOnlySpan<long> tokenIds)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return ConvertTokensToSnacCodes(tokenIds);
        }

        public void Dispose() => _disposed = true;
    }
}
