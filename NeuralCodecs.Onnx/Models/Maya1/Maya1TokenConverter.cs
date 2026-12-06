using Microsoft.ML.OnnxRuntime;
using System.Collections.ObjectModel;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Converts Maya1 TTS model tokens to SNAC audio codes. Maya1 generates audio tokens in groups of 7
/// that must be redistributed into SNAC's 3-layer hierarchical structure.
/// </summary>
internal static class Maya1TokenConverter
{
    public const int CODE_TOKEN_OFFSET = 128266;
    public const int SNAC_MIN_ID = 128266;
    public const int SNAC_MAX_ID = 156937;
    private const int TOKENS_PER_FRAME = SnacFrames.CodesPerFrame;
    private const int CODEBOOK_SIZE = SnacFrames.CodebookSize;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(
        ReadOnlySpan<long> tokenIds,
        int? stopTokenId = 128258)
    {
        int audioCount = CountAndFindStop(tokenIds, stopTokenId, out int stopIndex);

        if (audioCount == 0)
            throw new ArgumentException("No audio tokens found in input", nameof(tokenIds));

        int numFrames = audioCount / TOKENS_PER_FRAME;

        if (numFrames == 0)
        {
            throw new ArgumentException(
                $"Not enough audio tokens to form a complete frame. Need at least {TOKENS_PER_FRAME}, got {audioCount}.",
                nameof(tokenIds));
        }

        int tokensToUse = numFrames * TOKENS_PER_FRAME;

        return RedistributeCodes(tokenIds, stopIndex, numFrames, tokensToUse);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(long[] tokenIds, int? stopTokenId = 128258)
        => ConvertTokensToSnacCodes(tokenIds.AsSpan(), stopTokenId);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(List<long> tokenIds, int? stopTokenId = 128258)
        => ConvertTokensToSnacCodes(CollectionsMarshal.AsSpan(tokenIds), stopTokenId);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int CountAndFindStop(ReadOnlySpan<long> tokenIds, int? stopTokenId, out int stopIndex)
    {
        ref long tokenRef = ref MemoryMarshal.GetReference(tokenIds);
        int length = tokenIds.Length;
        stopIndex = length;

        if (!stopTokenId.HasValue)
        {
            return CountValidTokens(tokenIds, length);
        }

        long stopToken = stopTokenId.Value;

        for (int i = 0; i < length; i++)
        {
            if (Unsafe.Add(ref tokenRef, i) == stopToken)
            {
                stopIndex = i;
                break;
            }
        }

        return CountValidTokens(tokenIds, stopIndex);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int CountValidTokens(ReadOnlySpan<long> tokenIds, int endIndex)
    {
        ref long tokenRef = ref MemoryMarshal.GetReference(tokenIds);
        int count = 0;
        int i = 0;
        int unrollEnd = endIndex - 3;

        // Unrolled loop for ILP
        for (; i < unrollEnd; i += 4)
        {
            long t0 = Unsafe.Add(ref tokenRef, i);
            long t1 = Unsafe.Add(ref tokenRef, i + 1);
            long t2 = Unsafe.Add(ref tokenRef, i + 2);
            long t3 = Unsafe.Add(ref tokenRef, i + 3);

            // Branchless unsigned comparison trick for range check
            count += ((uint)(t0 - SNAC_MIN_ID) <= (SNAC_MAX_ID - SNAC_MIN_ID)) ? 1 : 0;
            count += ((uint)(t1 - SNAC_MIN_ID) <= (SNAC_MAX_ID - SNAC_MIN_ID)) ? 1 : 0;
            count += ((uint)(t2 - SNAC_MIN_ID) <= (SNAC_MAX_ID - SNAC_MIN_ID)) ? 1 : 0;
            count += ((uint)(t3 - SNAC_MIN_ID) <= (SNAC_MAX_ID - SNAC_MIN_ID)) ? 1 : 0;
        }

        for (; i < endIndex; i++)
        {
            long token = Unsafe.Add(ref tokenRef, i);
            count += ((uint)(token - SNAC_MIN_ID) <= (SNAC_MAX_ID - SNAC_MIN_ID)) ? 1 : 0;
        }

        return count;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static IReadOnlyCollection<OrtValue> RedistributeCodes(
        ReadOnlySpan<long> tokenIds,
        int stopIndex,
        int numFrames,
        int tokensToUse)
    {
        // The OrtValues pin these arrays for their lifetime, so they are allocated at their exact
        // size rather than rented from the pool.
        long[] codes0 = new long[numFrames];
        long[] codes1 = new long[numFrames * 2];
        long[] codes2 = new long[numFrames * 4];

        Span<long> frameCodes = stackalloc long[TOKENS_PER_FRAME];
        int audioTokensProcessed = 0;

        for (int i = 0; i < stopIndex && audioTokensProcessed < tokensToUse; i++)
        {
            long token = tokenIds[i];

            // Skip non-SNAC tokens using branchless check
            if ((uint)(token - SNAC_MIN_ID) > (SNAC_MAX_ID - SNAC_MIN_ID))
                continue;

            int slot = audioTokensProcessed % TOKENS_PER_FRAME;
            frameCodes[slot] = ToCode(token);
            if (slot == TOKENS_PER_FRAME - 1)
                SnacFrames.Write(frameCodes, audioTokensProcessed / TOKENS_PER_FRAME, codes0, codes1, codes2);

            audioTokensProcessed++;
        }

        return new ReadOnlyCollection<OrtValue>(SnacFrames.CreateOrtValues(codes0, codes1, codes2, numFrames));
    }

    /// <summary>
    /// SNAC code of an audio token. Maya1 takes the offset from the token modulo the codebook
    /// size, as its reference does, so any token in the SNAC range maps to a valid code.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static long ToCode(long token) => (token - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static bool ValidateTokens(ReadOnlySpan<long> tokenIds)
    {
        ref long tokenRef = ref MemoryMarshal.GetReference(tokenIds);
        int length = tokenIds.Length;
        int i = 0;
        int unrollEnd = length - 3;

        for (; i < unrollEnd; i += 4)
        {
            long t0 = Unsafe.Add(ref tokenRef, i);
            long t1 = Unsafe.Add(ref tokenRef, i + 1);
            long t2 = Unsafe.Add(ref tokenRef, i + 2);
            long t3 = Unsafe.Add(ref tokenRef, i + 3);

            if (IsOutsideSnacRange(t0) || IsOutsideSnacRange(t1) || IsOutsideSnacRange(t2) || IsOutsideSnacRange(t3))
                return false;
        }

        for (; i < length; i++)
        {
            if (IsOutsideSnacRange(Unsafe.Add(ref tokenRef, i)))
                return false;
        }

        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsOutsideSnacRange(long token) => token < SNAC_MIN_ID || token > SNAC_MAX_ID;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static (int totalTokens, int audioTokens, int frames) GetTokenStats(ReadOnlySpan<long> tokenIds)
    {
        int audioTokenCount = CountValidTokens(tokenIds, tokenIds.Length);
        return (tokenIds.Length, audioTokenCount, audioTokenCount / TOKENS_PER_FRAME);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens, int? stopTokenId = 128258)
    {
        int count = CountAndFindStop(allTokens, stopTokenId, out int stopIndex);
        if (count == 0)
            return [];

        long[] result = new long[count];
        ref long tokenRef = ref MemoryMarshal.GetReference(allTokens);
        ref long resultRef = ref MemoryMarshal.GetReference(result.AsSpan());

        int writeIdx = 0;
        for (int i = 0; i < stopIndex; i++)
        {
            long token = Unsafe.Add(ref tokenRef, i);
            if ((uint)(token - SNAC_MIN_ID) <= (SNAC_MAX_ID - SNAC_MIN_ID))
            {
                Unsafe.Add(ref resultRef, writeIdx++) = token;
            }
        }

        return result;
    }
}