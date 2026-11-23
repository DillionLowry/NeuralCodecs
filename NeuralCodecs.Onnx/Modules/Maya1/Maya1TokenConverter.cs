using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Buffers;
using System.Collections.ObjectModel;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Modules.Maya1;

/// <summary>
/// Converts Maya1 TTS model tokens to SNAC audio codes.
/// Maya1 generates audio tokens in groups of 7 that must be redistributed 
/// into SNAC's 3-layer hierarchical structure.
/// </summary>
public static class Maya1TokenConverter
{
    public const int CODE_TOKEN_OFFSET = 128266;
    public const int SNAC_MIN_ID = 128266;
    public const int SNAC_MAX_ID = 156937;
    private const int TOKENS_PER_FRAME = 7;
    private const int CODEBOOK_SIZE = 4096;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(
        ReadOnlySpan<long> tokenIds,
        int? stopTokenId = 128258,
        bool verbose = false)
    {
        int audioCount = CountAndFindStop(tokenIds, stopTokenId, out int stopIndex);

        if (audioCount == 0)
            throw new ArgumentException("No audio tokens found in input", nameof(tokenIds));

        int numFrames = audioCount / TOKENS_PER_FRAME;

        if (numFrames == 0)
            throw new ArgumentException(
                $"Not enough audio tokens to form a complete frame. Need at least {TOKENS_PER_FRAME}, got {audioCount}.",
                nameof(tokenIds));

        int tokensToUse = numFrames * TOKENS_PER_FRAME;

        if (tokensToUse < audioCount && verbose)
            Console.WriteLine($"Note: Truncating {audioCount - tokensToUse} incomplete trailing tokens (using {tokensToUse} of {audioCount} tokens)");

        return RedistributeCodes(tokenIds, stopIndex, numFrames, tokensToUse, verbose);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(long[] tokenIds, int? stopTokenId = 128258, bool verbose = false)
        => ConvertTokensToSnacCodes(tokenIds.AsSpan(), stopTokenId, verbose);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(List<long> tokenIds, int? stopTokenId = 128258, bool verbose = false)
        => ConvertTokensToSnacCodes(CollectionsMarshal.AsSpan(tokenIds), stopTokenId, verbose);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int CountAndFindStop(ReadOnlySpan<long> tokenIds, int? stopTokenId, out int stopIndex)
    {
        ref long tokenRef = ref MemoryMarshal.GetReference(tokenIds);
        int length = tokenIds.Length;
        stopIndex = length;

        if (!stopTokenId.HasValue)
        {
            // Fast path: no stop token, just count
            return CountValidTokens(tokenIds, length);
        }

        long stopToken = stopTokenId.Value;

        // Find stop token first (single scan)
        for (int i = 0; i < length; i++)
        {
            if (Unsafe.Add(ref tokenRef, i) == stopToken)
            {
                stopIndex = i;
                break;
            }
        }

        // Count valid tokens up to stop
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

            // Branchless: unsigned comparison trick for range check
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
        int tokensToUse,
        bool verbose)
    {
        long[] codes0 = ArrayPool<long>.Shared.Rent(numFrames);
        long[] codes1 = ArrayPool<long>.Shared.Rent(numFrames * 2);
        long[] codes2 = ArrayPool<long>.Shared.Rent(numFrames * 4);

        try
        {
            Span<long> codes0Span = codes0.AsSpan(0, numFrames);
            Span<long> codes1Span = codes1.AsSpan(0, numFrames * 2);
            Span<long> codes2Span = codes2.AsSpan(0, numFrames * 4);

            ref long tokenRef = ref MemoryMarshal.GetReference(tokenIds);
            ref long c0Ref = ref MemoryMarshal.GetReference(codes0Span);
            ref long c1Ref = ref MemoryMarshal.GetReference(codes1Span);
            ref long c2Ref = ref MemoryMarshal.GetReference(codes2Span);

            int audioTokensProcessed = 0;
            int frameIdx = 0;

            for (int i = 0; i < stopIndex && audioTokensProcessed < tokensToUse; i++)
            {
                long token = Unsafe.Add(ref tokenRef, i);

                // Skip non-SNAC tokens using branchless check
                if ((uint)(token - SNAC_MIN_ID) > (SNAC_MAX_ID - SNAC_MIN_ID))
                    continue;

                long code = (token - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE;
                int posInFrame = audioTokensProcessed % TOKENS_PER_FRAME;

                // Compiler generates jump table for dense switch
                switch (posInFrame)
                {
                    case 0:
                        Unsafe.Add(ref c0Ref, frameIdx) = code;
                        break;
                    case 1:
                        Unsafe.Add(ref c1Ref, frameIdx << 1) = code;
                        break;
                    case 2:
                        Unsafe.Add(ref c2Ref, frameIdx << 2) = code;
                        break;
                    case 3:
                        Unsafe.Add(ref c2Ref, (frameIdx << 2) + 1) = code;
                        break;
                    case 4:
                        Unsafe.Add(ref c1Ref, (frameIdx << 1) + 1) = code;
                        break;
                    case 5:
                        Unsafe.Add(ref c2Ref, (frameIdx << 2) + 2) = code;
                        break;
                    case 6:
                        Unsafe.Add(ref c2Ref, (frameIdx << 2) + 3) = code;
                        frameIdx++;
                        break;
                }

                audioTokensProcessed++;
            }

            if (verbose && numFrames > 0)
            {
                Console.WriteLine($"SNAC conversion: {numFrames} frames ({tokensToUse} tokens)");
                Console.WriteLine($"  First frame codes - L0: {codes0[0]}, L1: [{codes1[0]}, {codes1[1]}], L2: [{codes2[0]}, {codes2[1]}, {codes2[2]}, {codes2[3]}]");
            }

            var codes0Tensor = new DenseTensor<long>(new[] { 1, numFrames });
            var codes1Tensor = new DenseTensor<long>(new[] { 1, numFrames * 2 });
            var codes2Tensor = new DenseTensor<long>(new[] { 1, numFrames * 4 });

            codes0Span.CopyTo(codes0Tensor.Buffer.Span);
            codes1Span.CopyTo(codes1Tensor.Buffer.Span);
            codes2Span.CopyTo(codes2Tensor.Buffer.Span);

            var ortValue0 = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                codes0Tensor.Buffer,
                new long[] { 1, numFrames });

            var ortValue1 = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                codes1Tensor.Buffer,
                new long[] { 1, numFrames * 2 });

            var ortValue2 = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                codes2Tensor.Buffer,
                new long[] { 1, numFrames * 4 });

            return new ReadOnlyCollection<OrtValue>(new[] { ortValue0, ortValue1, ortValue2 });
        }
        finally
        {
            ArrayPool<long>.Shared.Return(codes0);
            ArrayPool<long>.Shared.Return(codes1);
            ArrayPool<long>.Shared.Return(codes2);
        }
    }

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
            return Array.Empty<long>();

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