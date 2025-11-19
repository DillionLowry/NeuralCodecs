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
    /// <summary>
    /// Token offset used by Maya1 TTS. All audio tokens are >= this value.
    /// </summary>
    public const int CODE_TOKEN_OFFSET = 128266;

    /// <summary>
    /// Minimum SNAC token ID.
    /// </summary>
    public const int SNAC_MIN_ID = 128266;

    /// <summary>
    /// Maximum SNAC token ID (128266 + 7*4096 - 1).
    /// </summary>
    public const int SNAC_MAX_ID = 156937;

    /// <summary>
    /// Number of tokens per audio frame in Maya1 output.
    /// </summary>
    private const int TOKENS_PER_FRAME = 7;

    /// <summary>
    /// SNAC codebook size (4096 codes per layer).
    /// </summary>
    private const int CODEBOOK_SIZE = 4096;

    /// <summary>
    /// Converts Maya1 TTS token IDs to SNAC audio codes.
    /// Filters to only SNAC tokens (128266-156937) and truncates to nearest multiple of 7.
    /// </summary>
    /// <param name="tokenIds">Token IDs from Maya1 TTS model</param>
    /// <param name="stopTokenId">Optional stop token ID (default: 128258 for CODE_END)</param>
    /// <param name="verbose">Whether to output verbose logging</param>
    /// <returns>Collection of OrtValue objects representing SNAC codes at 3 hierarchical levels</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    [SkipLocalsInit]
    public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(
        ReadOnlySpan<long> tokenIds, 
        int? stopTokenId = 128258,
        bool verbose = false)
    {
        // Filter to only SNAC tokens and handle stop token
        var audioTokens = FilterAudioTokens(tokenIds, stopTokenId);

        if (audioTokens.Length == 0)
        {
            throw new ArgumentException("No audio tokens found in input", nameof(tokenIds));
        }

        // Ensure we have complete frames (truncate to nearest multiple of 7)
        int numFrames = audioTokens.Length / TOKENS_PER_FRAME;

        if (numFrames == 0)
        {
            throw new ArgumentException(
                $"Not enough audio tokens to form a complete frame. Need at least {TOKENS_PER_FRAME}, got {audioTokens.Length}.",
                nameof(tokenIds));
        }

        // Only use complete frames
        int tokensToUse = numFrames * TOKENS_PER_FRAME;

        if (tokensToUse < audioTokens.Length)
        {
            Console.WriteLine($"Note: Truncating {audioTokens.Length - tokensToUse} incomplete trailing tokens (using {tokensToUse} of {audioTokens.Length} tokens)");
            audioTokens = audioTokens[..tokensToUse];
        }

        // Redistribute tokens into SNAC's 3-layer structure
        return RedistributeCodes(audioTokens, numFrames, verbose);
    }

    /// <summary>
    /// Converts Maya1 TTS token IDs to SNAC audio codes (array overload).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(long[] tokenIds, int? stopTokenId = 128258, bool verbose = false)
        => ConvertTokensToSnacCodes(tokenIds.AsSpan(), stopTokenId, verbose);

    /// <summary>
    /// Converts Maya1 TTS token IDs to SNAC audio codes (list overload).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(List<long> tokenIds, int? stopTokenId = 128258, bool verbose = false)
        => ConvertTokensToSnacCodes(tokenIds.ToArray().AsSpan(), stopTokenId, verbose);

    /// <summary>
    /// Filters tokens to only include valid SNAC audio tokens (128266-156937).
    /// Stops at the first occurrence of stopTokenId if provided.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    [SkipLocalsInit]
    private static long[] FilterAudioTokens(ReadOnlySpan<long> tokenIds, int? stopTokenId)
    {
        // First pass: count valid tokens
        int validCount = 0;
        int stopIndex = tokenIds.Length;
        
        for (int i = 0; i < tokenIds.Length; i++)
        {
            var token = tokenIds[i];
            
            // Stop at end token if specified
            if (stopTokenId.HasValue && token == stopTokenId.Value)
            {
                stopIndex = i;
                break;
            }

            // Count tokens in SNAC range
            if (token >= SNAC_MIN_ID && token <= SNAC_MAX_ID)
            {
                validCount++;
            }
        }

        if (validCount == 0)
            return Array.Empty<long>();

        // Second pass: copy valid tokens
        var result = new long[validCount];
        int writeIndex = 0;
        
        for (int i = 0; i < stopIndex && writeIndex < validCount; i++)
        {
            var token = tokenIds[i];
            if (token >= SNAC_MIN_ID && token <= SNAC_MAX_ID)
            {
                result[writeIndex++] = token;
            }
        }

        return result;
    }

    /// <summary>
    /// Redistributes Maya1 tokens into SNAC's 3-layer hierarchical code structure.
    ///
    /// Token Layout (7 tokens per frame):
    /// - Token 0: Layer 0 (coarsest representation) - stride 4
    /// - Token 1, 4: Layer 1 (middle representation) - stride 2
    /// - Token 2, 3, 5, 6: Layer 2 (finest representation) - stride 1
    ///
    /// This maintains the 4:2:1 stride ratio for hierarchical audio reconstruction.
    /// Each token is converted from Maya1 token ID to SNAC code by:
    /// (token - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    [SkipLocalsInit]
    private static IReadOnlyCollection<OrtValue> RedistributeCodes(long[] audioTokens, int numFrames, bool verbose)
    {
        // Prepare layer arrays
        var codes0 = new long[numFrames];           // Layer 0: 1 code per frame
        var codes1 = new long[numFrames * 2];       // Layer 1: 2 codes per frame
        var codes2 = new long[numFrames * 4];       // Layer 2: 4 codes per frame

        // Get spans for direct access
        var audioSpan = audioTokens.AsSpan();
        var codes0Span = codes0.AsSpan();
        var codes1Span = codes1.AsSpan();
        var codes2Span = codes2.AsSpan();

        // Redistribute tokens into layers and convert to SNAC codes
        for (int frame = 0; frame < numFrames; frame++)
        {
            int baseIdx = frame * TOKENS_PER_FRAME;

            // Layer 0 (coarsest, stride 4): token 0
            codes0Span[frame] = (audioSpan[baseIdx + 0] - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE;

            // Layer 1 (medium, stride 2): tokens 1 and 4
            int layer1Base = frame * 2;
            codes1Span[layer1Base + 0] = (audioSpan[baseIdx + 1] - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE;
            codes1Span[layer1Base + 1] = (audioSpan[baseIdx + 4] - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE;

            // Layer 2 (finest, stride 1): tokens 2, 3, 5, 6
            int layer2Base = frame * 4;
            codes2Span[layer2Base + 0] = (audioSpan[baseIdx + 2] - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE;
            codes2Span[layer2Base + 1] = (audioSpan[baseIdx + 3] - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE;
            codes2Span[layer2Base + 2] = (audioSpan[baseIdx + 5] - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE;
            codes2Span[layer2Base + 3] = (audioSpan[baseIdx + 6] - CODE_TOKEN_OFFSET) % CODEBOOK_SIZE;
        }

        // Create SNAC-compatible 2D tensors [batch_size, num_codes]
        var codes0Tensor = new DenseTensor<long>(new[] { 1, numFrames });
        var codes1Tensor = new DenseTensor<long>(new[] { 1, numFrames * 2 });
        var codes2Tensor = new DenseTensor<long>(new[] { 1, numFrames * 4 });

        // Copy data using spans for performance
        codes0Span.CopyTo(codes0Tensor.Buffer.Span);
        codes1Span.CopyTo(codes1Tensor.Buffer.Span);
        codes2Span.CopyTo(codes2Tensor.Buffer.Span);

        // Verbose logging
        if (verbose)
        {
            Console.WriteLine($"SNAC conversion: {numFrames} frames ({audioTokens.Length} tokens)");
            if (numFrames > 0)
            {
                Console.WriteLine($"  First frame codes - L0: {codes0[0]}, L1: [{codes1[0]}, {codes1[1]}], L2: [{codes2[0]}, {codes2[1]}, {codes2[2]}, {codes2[3]}]");
            }
        }

        // Create OrtValues from tensors with 2D shapes [batch_size, num_codes]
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

    /// <summary>
    /// Validates that token IDs are within the expected range for Maya1 audio tokens.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static bool ValidateTokens(ReadOnlySpan<long> tokenIds)
    {
        foreach (var token in tokenIds)
        {
            if (token >= SNAC_MIN_ID && token <= SNAC_MAX_ID)
            {
                continue;
            }
            // Allow special tokens outside SNAC range
            if (token < SNAC_MIN_ID)
            {
                continue;
            }
            // Token is above max valid range
            return false;
        }
        return true;
    }

    /// <summary>
    /// Gets statistics about Maya1 tokens for debugging.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static (int totalTokens, int audioTokens, int frames) GetTokenStats(ReadOnlySpan<long> tokenIds)
    {
        int audioTokenCount = 0;

        foreach (var token in tokenIds)
        {
            if (token >= SNAC_MIN_ID && token <= SNAC_MAX_ID)
            {
                audioTokenCount++;
            }
        }

        int frames = audioTokenCount / TOKENS_PER_FRAME;

        return (tokenIds.Length, audioTokenCount, frames);
    }

    /// <summary>
    /// Extracts only audio tokens from a sequence of all tokens.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens, int? stopTokenId = 128258)
    {
        return FilterAudioTokens(allTokens, stopTokenId);
    }
}
