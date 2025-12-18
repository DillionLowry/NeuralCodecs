using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Modules.Orpheus
{
    /// <summary>
    /// Converts Orpheus TTS model tokens to SNAC audio codes.
    /// Orpheus is a Llama-3B based TTS model that generates audio tokens in groups of 7.
    /// These tokens must be redistributed into SNAC's 3-layer hierarchical structure.
    /// </summary>
    public static class OrpheusTokenConverter
    {
        public const int CODE_TOKEN_OFFSET = 128266;
        private const int TOKENS_PER_FRAME = 7;
        private const int CODEBOOK_SIZE = 4096;

        /// <summary>
        /// Converts Orpheus TTS token IDs to SNAC audio codes.
        /// Automatically filters out invalid tokens (stop tokens, padding) and truncates to nearest multiple of 7.
        /// </summary>
        /// <param name="tokenIds">Token IDs from Orpheus TTS model (must be >= CODE_TOKEN_OFFSET)</param>
        /// <returns>Array of 3 OrtValue objects representing SNAC codes at hierarchical levels</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static OrtValue[] ConvertTokensToSnacCodes(ReadOnlySpan<long> tokenIds)
        {
            var audioTokens = FilterAudioTokensOptimized(tokenIds, out int validCount);

            if (validCount == 0)
            {
                ArrayPool<long>.Shared.Return(audioTokens);
                throw new ArgumentException("No audio tokens found in input", nameof(tokenIds));
            }

            int numFrames = validCount / TOKENS_PER_FRAME;

            if (numFrames == 0)
            {
                ArrayPool<long>.Shared.Return(audioTokens);
                throw new ArgumentException(
                    $"Not enough audio tokens to form a complete frame. Need at least {TOKENS_PER_FRAME}, got {validCount}.",
                    nameof(tokenIds));
            }

            int tokensToUse = numFrames * TOKENS_PER_FRAME;

            if (tokensToUse < validCount)
            {
                Console.WriteLine($"Note: Truncating {validCount - tokensToUse} incomplete trailing tokens (using {tokensToUse} of {validCount} tokens)");
            }

            try
            {
                return RedistributeCodesOptimized(audioTokens.AsSpan(0, tokensToUse), numFrames);
            }
            finally
            {
                ArrayPool<long>.Shared.Return(audioTokens);
            }
        }

        public static OrtValue[] ConvertTokensToSnacCodes(long[] tokenIds)
            => ConvertTokensToSnacCodes(tokenIds.AsSpan());

        public static OrtValue[] ConvertTokensToSnacCodes(List<long> tokenIds)
            => ConvertTokensToSnacCodes(CollectionsMarshal.AsSpan(tokenIds));

        /// <summary>
        /// Filters tokens to only include valid audio tokens using vectorized operations where possible.
        /// Returns a rented array from ArrayPool - caller must return it.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static long[] FilterAudioTokensOptimized(ReadOnlySpan<long> tokenIds, out int validCount)
        {
            var buffer = ArrayPool<long>.Shared.Rent(tokenIds.Length);
            int writeIdx = 0;
            int audioTokenIndex = 0;

            ref long tokenRef = ref MemoryMarshal.GetReference(tokenIds);
            ref long bufferRef = ref MemoryMarshal.GetArrayDataReference(buffer);

            for (int i = 0; i < tokenIds.Length; i++)
            {
                long token = Unsafe.Add(ref tokenRef, i);

                if (token >= CODE_TOKEN_OFFSET)
                {
                    long codeValue = token - CODE_TOKEN_OFFSET;
                    int positionOffset = audioTokenIndex % TOKENS_PER_FRAME * CODEBOOK_SIZE;
                    long finalValue = codeValue - positionOffset;

                    if (finalValue > 0)
                    {
                        Unsafe.Add(ref bufferRef, writeIdx++) = finalValue;
                    }

                    audioTokenIndex++;
                }
            }

            validCount = writeIdx;
            return buffer;
        }

        /// <summary>
        /// Redistributes Orpheus tokens into SNAC's 3-layer hierarchical code structure.
        /// Uses direct memory operations for maximum performance.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static OrtValue[] RedistributeCodesOptimized(ReadOnlySpan<long> audioTokens, int numFrames)
        {
            var codes0 = GC.AllocateUninitializedArray<long>(numFrames);
            var codes1 = GC.AllocateUninitializedArray<long>(numFrames * 2);
            var codes2 = GC.AllocateUninitializedArray<long>(numFrames * 4);

            ref long srcRef = ref MemoryMarshal.GetReference(audioTokens);
            ref long dst0Ref = ref MemoryMarshal.GetArrayDataReference(codes0);
            ref long dst1Ref = ref MemoryMarshal.GetArrayDataReference(codes1);
            ref long dst2Ref = ref MemoryMarshal.GetArrayDataReference(codes2);

            for (int frame = 0; frame < numFrames; frame++)
            {
                int baseIdx = frame * TOKENS_PER_FRAME;

                // Layer 0: token 0
                Unsafe.Add(ref dst0Ref, frame) = Unsafe.Add(ref srcRef, baseIdx);

                // Layer 1: tokens 1 and 4
                int l1Base = frame * 2;
                Unsafe.Add(ref dst1Ref, l1Base) = Unsafe.Add(ref srcRef, baseIdx + 1);
                Unsafe.Add(ref dst1Ref, l1Base + 1) = Unsafe.Add(ref srcRef, baseIdx + 4);

                // Layer 2: tokens 2, 3, 5, 6
                int l2Base = frame * 4;
                Unsafe.Add(ref dst2Ref, l2Base) = Unsafe.Add(ref srcRef, baseIdx + 2);
                Unsafe.Add(ref dst2Ref, l2Base + 1) = Unsafe.Add(ref srcRef, baseIdx + 3);
                Unsafe.Add(ref dst2Ref, l2Base + 2) = Unsafe.Add(ref srcRef, baseIdx + 5);
                Unsafe.Add(ref dst2Ref, l2Base + 3) = Unsafe.Add(ref srcRef, baseIdx + 6);
            }

            return CreateOrtValuesDirect(codes0, codes1, codes2, numFrames);
        }

        /// <summary>
        /// Creates OrtValues directly from arrays without intermediate DenseTensor allocation.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static OrtValue[] CreateOrtValuesDirect(long[] codes0, long[] codes1, long[] codes2, int numFrames)
        {
            var ortValue0 = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                codes0.AsMemory(),
                [1, numFrames]);

            var ortValue1 = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                codes1.AsMemory(),
                [1, numFrames * 2]);

            var ortValue2 = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                codes2.AsMemory(),
                [1, numFrames * 4]);

            return [ortValue0, ortValue1, ortValue2];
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
        /// Batch conversion optimized for multiple token sequences.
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
        /// Pre-allocates and reuses filtering buffer for repeated conversions.
        /// Use for high-throughput scenarios.
        /// </summary>
        public sealed class ReusableConverter : IDisposable
        {
            private long[]? _filterBuffer;
            private bool _disposed;

            public ReusableConverter(int maxTokens = 4096)
            {
                _filterBuffer = ArrayPool<long>.Shared.Rent(maxTokens);
            }

            [MethodImpl(MethodImplOptions.AggressiveOptimization)]
            public OrtValue[] Convert(ReadOnlySpan<long> tokenIds)
            {
                if (_disposed || _filterBuffer is null)
                    throw new ObjectDisposedException(nameof(ReusableConverter));

                if (tokenIds.Length > _filterBuffer.Length)
                {
                    ArrayPool<long>.Shared.Return(_filterBuffer);
                    _filterBuffer = ArrayPool<long>.Shared.Rent(tokenIds.Length);
                }

                int writeIdx = 0;
                int audioTokenIndex = 0;

                ref long tokenRef = ref MemoryMarshal.GetReference(tokenIds);
                ref long bufferRef = ref MemoryMarshal.GetArrayDataReference(_filterBuffer);

                for (int i = 0; i < tokenIds.Length; i++)
                {
                    long token = Unsafe.Add(ref tokenRef, i);

                    if (token >= CODE_TOKEN_OFFSET)
                    {
                        long codeValue = token - CODE_TOKEN_OFFSET;
                        int positionOffset = audioTokenIndex % TOKENS_PER_FRAME * CODEBOOK_SIZE;
                        long finalValue = codeValue - positionOffset;

                        if (finalValue > 0)
                        {
                            Unsafe.Add(ref bufferRef, writeIdx++) = finalValue;
                        }

                        audioTokenIndex++;
                    }
                }

                if (writeIdx == 0)
                    throw new ArgumentException("No audio tokens found in input", nameof(tokenIds));

                int numFrames = writeIdx / TOKENS_PER_FRAME;

                if (numFrames == 0)
                    throw new ArgumentException(
                        $"Not enough audio tokens to form a complete frame. Need at least {TOKENS_PER_FRAME}, got {writeIdx}.",
                        nameof(tokenIds));

                int tokensToUse = numFrames * TOKENS_PER_FRAME;

                return RedistributeCodesOptimized(
                    new ReadOnlySpan<long>(_filterBuffer, 0, tokensToUse),
                    numFrames);
            }

            public void Dispose()
            {
                if (!_disposed && _filterBuffer != null)
                {
                    ArrayPool<long>.Shared.Return(_filterBuffer);
                    _filterBuffer = null;
                    _disposed = true;
                }
            }
        }
    }
}