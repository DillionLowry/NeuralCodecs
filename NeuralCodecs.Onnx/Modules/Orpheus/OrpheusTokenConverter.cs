using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Collections.ObjectModel;

namespace NeuralCodecs.Onnx.Modules.Orpheus
{
    /// <summary>
    /// Converts Orpheus TTS model tokens to SNAC audio codes.
    /// Orpheus is a Llama-3B based TTS model that generates audio tokens in groups of 7.
    /// These tokens must be redistributed into SNAC's 3-layer hierarchical structure.
    /// </summary>
    public static class OrpheusTokenConverter
    {
        /// <summary>
        /// Token offset used by Orpheus TTS. All audio tokens are >= this value.
        /// </summary>
        public const int CODE_TOKEN_OFFSET = 128266;

        /// <summary>
        /// Number of tokens per audio frame in Orpheus output.
        /// </summary>
        private const int TOKENS_PER_FRAME = 7;

        /// <summary>
        /// SNAC codebook size (4096 codes per layer).
        /// </summary>
        private const int CODEBOOK_SIZE = 4096;
        private const string CUSTOM_TOKEN_PREFIX = "<custom_token_";
        private const string AUDIO_TAG = "<|audio|>";
        private const string EOT_TAG = "<|eot_id|>";
        private const int BUFFER_SIZE = 28; // Number of tokens to process at once (4 frames * 7 tokens per frame)
        /// <summary>
        /// Converts Orpheus TTS token IDs to SNAC audio codes.
        /// Automatically filters out invalid tokens (stop tokens, padding) and truncates to nearest multiple of 7.
        /// </summary>
        /// <param name="tokenIds">Token IDs from Orpheus TTS model (must be >= CODE_TOKEN_OFFSET)</param>
        /// <returns>Collection of OrtValue objects representing SNAC codes at 3 hierarchical levels</returns>
        public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(ReadOnlySpan<long> tokenIds)
        {
            // Filter and validate tokens with position-based offset removal
            // This is critical: following Orpheus Python implementation, we only keep tokens > 0 after offset removal
            // This naturally filters out stop tokens and padding that would produce extra speech
            var audioTokens = FilterAudioTokens(tokenIds);

            if (audioTokens.Length == 0)
            {
                throw new ArgumentException("No audio tokens found in input", nameof(tokenIds));
            }

            // Truncate to nearest multiple of 7 (following Orpheus Python implementation)
            int numFrames = audioTokens.Length / TOKENS_PER_FRAME;

            if (numFrames == 0)
            {
                throw new ArgumentException(
                    $"Not enough audio tokens to form a complete frame. Need at least {TOKENS_PER_FRAME}, got {audioTokens.Length}.",
                    nameof(tokenIds));
            }

            // Only use complete frames (truncate incomplete trailing tokens)
            int tokensToUse = numFrames * TOKENS_PER_FRAME;

            if (tokensToUse < audioTokens.Length)
            {
                Console.WriteLine($"Note: Truncating {audioTokens.Length - tokensToUse} incomplete trailing tokens (using {tokensToUse} of {audioTokens.Length} tokens)");
                audioTokens = audioTokens[..tokensToUse];
            }

            // Redistribute tokens into SNAC's 3-layer structure
            return RedistributeCodes(audioTokens, numFrames);
        }

        /// <summary>
        /// Converts Orpheus TTS token IDs to SNAC audio codes (array overload).
        /// </summary>
        public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(long[] tokenIds)
            => ConvertTokensToSnacCodes(tokenIds.AsSpan());

        /// <summary>
        /// Converts Orpheus TTS token IDs to SNAC audio codes (list overload).
        /// </summary>
        public static IReadOnlyCollection<OrtValue> ConvertTokensToSnacCodes(List<long> tokenIds)
            => ConvertTokensToSnacCodes(tokenIds.ToArray().AsSpan());

        /// <summary>
        /// Filters tokens to only include valid audio tokens.
        /// Following Orpheus Python implementation (decoder.py:87, 102-104):
        /// 1. Only process tokens >= CODE_TOKEN_OFFSET
        /// 2. Remove base offset (CODE_TOKEN_OFFSET)
        /// 3. Remove position-based codebook offset ((index % 7) * 4096)
        /// 4. Only include tokens > 0 after offset removal (this filters stop tokens and padding)
        /// </summary>
        private static long[] FilterAudioTokens(ReadOnlySpan<long> tokenIds)
        {
            var audioTokens = new List<long>(tokenIds.Length);
            int audioTokenIndex = 0; // Track position within audio token sequence

            foreach (var token in tokenIds)
            {
                if (token >= CODE_TOKEN_OFFSET)
                {
                    // Remove base offset (equivalent to Python: int(number_str) - 10)
                    // Note: In Orpheus tokenizer, CODE_TOKEN_OFFSET already includes the -10 adjustment
                    long codeValue = token - CODE_TOKEN_OFFSET;

                    // Remove position-based codebook offset (equivalent to Python: - ((index % 7) * 4096))
                    int positionOffset = audioTokenIndex % TOKENS_PER_FRAME * CODEBOOK_SIZE;
                    long finalValue = codeValue - positionOffset;

                    // Only include tokens > 0 (this is the critical filtering step!)
                    // Stop tokens, padding, and invalid tokens become <= 0 and are excluded
                    if (finalValue > 0)
                    {
                        audioTokens.Add(finalValue);
                    }

                    audioTokenIndex++;
                }
            }

            return audioTokens.ToArray();
        }

        /// <summary>
        /// Redistributes Orpheus tokens into SNAC's 3-layer hierarchical code structure.
        ///
        /// Token Layout (7 tokens per frame):
        /// - Token 0: Layer 0 (coarsest representation)
        /// - Token 1, 4: Layer 1 (middle representation)
        /// - Token 2, 3, 5, 6: Layer 2 (finest representation)
        ///
        /// Note: Position-based offsets have already been removed in FilterAudioTokens,
        /// so we just redistribute the cleaned values into the SNAC layer structure.
        /// </summary>
        private static IReadOnlyCollection<OrtValue> RedistributeCodes(long[] audioTokens, int numFrames)
        {
            // Prepare layer arrays
            var codes0 = new long[numFrames];           // Layer 0: 1 code per frame
            var codes1 = new long[numFrames * 2];       // Layer 1: 2 codes per frame
            var codes2 = new long[numFrames * 4];       // Layer 2: 4 codes per frame

            // Redistribute tokens into layers
            // Note: audioTokens have already had position-based offsets removed
            for (int frame = 0; frame < numFrames; frame++)
            {
                int baseIdx = frame * TOKENS_PER_FRAME;

                // Layer 0 (coarsest): token 0
                codes0[frame] = audioTokens[baseIdx + 0];

                // Layer 1 (middle): tokens 1 and 4
                codes1[frame * 2 + 0] = audioTokens[baseIdx + 1];
                codes1[frame * 2 + 1] = audioTokens[baseIdx + 4];

                // Layer 2 (finest): tokens 2, 3, 5, 6
                codes2[frame * 4 + 0] = audioTokens[baseIdx + 2];
                codes2[frame * 4 + 1] = audioTokens[baseIdx + 3];
                codes2[frame * 4 + 2] = audioTokens[baseIdx + 5];
                codes2[frame * 4 + 3] = audioTokens[baseIdx + 6];
            }

            // Create SNAC-compatible 2D tensors [batch_size, num_codes]
            // codes0: 1 code per frame -> [1, numFrames]
            // codes1: 2 codes per frame (interleaved) -> [1, numFrames * 2]
            // codes2: 4 codes per frame (interleaved) -> [1, numFrames * 4]
            var codes0Tensor = new DenseTensor<long>(new[] { 1, numFrames });
            var codes1Tensor = new DenseTensor<long>(new[] { 1, numFrames * 2 });
            var codes2Tensor = new DenseTensor<long>(new[] { 1, numFrames * 4 });

            // Copy data using spans for performance
            codes0.AsSpan().CopyTo(codes0Tensor.Buffer.Span);
            codes1.AsSpan().CopyTo(codes1Tensor.Buffer.Span);
            codes2.AsSpan().CopyTo(codes2Tensor.Buffer.Span);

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
        /// Validates that token IDs are within the expected range for Orpheus audio tokens.
        /// </summary>
        /// <param name="tokenIds">Token IDs to validate</param>
        /// <returns>True if all tokens are valid audio tokens</returns>
        public static bool ValidateTokens(ReadOnlySpan<long> tokenIds)
        {
            foreach (var token in tokenIds)
            {
                if (token >= CODE_TOKEN_OFFSET)
                {
                    // After offset removal, should be in range [0, 7*4096)
                    long codeValue = token - CODE_TOKEN_OFFSET;
                    if (codeValue < 0 || codeValue >= TOKENS_PER_FRAME * CODEBOOK_SIZE)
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
        public static (int totalTokens, int audioTokens, int frames) GetTokenStats(ReadOnlySpan<long> tokenIds)
        {
            int audioTokenCount = 0;

            foreach (var token in tokenIds)
            {
                if (token >= CODE_TOKEN_OFFSET)
                {
                    audioTokenCount++;
                }
            }

            int frames = audioTokenCount / TOKENS_PER_FRAME;

            return (tokenIds.Length, audioTokenCount, frames);
        }
    }
}
