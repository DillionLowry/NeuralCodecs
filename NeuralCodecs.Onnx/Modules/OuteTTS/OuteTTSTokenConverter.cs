using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Buffers;
using System.Collections.ObjectModel;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Modules.OuteTTS
{
    /// <summary>
    /// Converts OuteTTS model tokens to DAC audio codes.
    /// OuteTTS is a Llama-backboned TTS model that generates audio tokens for DAC with two codebooks (c1 and c2).
    /// Based on the DAC speech model from ibm-research/DAC.speech.v1.0.
    /// Token ranges: c1 tokens (128256-129279), c2 tokens (129280-130303)
    /// </summary>
    public static class OuteTTSTokenConverter
    {
        /// <summary>
        /// Start of c1 codebook tokens (codebook 1).
        /// </summary>
        public const int C1_TOKEN_START = 128256;

        /// <summary>
        /// End of c1 codebook tokens (codebook 1).
        /// </summary>
        public const int C1_TOKEN_END = 129279;

        /// <summary>
        /// Start of c2 codebook tokens (codebook 2).
        /// Note: There is a gap at 129280 (no token), c2 starts at 129281.
        /// </summary>
        public const int C2_TOKEN_START = 129281;

        /// <summary>
        /// End of c2 codebook tokens (codebook 2).
        /// </summary>
        public const int C2_TOKEN_END = 130304;

        /// <summary>
        /// Number of DAC codebooks used by OuteTTS (c1 and c2).
        /// </summary>
        private const int NUM_CODEBOOKS = 2;

        /// <summary>
        /// DAC codebook size (1024 codes per codebook based on DAC Speech configuration).
        /// </summary>
        private const int CODEBOOK_SIZE = 1024;

        /// <summary>
        /// Total number of possible audio tokens per time step (2 codebooks * 1024 codes).
        /// </summary>
        private const int TOKENS_PER_TIMESTEP = NUM_CODEBOOKS;

        /// <summary>
        /// Converts OuteTTS token IDs to DAC audio codes.
        /// Automatically filters out non-audio tokens and converts to DAC's dual-codebook format.
        /// Span-based version for zero-copy operation.
        /// </summary>
        /// <param name="tokenIds">Token IDs from OuteTTS model</param>
        /// <returns>Collection of OrtValue objects representing DAC codes for c1 and c2 codebooks</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static ReadOnlyCollection<OrtValue> ConvertTokensToDacCodes(ReadOnlySpan<long> tokenIds)
        {
            if (tokenIds.IsEmpty)
            {
                throw new ArgumentException("No tokens provided", nameof(tokenIds));
            }

            // Filter and convert audio tokens directly to DAC codes
            var audioTokens = FilterAudioTokensToMemory(tokenIds);

            if (audioTokens.Length == 0)
            {
                throw new ArgumentException("No valid audio tokens found in input", nameof(tokenIds));
            }

            // Convert to DAC codes - OuteTTS generates tokens for 2 codebooks
            return ConvertToDacCodes(audioTokens.Span);
        }

        /// <summary>
        /// Converts OuteTTS token IDs to DAC audio codes (array overload).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ReadOnlyCollection<OrtValue> ConvertTokensToDacCodes(long[] tokenIds)
            => ConvertTokensToDacCodes(tokenIds.AsSpan());

        /// <summary>
        /// Converts OuteTTS token IDs to DAC audio codes (list overload).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ReadOnlyCollection<OrtValue> ConvertTokensToDacCodes(List<long> tokenIds)
        {
            var span = CollectionsMarshal.AsSpan(tokenIds);
            return ConvertTokensToDacCodes(span);
        }

        /// <summary>
        /// Converts an int array of DAC codes to OrtValue collection.
        /// Used for batch processing where codes are extracted from text.
        /// </summary>
        /// <param name="dacCodesArray">DAC codes as int array [batch, num_codebooks, time_steps]</param>
        /// <returns>Collection of OrtValue objects</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static ReadOnlyCollection<OrtValue> ConvertIntArrayToDacCodes(int[,,] dacCodesArray)
        {
            ArgumentNullException.ThrowIfNull(dacCodesArray);

            var batchSize = dacCodesArray.GetLength(0);
            var numCodebooks = dacCodesArray.GetLength(1);
            var timeSteps = dacCodesArray.GetLength(2);

            if (batchSize != 1 || numCodebooks != NUM_CODEBOOKS)
                throw new ArgumentException($"Expected shape [1, {NUM_CODEBOOKS}, *], got [{batchSize}, {numCodebooks}, {timeSteps}]");

            // Calculate total size for flat conversion
            var totalSize = batchSize * numCodebooks * timeSteps;
            var longArray = new long[totalSize];
            
            // IMPORTANT: Multi-dimensional arrays in C# are NOT contiguous in memory!
            // We must use explicit indexing to properly flatten the array.
            // Memory layout for [1, 2, timeSteps]: [c1_0, c1_1, ..., c1_N, c2_0, c2_1, ..., c2_N]
            
            int flatIndex = 0;
            for (int b = 0; b < batchSize; b++)
            {
                for (int c = 0; c < numCodebooks; c++)
                {
                    for (int t = 0; t < timeSteps; t++)
                    {
                        longArray[flatIndex++] = dacCodesArray[b, c, t];
                    }
                }
            }

            // Create OrtValue directly from the flat array
            var ortValue = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                longArray.AsMemory(),
                [batchSize, numCodebooks, timeSteps]
            );

            return new ReadOnlyCollection<OrtValue>(new[] { ortValue });
        }

        /// <summary>
        /// Converts an int array of DAC codes to OrtValue collection using ReadOnlySpan.
        /// Most efficient version for when data is already in a flat format.
        /// </summary>
        /// <param name="dacCodes">DAC codes as flat ReadOnlySpan of ints</param>
        /// <param name="batchSize">Batch dimension size (typically 1)</param>
        /// <param name="numCodebooks">Number of codebooks (must be 2 for OuteTTS)</param>
        /// <param name="timeSteps">Number of time steps</param>
        /// <returns>Collection of OrtValue objects</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static ReadOnlyCollection<OrtValue> ConvertIntSpanToDacCodes(
            ReadOnlySpan<int> dacCodes, 
            int batchSize = 1, 
            int numCodebooks = NUM_CODEBOOKS, 
            int timeSteps = -1)
        {
            if (numCodebooks != NUM_CODEBOOKS)
                throw new ArgumentException($"Expected {NUM_CODEBOOKS} codebooks, got {numCodebooks}", nameof(numCodebooks));

            // Infer timeSteps if not provided
            if (timeSteps == -1)
            {
                timeSteps = dacCodes.Length / (batchSize * numCodebooks);
            }

            var expectedSize = batchSize * numCodebooks * timeSteps;
            if (dacCodes.Length != expectedSize)
                throw new ArgumentException(
                    $"Expected {expectedSize} elements for shape [{batchSize}, {numCodebooks}, {timeSteps}], got {dacCodes.Length}");

            // Allocate exact size for long array
            var longArray = new long[dacCodes.Length];
            var dest = longArray.AsSpan();
            
            // Direct conversion using span
            for (int i = 0; i < dacCodes.Length; i++)
            {
                dest[i] = dacCodes[i];
            }

            // Create OrtValue
            var ortValue = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                longArray.AsMemory(),
                [batchSize, numCodebooks, timeSteps]
            );

            return new ReadOnlyCollection<OrtValue>(new[] { ortValue });
        }

        /// <summary>
        /// Converts separate int arrays for each codebook to OrtValue collection.
        /// Most efficient when codebooks are already separated.
        /// </summary>
        /// <param name="c1Codes">Codebook 1 codes (size: timeSteps)</param>
        /// <param name="c2Codes">Codebook 2 codes (size: timeSteps)</param>
        /// <returns>Collection of OrtValue objects</returns>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static ReadOnlyCollection<OrtValue> ConvertSeparatedCodebooksToDacCodes(
            ReadOnlySpan<int> c1Codes,
            ReadOnlySpan<int> c2Codes)
        {
            if (c1Codes.Length != c2Codes.Length)
                throw new ArgumentException("Codebook arrays must have the same length");

            var timeSteps = c1Codes.Length;
            var totalSize = NUM_CODEBOOKS * timeSteps;
            var longArray = new long[totalSize];
            var dest = longArray.AsSpan();

            // Interleave codebooks directly into long array
            // Pattern: [c1[0], c2[0], c1[1], c2[1], ...]
            int writeIdx = 0;
            for (int t = 0; t < timeSteps; t++)
            {
                dest[writeIdx++] = c1Codes[t];
                dest[writeIdx++] = c2Codes[t];
            }

            // Reshape to [1, 2, timeSteps] for DAC decoder
            var ortValue = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                longArray.AsMemory(),
                [1, NUM_CODEBOOKS, timeSteps]
            );

            return new ReadOnlyCollection<OrtValue>(new[] { ortValue });
        }

        /// <summary>
        /// Filters tokens to only include valid audio tokens from OuteTTS.
        /// Audio tokens are c1 tokens (128256-129279) and c2 tokens (129280-130303).
        /// Converts them directly to DAC code values (0-1023 for each codebook).
        /// Returns ReadOnlyMemory for efficient span-based processing.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static ReadOnlyMemory<long> FilterAudioTokensToMemory(ReadOnlySpan<long> tokenIds)
        {
            if (tokenIds.IsEmpty)
                return ReadOnlyMemory<long>.Empty;

            // Count valid audio tokens first
            int audioTokenCount = 0;
            foreach (var token in tokenIds)
            {
                if ((token >= C1_TOKEN_START && token <= C1_TOKEN_END) ||
                    (token >= C2_TOKEN_START && token <= C2_TOKEN_END))
                {
                    audioTokenCount++;
                }
            }

            if (audioTokenCount == 0)
            {
                return ReadOnlyMemory<long>.Empty;
            }

            // Allocate exact size needed
            var audioTokens = new long[audioTokenCount];
            int writeIndex = 0;

            // Extract and convert audio tokens
            foreach (var token in tokenIds)
            {
                long codeValue = -1;
                
                // Check if it's a c1 token
                if (token >= C1_TOKEN_START && token <= C1_TOKEN_END)
                {
                    codeValue = token - C1_TOKEN_START;
                }
                // Check if it's a c2 token
                else if (token >= C2_TOKEN_START && token <= C2_TOKEN_END)
                {
                    codeValue = token - C2_TOKEN_START;
                }
                
                // If valid DAC token, add the code value
                if (codeValue >= 0 && codeValue < CODEBOOK_SIZE)
                {
                    audioTokens[writeIndex++] = codeValue;
                }
            }

            return audioTokens.AsMemory(0, writeIndex);
        }

        /// <summary>
        /// Converts filtered audio tokens to DAC's dual-codebook format.
        /// OuteTTS generates tokens sequentially for c1 and c2 codebooks.
        /// This method redistributes them into separate codebook tensors.
        /// Span-based version for maximum efficiency.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private static ReadOnlyCollection<OrtValue> ConvertToDacCodes(ReadOnlySpan<long> audioTokens)
        {
            // Calculate the number of time steps
            // OuteTTS generates tokens in pairs (c1, c2) for each time step
            int numTimeSteps = audioTokens.Length / NUM_CODEBOOKS;

            if (numTimeSteps == 0)
            {
                throw new ArgumentException("Not enough audio tokens for DAC decoding", nameof(audioTokens));
            }

            // Only use complete pairs (truncate incomplete trailing tokens)
            int tokensToUse = numTimeSteps * NUM_CODEBOOKS;
            if (tokensToUse < audioTokens.Length)
            {
                audioTokens = audioTokens.Slice(0, tokensToUse);
            }

            // Create a 3D tensor with shape [batch_size, num_codebooks, num_frames]
            // This matches the expected input shape for DAC decoder: [1, 2, numTimeSteps]
            var codesTensor = new DenseTensor<long>([1, NUM_CODEBOOKS, numTimeSteps]);

            // Redistribute tokens into codebooks using optimized loop
            // OuteTTS pattern: [c1_0, c2_0, c1_1, c2_1, ...] -> [batch, codebook, frame] tensor
            for (int timeStep = 0; timeStep < numTimeSteps; timeStep++)
            {
                int baseIdx = timeStep * NUM_CODEBOOKS;
                
                // Fill tensor: [0, 0, timeStep] = c1, [0, 1, timeStep] = c2
                codesTensor[0, 0, timeStep] = audioTokens[baseIdx + 0]; // c1
                codesTensor[0, 1, timeStep] = audioTokens[baseIdx + 1]; // c2
            }

            // Create OrtValue for DAC decoder with 3D shape
            var ortValue = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                codesTensor.Buffer,
                [1, NUM_CODEBOOKS, numTimeSteps]);

            // Return single 3D tensor as expected by DAC decoder
            return new ReadOnlyCollection<OrtValue>(new[] { ortValue });
        }

        /// <summary>
        /// Validates that token IDs are within the expected range for OuteTTS audio tokens.
        /// Optimized version with early exit.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static bool ValidateTokens(ReadOnlySpan<long> tokenIds)
        {
            foreach (var token in tokenIds)
            {
                // Check if it's a DAC audio token
                if ((token >= C1_TOKEN_START && token <= C1_TOKEN_END) ||
                    (token >= C2_TOKEN_START && token <= C2_TOKEN_END))
                {
                    // Token is valid, continue
                    continue;
                }
                else if (token >= C1_TOKEN_START)
                {
                    // Token is in the DAC range but invalid
                    return false;
                }
            }
            return true;
        }

        /// <summary>
        /// Gets statistics about OuteTTS tokens for debugging.
        /// Pure span-based implementation.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static (int totalTokens, int audioTokens, int timeSteps) GetTokenStats(ReadOnlySpan<long> tokenIds)
        {
            int audioTokenCount = 0;

            foreach (var token in tokenIds)
            {
                // Count DAC audio tokens (c1 and c2)
                if ((token >= C1_TOKEN_START && token <= C1_TOKEN_END) ||
                    (token >= C2_TOKEN_START && token <= C2_TOKEN_END))
                {
                    audioTokenCount++;
                }
            }

            int timeSteps = audioTokenCount / NUM_CODEBOOKS;

            return (tokenIds.Length, audioTokenCount, timeSteps);
        }

        /// <summary>
        /// Extracts only audio tokens from a sequence of tokens.
        /// Audio tokens are c1 tokens (128256-129279) and c2 tokens (129280-130303).
        /// Returns ReadOnlyMemory for efficient downstream processing without copies.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static ReadOnlyMemory<long> ExtractAudioTokens(ReadOnlySpan<long> allTokens)
        {
            if (allTokens.IsEmpty)
                return ReadOnlyMemory<long>.Empty;

            // Count audio tokens first
            int audioTokenCount = 0;
            foreach (var token in allTokens)
            {
                if ((token >= C1_TOKEN_START && token <= C1_TOKEN_END) ||
                    (token >= C2_TOKEN_START && token <= C2_TOKEN_END))
                {
                    audioTokenCount++;
                }
            }

            if (audioTokenCount == 0)
                return ReadOnlyMemory<long>.Empty;

            // Allocate exact size needed
            var audioTokens = new long[audioTokenCount];
            int writeIndex = 0;

            // Extract audio tokens
            foreach (var token in allTokens)
            {
                if ((token >= C1_TOKEN_START && token <= C1_TOKEN_END) ||
                    (token >= C2_TOKEN_START && token <= C2_TOKEN_END))
                {
                    audioTokens[writeIndex++] = token;
                }
            }

            return audioTokens;
        }

        /// <summary>
        /// Extracts only audio tokens from a sequence of tokens (array overload).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ReadOnlyMemory<long> ExtractAudioTokens(long[] allTokens)
        {
            return ExtractAudioTokens(allTokens.AsSpan());
        }

        /// <summary>
        /// Extracts only audio tokens from a sequence of tokens (list overload).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static ReadOnlyMemory<long> ExtractAudioTokens(List<long> allTokens)
        {
            var span = CollectionsMarshal.AsSpan(allTokens);
            return ExtractAudioTokens(span);
        }

        /// <summary>
        /// Gets information about the DAC configuration used by OuteTTS.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static (int numCodebooks, int codebookSize, int c1Start, int c2Start) GetDacInfo()
        {
            return (NUM_CODEBOOKS, CODEBOOK_SIZE, C1_TOKEN_START, C2_TOKEN_START);
        }
    }
}