using Microsoft.ML.OnnxRuntime;
using System.Collections.ObjectModel;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models.OuteTTS;

/// <summary>
/// Convert OuteTTS model tokens to DAC audio codes. OuteTTS uses c1 tokens 128256-129279 and c2
/// tokens 129281-130304 for the two DAC codebooks.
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
    /// Token 129280 is unused, so c2 starts at 129281.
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
    /// Converts OuteTTS token IDs to DAC audio codes. Automatically filters out non-audio tokens
    /// and converts to DAC's dual-codebook format.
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

        var audioTokens = FilterAudioTokensToMemory(tokenIds);

        if (audioTokens.Length == 0)
        {
            throw new ArgumentException("No valid audio tokens found in input", nameof(tokenIds));
        }

        return ConvertToDacCodes(audioTokens.Span);
    }

    /// <inheritdoc cref="ConvertTokensToDacCodes(ReadOnlySpan{long})"/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ReadOnlyCollection<OrtValue> ConvertTokensToDacCodes(long[] tokenIds)
        => ConvertTokensToDacCodes(tokenIds.AsSpan());


    /// <inheritdoc cref="ConvertTokensToDacCodes(ReadOnlySpan{long})"/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ReadOnlyCollection<OrtValue> ConvertTokensToDacCodes(List<long> tokenIds)
    {
        var span = CollectionsMarshal.AsSpan(tokenIds);
        return ConvertTokensToDacCodes(span);
    }

    /// <summary>
    /// Converts an int array of DAC codes to OrtValue collection. Used for batch processing where
    /// codes are extracted from text.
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

        var totalSize = batchSize * numCodebooks * timeSteps;
        var longArray = new long[totalSize];

        // Flatten [batch, codebook, timeStep] as c1 values followed by c2 values.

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

        var ortValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance,
            longArray.AsMemory(),
            [batchSize, numCodebooks, timeSteps]
        );

        return new ReadOnlyCollection<OrtValue>(new[] { ortValue });
    }

    /// <summary>
    /// Converts a flat span of DAC codes to an OrtValue collection.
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

        if (timeSteps == -1)
        {
            timeSteps = dacCodes.Length / (batchSize * numCodebooks);
        }

        var expectedSize = batchSize * numCodebooks * timeSteps;
        if (dacCodes.Length != expectedSize)
            throw new ArgumentException(
                $"Expected {expectedSize} elements for shape [{batchSize}, {numCodebooks}, {timeSteps}], got {dacCodes.Length}");

        var longArray = new long[dacCodes.Length];
        var dest = longArray.AsSpan();

        for (int i = 0; i < dacCodes.Length; i++)
        {
            dest[i] = dacCodes[i];
        }

        var ortValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance,
            longArray.AsMemory(),
            [batchSize, numCodebooks, timeSteps]
        );

        return new ReadOnlyCollection<OrtValue>(new[] { ortValue });
    }

    /// <summary>
    /// Converts separate arrays for two codebooks to an OrtValue collection.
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
    /// Filters c1 tokens 128256-129279 and c2 tokens 129281-130304, then converts them to DAC
    /// code values from 0 to 1023.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static ReadOnlyMemory<long> FilterAudioTokensToMemory(ReadOnlySpan<long> tokenIds)
    {
        if (tokenIds.IsEmpty)
            return ReadOnlyMemory<long>.Empty;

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

        var audioTokens = new long[audioTokenCount];
        int writeIndex = 0;

        foreach (var token in tokenIds)
        {
            long codeValue = -1;

            if (token >= C1_TOKEN_START && token <= C1_TOKEN_END)
            {
                codeValue = token - C1_TOKEN_START;
            }
            else if (token >= C2_TOKEN_START && token <= C2_TOKEN_END)
            {
                codeValue = token - C2_TOKEN_START;
            }

            if (codeValue >= 0 && codeValue < CODEBOOK_SIZE)
            {
                audioTokens[writeIndex++] = codeValue;
            }
        }

        return audioTokens.AsMemory(0, writeIndex);
    }

    /// <summary>
    /// Converts filtered audio tokens to DAC's dual-codebook format.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static ReadOnlyCollection<OrtValue> ConvertToDacCodes(ReadOnlySpan<long> audioTokens)
    {
        int numTimeSteps = audioTokens.Length / NUM_CODEBOOKS;

        if (numTimeSteps == 0)
        {
            throw new ArgumentException("Not enough audio tokens for DAC decoding", nameof(audioTokens));
        }

        // truncate incomplete trailing tokens
        int tokensToUse = numTimeSteps * NUM_CODEBOOKS;
        if (tokensToUse < audioTokens.Length)
        {
            audioTokens = audioTokens[..tokensToUse];
        }

        // expected input shape for DAC decoder: [1, 2, numTimeSteps]
        var codes = new long[NUM_CODEBOOKS * numTimeSteps];

        // [c1_0, c2_0, c1_1, c2_1, ...] -> [batch, codebook, frame] tensor
        for (int timeStep = 0; timeStep < numTimeSteps; timeStep++)
        {
            int baseIdx = timeStep * NUM_CODEBOOKS;

            codes[timeStep] = audioTokens[baseIdx];
            codes[numTimeSteps + timeStep] = audioTokens[baseIdx + 1];
        }
        var ortValue = OrtValue.CreateTensorValueFromMemory(codes, [1, NUM_CODEBOOKS, numTimeSteps]);
        return new ReadOnlyCollection<OrtValue>(new[] { ortValue });
    }

    /// <summary>
    /// Validates token IDs are within the OuteTTS audio token ranges.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static bool ValidateTokens(ReadOnlySpan<long> tokenIds)
    {
        foreach (var token in tokenIds)
        {
            if ((token >= C1_TOKEN_START && token <= C1_TOKEN_END) ||
                (token >= C2_TOKEN_START && token <= C2_TOKEN_END))
            {
                continue;
            }
            else if (token >= C1_TOKEN_START)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>
    /// Gets total tokens, audio tokens, and time steps for a token sequence.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static (int totalTokens, int audioTokens, int timeSteps) GetTokenStats(ReadOnlySpan<long> tokenIds)
    {
        int audioTokenCount = 0;

        foreach (var token in tokenIds)
        {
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
    /// Extracts c1 tokens 128256-129279 and c2 tokens 129281-130304 from a token sequence.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static ReadOnlyMemory<long> ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        if (allTokens.IsEmpty)
            return ReadOnlyMemory<long>.Empty;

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

        var audioTokens = new long[audioTokenCount];
        int writeIndex = 0;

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

    ///<inheritdoc cref="ExtractAudioTokens(ReadOnlySpan{long})"/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ReadOnlyMemory<long> ExtractAudioTokens(long[] allTokens)
    {
        return ExtractAudioTokens(allTokens.AsSpan());
    }

    ///<inheritdoc cref="ExtractAudioTokens(ReadOnlySpan{long})"/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ReadOnlyMemory<long> ExtractAudioTokens(List<long> allTokens)
    {
        var span = CollectionsMarshal.AsSpan(allTokens);
        return ExtractAudioTokens(span);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static (int numCodebooks, int codebookSize, int c1Start, int c2Start) GetDacInfo()
    {
        return (NUM_CODEBOOKS, CODEBOOK_SIZE, C1_TOKEN_START, C2_TOKEN_START);
    }
}