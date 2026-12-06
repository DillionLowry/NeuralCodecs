using Microsoft.ML.OnnxRuntime;
using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Convert OuteTTS model tokens to DAC audio codes. OuteTTS uses c1 tokens 128256-129279 and c2
/// tokens 129281-130304 for the two DAC codebooks.
/// </summary>
internal static class OuteTTSTokenConverter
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
    /// Converts OuteTTS token IDs to DAC audio codes of shape [1, 2, frames]. The frames are the
    /// pairs that <see cref="PairCodes"/> finds.
    /// </summary>
    /// <param name="tokenIds">Token IDs from OuteTTS model</param>
    /// <returns>Collection holding one OrtValue with the c1 codes followed by the c2 codes</returns>
    /// <exception cref="ArgumentException">The tokens hold no complete frame.</exception>
    public static ReadOnlyCollection<OrtValue> ConvertTokensToDacCodes(ReadOnlySpan<long> tokenIds)
    {
        if (tokenIds.IsEmpty)
        {
            throw new ArgumentException("No tokens provided", nameof(tokenIds));
        }

        var (c1, c2) = PairCodes(tokenIds);

        if (c1.Length == 0)
        {
            throw new ArgumentException("No pair of c1 and c2 audio tokens found in input", nameof(tokenIds));
        }

        return ConvertSeparatedCodebooksToDacCodes(c1, c2);
    }

    /// <summary>
    /// Collects the audio frames of a token sequence. A frame is a c1 token directly followed by a
    /// c2 token. A c1 or c2 token without its partner is skipped with a trace warning, so one bad
    /// token cannot shift the pairing of later frames.
    /// </summary>
    /// <returns>The c1 and c2 codes from 0 to 1023, one of each per frame.</returns>
    public static (int[] C1, int[] C2) PairCodes(ReadOnlySpan<long> tokenIds)
    {
        var c1 = new List<int>(tokenIds.Length / NUM_CODEBOOKS);
        var c2 = new List<int>(tokenIds.Length / NUM_CODEBOOKS);
        int pending = -1;
        int skipped = 0;

        foreach (var token in tokenIds)
        {
            if (token >= C2_TOKEN_START && token <= C2_TOKEN_END)
            {
                if (pending < 0)
                {
                    skipped++;
                    continue;
                }

                c1.Add(pending);
                c2.Add((int)(token - C2_TOKEN_START));
                pending = -1;
                continue;
            }

            if (pending >= 0)
                skipped++;
            pending = token >= C1_TOKEN_START && token <= C1_TOKEN_END ? (int)(token - C1_TOKEN_START) : -1;
        }

        if (pending >= 0)
            skipped++;
        if (skipped > 0)
            Trace.TraceWarning($"OuteTTS: skipped {skipped} audio tokens without a c1/c2 partner.");

        return ([.. c1], [.. c2]);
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

        return new ReadOnlyCollection<OrtValue>([ortValue]);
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
        {
            throw new ArgumentException(
                $"Expected {expectedSize} elements for shape [{batchSize}, {numCodebooks}, {timeSteps}], got {dacCodes.Length}");
        }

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

        return new ReadOnlyCollection<OrtValue>([ortValue]);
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

        // Row-major [1, 2, timeSteps]: every c1 code, then every c2 code.
        var c1Dest = dest[..timeSteps];
        var c2Dest = dest[timeSteps..];
        for (int t = 0; t < timeSteps; t++)
        {
            c1Dest[t] = c1Codes[t];
            c2Dest[t] = c2Codes[t];
        }

        var ortValue = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance,
            longArray.AsMemory(),
            [1, NUM_CODEBOOKS, timeSteps]
        );

        return new ReadOnlyCollection<OrtValue>([ortValue]);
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
    /// Gets total tokens, audio tokens, and time steps (complete c1/c2 frames) for a token
    /// sequence.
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

        int timeSteps = PairCodes(tokenIds).C1.Length;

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