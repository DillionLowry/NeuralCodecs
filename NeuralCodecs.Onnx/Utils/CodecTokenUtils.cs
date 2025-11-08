using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Specialized utilities for neural audio codec token manipulation.
/// Handles packing/unpacking, quantization, validation, and codec-specific operations.
/// </summary>
public static class CodecTokenUtils
{
    /// <summary>
    /// Packs two codebook tokens into a single long for DAC-style codecs (2 codebooks).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long PackDacTokens(int codebook0, int codebook1)
    {
        return ((long)codebook0 << 32) | (uint)codebook1;
    }

    /// <summary>
    /// Unpacks DAC tokens from a packed long value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static (int codebook0, int codebook1) UnpackDacTokens(long packedToken)
    {
        int codebook0 = (int)(packedToken >> 32);
        int codebook1 = (int)(packedToken & 0xFFFFFFFF);
        return (codebook0, codebook1);
    }

    /// <summary>
    /// Packs multiple codebook tokens into a long array.
    /// For codecs with &gt; 2 codebooks, stores them sequentially.
    /// </summary>
    public static long[] PackCodebookTokens(int[][] codebooks)
    {
        if (codebooks == null || codebooks.Length == 0)
            throw new ArgumentNullException(nameof(codebooks));

        int numCodebooks = codebooks.Length;
        int numFrames = codebooks[0].Length;

        // Validate all codebooks have same length
        for (int i = 1; i < numCodebooks; i++)
        {
            if (codebooks[i].Length != numFrames)
                throw new ArgumentException("All codebooks must have the same length");
        }

        var packed = new long[numFrames * numCodebooks];
        int idx = 0;

        for (int frame = 0; frame < numFrames; frame++)
        {
            for (int cb = 0; cb < numCodebooks; cb++)
            {
                packed[idx++] = codebooks[cb][frame];
            }
        }

        return packed;
    }

    /// <summary>
    /// Unpacks codebook tokens from a flat long array.
    /// </summary>
    public static int[][] UnpackCodebookTokens(long[] packed, int numCodebooks)
    {
        if (packed == null || packed.Length == 0)
            throw new ArgumentNullException(nameof(packed));

        if (packed.Length % numCodebooks != 0)
            throw new ArgumentException("Packed array length must be divisible by number of codebooks");

        int numFrames = packed.Length / numCodebooks;
        var codebooks = new int[numCodebooks][];

        for (int i = 0; i < numCodebooks; i++)
        {
            codebooks[i] = new int[numFrames];
        }

        int idx = 0;
        for (int frame = 0; frame < numFrames; frame++)
        {
            for (int cb = 0; cb < numCodebooks; cb++)
            {
                codebooks[cb][frame] = (int)packed[idx++];
            }
        }

        return codebooks;
    }

    /// <summary>
    /// Interleaves hierarchical codec tokens (SNAC-style: 3 levels with different rates).
    /// </summary>
    /// <param name="level0">Coarsest level tokens</param>
    /// <param name="level1">Medium level tokens (2x rate of level0)</param>
    /// <param name="level2">Finest level tokens (4x rate of level0)</param>
    public static long[] InterleaveHierarchicalTokens(
        ReadOnlySpan<long> level0,
        ReadOnlySpan<long> level1,
        ReadOnlySpan<long> level2)
    {
        // SNAC structure: level0 at 1x, level1 at 2x, level2 at 4x
        // Expected: level1.Length = level0.Length * 2, level2.Length = level0.Length * 4
        
        int baseLength = level0.Length;
        var interleaved = new long[baseLength + level1.Length + level2.Length];
        int idx = 0;

        for (int i = 0; i < baseLength; i++)
        {
            // Add level0 token
            interleaved[idx++] = level0[i];

            // Add 2 level1 tokens
            if (i * 2 < level1.Length)
                interleaved[idx++] = level1[i * 2];
            if (i * 2 + 1 < level1.Length)
                interleaved[idx++] = level1[i * 2 + 1];

            // Add 4 level2 tokens
            for (int j = 0; j < 4 && i * 4 + j < level2.Length; j++)
            {
                interleaved[idx++] = level2[i * 4 + j];
            }
        }

        return interleaved;
    }

    /// <summary>
    /// Deinterleaves hierarchical codec tokens back to separate levels.
    /// </summary>
    public static (long[] level0, long[] level1, long[] level2) DeinterleaveHierarchicalTokens(
        ReadOnlySpan<long> interleaved,
        int numLevel0Frames)
    {
        var level0 = new long[numLevel0Frames];
        var level1 = new long[numLevel0Frames * 2];
        var level2 = new long[numLevel0Frames * 4];

        int idx = 0;
        for (int i = 0; i < numLevel0Frames; i++)
        {
            // Extract level0 token
            if (idx < interleaved.Length)
                level0[i] = interleaved[idx++];

            // Extract 2 level1 tokens
            for (int j = 0; j < 2 && idx < interleaved.Length; j++)
            {
                level1[i * 2 + j] = interleaved[idx++];
            }

            // Extract 4 level2 tokens
            for (int j = 0; j < 4 && idx < interleaved.Length; j++)
            {
                level2[i * 4 + j] = interleaved[idx++];
            }
        }

        return (level0, level1, level2);
    }

    /// <summary>
    /// Validates codec tokens are within valid range.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool ValidateTokenRange(ReadOnlySpan<long> tokens, long minValue, long maxValue)
    {
        for (int i = 0; i < tokens.Length; i++)
        {
            if (tokens[i] < minValue || tokens[i] > maxValue)
                return false;
        }
        return true;
    }

    /// <summary>
    /// Repairs out-of-range tokens by clamping to valid range.
    /// </summary>
    public static void RepairTokens(Span<long> tokens, long minValue, long maxValue)
    {
        for (int i = 0; i < tokens.Length; i++)
        {
            if (tokens[i] < minValue)
                tokens[i] = minValue;
            else if (tokens[i] > maxValue)
                tokens[i] = maxValue;
        }
    }

    /// <summary>
    /// Pads codec tokens to align with frame boundaries (NeMoNano-style).
    /// </summary>
    /// <param name="tokens">Token sequence</param>
    /// <param name="samplesPerFrame">Number of audio samples per frame</param>
    /// <param name="sampleRate">Audio sample rate</param>
    /// <param name="padValue">Value to use for padding</param>
    /// <returns>Padded tokens and number of original frames</returns>
    public static (long[] padded, int originalFrames) PadToFrameBoundary(
        ReadOnlySpan<long> tokens,
        int samplesPerFrame,
        int sampleRate = 22050,
        long padValue = 0)
    {
        // Calculate required frames
        int originalFrames = tokens.Length;
        int targetFrames = ((originalFrames * samplesPerFrame + samplesPerFrame - 1) / samplesPerFrame);

        if (targetFrames == originalFrames)
        {
            return (tokens.ToArray(), originalFrames);
        }

        var padded = new long[targetFrames];
        tokens.CopyTo(padded);

        // Fill remaining with pad value
        padded.AsSpan(originalFrames).Fill(padValue);

        return (padded, originalFrames);
    }

    /// <summary>
    /// Removes padding from codec tokens.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long[] RemovePadding(ReadOnlySpan<long> tokens, int originalLength)
    {
        return tokens.Slice(0, Math.Min(originalLength, tokens.Length)).ToArray();
    }

    /// <summary>
    /// Finite Scalar Quantization (FSQ) encoder for NeMo-style codecs.
    /// Maps continuous values to discrete levels.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int QuantizeFSQ(float value, int numLevels)
    {
        // Clamp to [-1, 1]
        value = Math.Clamp(value, -1.0f, 1.0f);

        // Map to [0, numLevels-1]
        float normalized = (value + 1.0f) * 0.5f; // [0, 1]
        int quantized = (int)(normalized * (numLevels - 1));

        return Math.Clamp(quantized, 0, numLevels - 1);
    }

    /// <summary>
    /// FSQ decoder - maps discrete levels back to continuous values.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DequantizeFSQ(int quantized, int numLevels)
    {
        // Map [0, numLevels-1] to [-1, 1]
        float normalized = quantized / (float)(numLevels - 1); // [0, 1]
        return normalized * 2.0f - 1.0f; // [-1, 1]
    }

    /// <summary>
    /// Batch FSQ quantization using SIMD when possible.
    /// </summary>
    public static void QuantizeFSQBatch(ReadOnlySpan<float> values, Span<int> quantized, int numLevels)
    {
        if (values.Length != quantized.Length)
            throw new ArgumentException("Input and output spans must have same length");

        for (int i = 0; i < values.Length; i++)
        {
            quantized[i] = QuantizeFSQ(values[i], numLevels);
        }
    }

    /// <summary>
    /// Batch FSQ dequantization.
    /// </summary>
    public static void DequantizeFSQBatch(ReadOnlySpan<int> quantized, Span<float> values, int numLevels)
    {
        if (values.Length != quantized.Length)
            throw new ArgumentException("Input and output spans must have same length");

        for (int i = 0; i < quantized.Length; i++)
        {
            values[i] = DequantizeFSQ(quantized[i], numLevels);
        }
    }

    /// <summary>
    /// Calculates token sequence statistics.
    /// </summary>
    public struct TokenStats
    {
        public long MinValue;
        public long MaxValue;
        public double Mean;
        public double Variance;
        public int NumUniqueTokens;
        public float CompressionRatio; // Original samples / tokens

        public override string ToString()
        {
            return $"Range: [{MinValue}, {MaxValue}], Mean: {Mean:F2}, " +
                   $"Unique: {NumUniqueTokens}, Compression: {CompressionRatio:F2}x";
        }
    }

    /// <summary>
    /// Computes comprehensive statistics for codec tokens.
    /// </summary>
    public static TokenStats CalculateTokenStats(
        ReadOnlySpan<long> tokens,
        int originalSamples = 0)
    {
        if (tokens.IsEmpty)
            return default;

        var stats = new TokenStats
        {
            MinValue = long.MaxValue,
            MaxValue = long.MinValue
        };

        long sum = 0;
        var uniqueTokens = new HashSet<long>();

        // First pass: min, max, sum, unique
        for (int i = 0; i < tokens.Length; i++)
        {
            var token = tokens[i];
            sum += token;

            if (token < stats.MinValue) stats.MinValue = token;
            if (token > stats.MaxValue) stats.MaxValue = token;

            uniqueTokens.Add(token);
        }

        stats.Mean = (double)sum / tokens.Length;
        stats.NumUniqueTokens = uniqueTokens.Count;

        // Second pass: variance
        double sumSquaredDiff = 0;
        for (int i = 0; i < tokens.Length; i++)
        {
            double diff = tokens[i] - stats.Mean;
            sumSquaredDiff += diff * diff;
        }
        stats.Variance = sumSquaredDiff / tokens.Length;

        // Compression ratio
        if (originalSamples > 0)
        {
            stats.CompressionRatio = (float)originalSamples / tokens.Length;
        }

        return stats;
    }

    /// <summary>
    /// Converts codec tokens tensor to OrtValue for efficient ONNX inference.
    /// </summary>
    public static OrtValue TokensToOrtValue(long[,] tokens)
    {
        int dim0 = tokens.GetLength(0);
        int dim1 = tokens.GetLength(1);

        // Flatten to 1D
        var flat = new long[dim0 * dim1];
        int idx = 0;
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                flat[idx++] = tokens[i, j];
            }
        }

        return OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance,
            flat.AsMemory(),
            new long[] { dim0, dim1 });
    }

    /// <summary>
    /// Converts OrtValue back to codec tokens array.
    /// </summary>
    public static long[,] OrtValueToTokens(OrtValue ortValue)
    {
        var span = ortValue.GetTensorDataAsSpan<long>();
        var shape = ortValue.GetTensorTypeAndShape().Shape;

        if (shape.Length != 2)
            throw new ArgumentException("Expected 2D tensor");

        int dim0 = (int)shape[0];
        int dim1 = (int)shape[1];
        var tokens = new long[dim0, dim1];

        int idx = 0;
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                tokens[i, j] = span[idx++];
            }
        }

        return tokens;
    }

    /// <summary>
    /// Checks if token sequence contains only valid audio tokens (no special tokens).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsValidAudioSequence(
        ReadOnlySpan<long> tokens,
        long minAudioToken,
        long maxAudioToken)
    {
        for (int i = 0; i < tokens.Length; i++)
        {
            if (tokens[i] < minAudioToken || tokens[i] > maxAudioToken)
                return false;
        }
        return true;
    }

    /// <summary>
    /// Extracts audio tokens by filtering out special tokens.
    /// </summary>
    public static long[] ExtractAudioTokens(
        ReadOnlySpan<long> tokens,
        long minAudioToken,
        long maxAudioToken)
    {
        var audioTokens = new List<long>(tokens.Length);

        for (int i = 0; i < tokens.Length; i++)
        {
            if (tokens[i] >= minAudioToken && tokens[i] <= maxAudioToken)
            {
                audioTokens.Add(tokens[i]);
            }
        }

        return audioTokens.ToArray();
    }

    /// <summary>
    /// Converts 3D codec tensor [batch, codebooks, frames] to 2D [batch, codebooks*frames].
    /// Useful for flattening multi-codebook representations.
    /// </summary>
    public static long[,] FlattenCodebookDimension(long[,,] codecTensor)
    {
        int batch = codecTensor.GetLength(0);
        int codebooks = codecTensor.GetLength(1);
        int frames = codecTensor.GetLength(2);

        var flattened = new long[batch, codebooks * frames];

        for (int b = 0; b < batch; b++)
        {
            int idx = 0;
            for (int f = 0; f < frames; f++)
            {
                for (int c = 0; c < codebooks; c++)
                {
                    flattened[b, idx++] = codecTensor[b, c, f];
                }
            }
        }

        return flattened;
    }

    /// <summary>
    /// Reshapes flattened tokens back to 3D [batch, codebooks, frames].
    /// </summary>
    public static long[,,] UnflattenCodebookDimension(long[,] flattened, int numCodebooks)
    {
        int batch = flattened.GetLength(0);
        int totalTokens = flattened.GetLength(1);

        if (totalTokens % numCodebooks != 0)
            throw new ArgumentException("Total tokens must be divisible by number of codebooks");

        int frames = totalTokens / numCodebooks;
        var unflattened = new long[batch, numCodebooks, frames];

        for (int b = 0; b < batch; b++)
        {
            int idx = 0;
            for (int f = 0; f < frames; f++)
            {
                for (int c = 0; c < numCodebooks; c++)
                {
                    unflattened[b, c, f] = flattened[b, idx++];
                }
            }
        }

        return unflattened;
    }
}
