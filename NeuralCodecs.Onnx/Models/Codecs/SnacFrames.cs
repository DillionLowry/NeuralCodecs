using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The 7-code SNAC 24 kHz frame that Orpheus and Maya1 generate: one level-0 code, two level-1
/// codes and four level-2 codes, interleaved as <c>[l0, l1a, l2a, l2b, l1b, l2c, l2d]</c>.
/// </summary>
internal static class SnacFrames
{
    /// <summary>
    /// Codes (and generated tokens) per frame.
    /// </summary>
    public const int CodesPerFrame = 7;

    /// <summary>
    /// Entries in each SNAC codebook. Valid codes are 0 to 4095.
    /// </summary>
    public const int CodebookSize = 4096;

    /// <summary>
    /// Writes one frame's seven codes into the three level arrays at frame index <paramref name="frame"/>.
    /// </summary>
    public static void Write(ReadOnlySpan<long> frameCodes, int frame, Span<long> level0, Span<long> level1, Span<long> level2)
    {
        level0[frame] = frameCodes[0];
        level1[2 * frame] = frameCodes[1];
        level1[2 * frame + 1] = frameCodes[4];
        level2[4 * frame] = frameCodes[2];
        level2[4 * frame + 1] = frameCodes[3];
        level2[4 * frame + 2] = frameCodes[5];
        level2[4 * frame + 3] = frameCodes[6];
    }

    /// <summary>
    /// Whether every code of a frame is a valid codebook index.
    /// </summary>
    public static bool IsValid(ReadOnlySpan<long> frameCodes)
    {
        foreach (var code in frameCodes)
        {
            if ((ulong)code >= CodebookSize)
                return false;
        }
        return true;
    }

    /// <summary>
    /// Wraps the first <paramref name="frames"/> frames of the level arrays as the decoder inputs
    /// <c>[1, n]</c>, <c>[1, 2n]</c> and <c>[1, 4n]</c>. The values pin the arrays until disposed.
    /// </summary>
    public static OrtValue[] CreateOrtValues(long[] level0, long[] level1, long[] level2, int frames) =>
    [
        OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, level0.AsMemory(0, frames), [1, frames]),
        OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, level1.AsMemory(0, 2 * frames), [1, 2 * frames]),
        OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, level2.AsMemory(0, 4 * frames), [1, 4 * frames]),
    ];
}