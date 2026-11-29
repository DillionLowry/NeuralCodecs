namespace NeuralCodecs.Onnx.Models.Qwen3;

/// <summary>
/// Decodes code sequences that are longer than one decoder run can take.
/// </summary>
internal static class CodecWindows
{
    /// <summary>
    /// Decodes in windows of <paramref name="windowFrames"/>. A window restarts the decoder's
    /// state, so each one after the first starts at least <paramref name="warmupFrames"/> early and
    /// joins the previous one with a linear crossfade of <paramref name="fadeSamples"/>.
    /// </summary>
    /// <param name="codes">At least <paramref name="windowFrames"/> frames.</param>
    /// <param name="windowFrames">Frames per decoder run.</param>
    /// <param name="warmupFrames">Context frames, less than <paramref name="windowFrames"/>.</param>
    /// <param name="fadeSamples">Crossfade length, at most the warmup in samples.</param>
    /// <param name="frameSamples">Samples per frame.</param>
    /// <param name="decode">
    /// Decodes the codes of one window to <paramref name="windowFrames"/> *
    /// <paramref name="frameSamples"/> samples.
    /// </param>
    public static float[] Decode(
        (long[] Codes, int Frames, int Groups) codes, int windowFrames, int warmupFrames, int fadeSamples,
        int frameSamples, Func<long[], float[]> decode)
    {
        var (data, frames, groups) = codes;
        ArgumentOutOfRangeException.ThrowIfLessThan(frames, windowFrames);
        ArgumentOutOfRangeException.ThrowIfNegative(warmupFrames);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(warmupFrames, windowFrames);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(fadeSamples, warmupFrames * frameSamples);

        var output = new float[frames * frameSamples];
        var windowCodes = new long[windowFrames * groups];
        var start = 0;
        var writtenFrames = 0;
        while (writtenFrames < frames)
        {
            Array.Copy(data, start * groups, windowCodes, 0, windowCodes.Length);
            var window = decode(windowCodes);

            var joinSample = writtenFrames * frameSamples;
            var windowOrigin = start * frameSamples;
            if (writtenFrames > 0)
            {
                for (var i = 0; i < fadeSamples; i++)
                {
                    var sample = joinSample - fadeSamples + i;
                    var amount = (i + 0.5f) / fadeSamples;
                    output[sample] = output[sample] * (1f - amount) + window[sample - windowOrigin] * amount;
                }
            }

            var endFrame = start + windowFrames;
            window.AsSpan(joinSample - windowOrigin, endFrame * frameSamples - joinSample)
                .CopyTo(output.AsSpan(joinSample));
            writtenFrames = endFrame;
            start = Math.Min(start + windowFrames - warmupFrames, frames - windowFrames);
        }
        return output;
    }
}
