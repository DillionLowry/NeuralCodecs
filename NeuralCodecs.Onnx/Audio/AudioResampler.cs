namespace NeuralCodecs.Onnx.Audio;

/// <summary>
/// Sample-rate conversion for mono audio.
/// </summary>
public static class AudioResampler
{
    private const int LowpassFilterWidth = 6;
    private const double Rolloff = 0.99;

    /// <summary>
    /// Resamples with a windowed-sinc filter. The result matches torchaudio's default
    /// <c>torchaudio.functional.resample</c> (sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99).
    /// </summary>
    /// <param name="input">Mono samples.</param>
    /// <param name="sourceRate">Sample rate of <paramref name="input"/> in Hz.</param>
    /// <param name="targetRate">Output sample rate in Hz.</param>
    /// <returns>
    /// The resampled audio, or <paramref name="input"/> itself when the rates match or it is empty.
    /// </returns>
    public static float[] Resample(float[] input, int sourceRate, int targetRate)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetRate);
        if (sourceRate == targetRate || input.Length == 0)
            return input;

        var divisor = Gcd(sourceRate, targetRate);
        var orig = sourceRate / divisor;
        var next = targetRate / divisor;
        var baseFrequency = Math.Min(orig, next) * Rolloff;
        var width = (int)Math.Ceiling(LowpassFilterWidth * orig / baseFrequency);
        var kernelLength = 2 * width + orig;
        var kernels = new float[next, kernelLength];
        var scale = baseFrequency / orig;

        for (var phase = 0; phase < next; phase++)
        {
            for (var k = 0; k < kernelLength; k++)
            {
                var t = (-(double)phase / next + (double)(k - width) / orig) * baseFrequency;
                t = Math.Clamp(t, -LowpassFilterWidth, LowpassFilterWidth);
                var window = Math.Cos(t * Math.PI / LowpassFilterWidth / 2);
                window *= window;
                var angle = t * Math.PI;
                var sinc = angle == 0 ? 1.0 : Math.Sin(angle) / angle;
                kernels[phase, k] = (float)(sinc * window * scale);
            }
        }

        var padded = new float[width + input.Length + width + orig];
        Array.Copy(input, 0, padded, width, input.Length);
        var frames = (padded.Length - kernelLength) / orig + 1;
        var targetLength = (int)Math.Ceiling((double)((long)next * input.Length) / orig);
        var output = new float[Math.Min(targetLength, frames * next)];

        Parallel.For(0, frames, frame =>
        {
            var start = frame * orig;
            for (var phase = 0; phase < next; phase++)
            {
                var index = frame * next + phase;
                if (index >= output.Length)
                    break;
                var sum = 0f;
                for (var k = 0; k < kernelLength; k++)
                    sum += padded[start + k] * kernels[phase, k];
                output[index] = sum;
            }
        });
        return output;
    }

    /// <summary>
    /// Resamples with linear interpolation. This is fast but does not low-pass filter, so
    /// downsampling can alias. Qwen3-TTS uses it to keep its verified reference-audio path unchanged.
    /// </summary>
    /// <param name="input">Mono samples.</param>
    /// <param name="sourceRate">Sample rate of <paramref name="input"/> in Hz.</param>
    /// <param name="targetRate">Output sample rate in Hz.</param>
    /// <returns>A new array with the resampled audio. A copy is returned when the rates match.</returns>
    public static float[] ResampleLinear(float[] input, int sourceRate, int targetRate)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetRate);
        if (sourceRate == targetRate || input.Length == 0)
            return (float[])input.Clone();

        double ratio = (double)targetRate / sourceRate;
        int outputLength = (int)Math.Ceiling(input.Length * ratio);
        var output = new float[outputLength];

        for (int i = 0; i < outputLength; i++)
        {
            double srcPos = i / ratio;
            int srcIdx = (int)srcPos;
            double frac = srcPos - srcIdx;

            output[i] = srcIdx >= input.Length - 1
                ? input[^1]
                : (float)(input[srcIdx] * (1.0 - frac) + input[srcIdx + 1] * frac);
        }

        return output;
    }

    private static int Gcd(int a, int b)
    {
        while (b != 0)
            (a, b) = (b, a % b);
        return a;
    }
}