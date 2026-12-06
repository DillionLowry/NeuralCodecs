using System.Collections.Concurrent;

namespace NeuralCodecs.Core.Audio;

/// <summary>
/// Sample-rate conversion for mono and interleaved multichannel audio.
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
        var scale = baseFrequency / orig;

        // torchaudio uses kernelLength taps per phase, but the window is zero outside
        // LowpassFilterWidth zero crossings of the sinc. Each phase keeps only the taps that can be
        // nonzero, so the bank holds about 17 * max(orig, next) values instead of next * kernelLength.
        var span = (double)LowpassFilterWidth * orig / baseFrequency;
        var taps = Math.Min(kernelLength, 2 * width + 3);
        var offsets = new int[next];
        var kernels = new float[next * taps];
        for (var phase = 0; phase < next; phase++)
        {
            var center = width + (double)orig * phase / next;
            var first = (long)Math.Ceiling(center - span) - 1;
            var offset = (int)Math.Clamp(first, 0, kernelLength - taps);
            offsets[phase] = offset;
            for (var j = 0; j < taps; j++)
            {
                var k = offset + j;
                var t = (-(double)phase / next + (double)(k - width) / orig) * baseFrequency;
                t = Math.Clamp(t, -LowpassFilterWidth, LowpassFilterWidth);
                var window = Math.Cos(t * Math.PI / LowpassFilterWidth / 2);
                window *= window;
                var angle = t * Math.PI;
                var sinc = angle == 0 ? 1.0 : Math.Sin(angle) / angle;
                kernels[phase * taps + j] = (float)(sinc * window * scale);
            }
        }

        var padded = new float[width + input.Length + width + orig];
        Array.Copy(input, 0, padded, width, input.Length);
        var frames = (padded.Length - kernelLength) / orig + 1;
        var targetLength = (int)Math.Ceiling((double)((long)next * input.Length) / orig);
        var output = new float[Math.Min(targetLength, (long)frames * next)];

        Parallel.ForEach(Partitioner.Create(0, output.Length, 4096), range =>
        {
            for (var index = range.Item1; index < range.Item2; index++)
            {
                var phase = index % next;
                var start = index / next * orig + offsets[phase];
                var row = phase * taps;
                var sum = 0f;
                for (var j = 0; j < taps; j++)
                    sum += padded[start + j] * kernels[row + j];
                output[index] = sum;
            }
        });
        return output;
    }

    /// <summary>
    /// Resamples interleaved multichannel audio with <see cref="Resample(float[], int, int)"/>,
    /// one channel at a time.
    /// </summary>
    /// <param name="input">Interleaved samples. The length must be a multiple of <paramref name="channels"/>.</param>
    /// <param name="channels">Number of interleaved channels.</param>
    /// <param name="sourceRate">Sample rate of <paramref name="input"/> in Hz.</param>
    /// <param name="targetRate">Output sample rate in Hz.</param>
    /// <returns>
    /// The resampled interleaved audio, or <paramref name="input"/> itself when the rates match or it is empty.
    /// </returns>
    public static float[] Resample(float[] input, int channels, int sourceRate, int targetRate)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        if (input.Length % channels != 0)
            throw new ArgumentException($"Length {input.Length} is not a multiple of the channel count {channels}.", nameof(input));
        if (channels == 1)
            return Resample(input, sourceRate, targetRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetRate);
        if (sourceRate == targetRate || input.Length == 0)
            return input;

        var frames = input.Length / channels;
        var channel = new float[frames];
        float[]? output = null;
        var outputFrames = 0;
        for (var c = 0; c < channels; c++)
        {
            for (var i = 0; i < frames; i++)
                channel[i] = input[i * channels + c];
            var resampled = Resample(channel, sourceRate, targetRate);
            if (output == null)
            {
                outputFrames = resampled.Length;
                output = new float[outputFrames * channels];
            }
            for (var i = 0; i < outputFrames; i++)
                output[i * channels + c] = resampled[i];
        }
        return output!;
    }

    /// <summary>
    /// Resamples with linear interpolation without low-pass filtering, so downsampling can alias.
    /// Use <see cref="Resample(float[], int, int)"/> unless that is acceptable.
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