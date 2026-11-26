namespace NeuralCodecs.Onnx.Audio;

/// <summary>
/// Integrated loudness of mono audio per ITU-R BS.1770-4, computed the way pyloudnorm's
/// <c>Meter</c> does: K-weighting (a 1.5 kHz high shelf and a 38 Hz high pass), 400 ms blocks with
/// 75% overlap, an absolute gate at
/// -70 LUFS and a relative gate 10 LU below the ungated level.
/// </summary>
public static class Loudness
{
    private const double BlockSeconds = 0.4;
    private const double Overlap = 0.75;
    private const double AbsoluteGate = -70.0;
    private const double RelativeGate = -10.0;

    /// <summary>
    /// Measures integrated loudness in LUFS. Returns negative infinity for audio shorter than one
    /// 400 ms block or quieter than the absolute gate.
    /// </summary>
    /// <param name="samples">Mono samples.</param>
    /// <param name="sampleRate">Sample rate in Hz.</param>
    public static double IntegratedLoudness(ReadOnlySpan<float> samples, int sampleRate)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);

        var weighted = KWeight(samples, sampleRate);
        var duration = samples.Length / (double)sampleRate;
        if (duration < BlockSeconds)
            return double.NegativeInfinity;

        var step = 1.0 - Overlap;
        var blockCount = (int)Math.Round((duration - BlockSeconds) / (BlockSeconds * step)) + 1;
        var energies = new double[blockCount];
        for (int j = 0; j < blockCount; j++)
        {
            var lower = (int)(BlockSeconds * (j * step) * sampleRate);
            var upper = Math.Min(weighted.Length, (int)(BlockSeconds * (j * step + 1) * sampleRate));
            double sum = 0;
            for (int i = lower; i < upper; i++)
                sum += weighted[i] * weighted[i];
            energies[j] = sum / (BlockSeconds * sampleRate);
        }

        static double ToLufs(double energy) => -0.691 + 10.0 * Math.Log10(energy);

        var aboveAbsolute = energies.Where(z => ToLufs(z) >= AbsoluteGate).ToArray();
        if (aboveAbsolute.Length == 0)
            return double.NegativeInfinity;

        var relativeThreshold = ToLufs(aboveAbsolute.Average()) + RelativeGate;
        var gated = energies.Where(z => ToLufs(z) > relativeThreshold && ToLufs(z) > AbsoluteGate).ToArray();
        return gated.Length == 0 ? double.NegativeInfinity : ToLufs(gated.Average());
    }

    /// <summary>
    /// Scales audio in place so its integrated loudness is <paramref name="targetLufs"/>. Audio
    /// whose loudness cannot be measured (too short or silent) is left unchanged.
    /// </summary>
    /// <param name="samples">Mono samples, scaled in place.</param>
    /// <param name="sampleRate">Sample rate in Hz.</param>
    /// <param name="targetLufs">Target integrated loudness in LUFS.</param>
    /// <returns>The linear gain that was applied, or 1 when the audio was left unchanged.</returns>
    public static float Normalize(Span<float> samples, int sampleRate, double targetLufs)
    {
        var loudness = IntegratedLoudness(samples, sampleRate);
        var gain = Math.Pow(10.0, (targetLufs - loudness) / 20.0);
        if (!double.IsFinite(gain) || gain <= 0)
            return 1f;

        var g = (float)gain;
        for (int i = 0; i < samples.Length; i++)
            samples[i] *= g;
        return g;
    }

    private static double[] KWeight(ReadOnlySpan<float> samples, int sampleRate)
    {
        var shelf = Biquad.HighShelf(sampleRate, gainDb: 4.0, q: 1.0 / Math.Sqrt(2.0), frequency: 1500.0);
        var highPass = Biquad.HighPass(sampleRate, q: 0.5, frequency: 38.0);

        var output = new double[samples.Length];
        for (int i = 0; i < samples.Length; i++)
            output[i] = samples[i];
        shelf.Process(output);
        highPass.Process(output);
        return output;
    }

    /// <summary>
    /// RBJ cookbook biquad, normalized by a0, as pyloudnorm's <c>IIRfilter</c> builds it.
    /// </summary>
    private readonly record struct Biquad(double B0, double B1, double B2, double A1, double A2)
    {
        public static Biquad HighShelf(int sampleRate, double gainDb, double q, double frequency)
        {
            var a = Math.Pow(10.0, gainDb / 40.0);
            var w0 = 2.0 * Math.PI * frequency / sampleRate;
            var alpha = Math.Sin(w0) / (2.0 * q);
            var cos = Math.Cos(w0);
            var sqrtA = Math.Sqrt(a);

            var b0 = a * ((a + 1) + (a - 1) * cos + 2 * sqrtA * alpha);
            var b1 = -2 * a * ((a - 1) + (a + 1) * cos);
            var b2 = a * ((a + 1) + (a - 1) * cos - 2 * sqrtA * alpha);
            var a0 = (a + 1) - (a - 1) * cos + 2 * sqrtA * alpha;
            var a1 = 2 * ((a - 1) - (a + 1) * cos);
            var a2 = (a + 1) - (a - 1) * cos - 2 * sqrtA * alpha;
            return new Biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
        }

        public static Biquad HighPass(int sampleRate, double q, double frequency)
        {
            var w0 = 2.0 * Math.PI * frequency / sampleRate;
            var alpha = Math.Sin(w0) / (2.0 * q);
            var cos = Math.Cos(w0);

            var b0 = (1 + cos) / 2;
            var b1 = -(1 + cos);
            var b2 = (1 + cos) / 2;
            var a0 = 1 + alpha;
            var a1 = -2 * cos;
            var a2 = 1 - alpha;
            return new Biquad(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
        }

        /// <summary>
        /// Direct form I, in place, starting from zero state (scipy's <c>lfilter</c>).
        /// </summary>
        public void Process(Span<double> x)
        {
            double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
            for (int i = 0; i < x.Length; i++)
            {
                var x0 = x[i];
                var y0 = B0 * x0 + B1 * x1 + B2 * x2 - A1 * y1 - A2 * y2;
                x2 = x1; x1 = x0;
                y2 = y1; y1 = y0;
                x[i] = y0;
            }
        }
    }
}