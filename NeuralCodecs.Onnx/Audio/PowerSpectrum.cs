using System.Buffers;
using System.Collections.Concurrent;
using System.Numerics;

namespace NeuralCodecs.Onnx.Audio;

/// <summary>
/// Computes one-sided power spectra for real-valued audio frames.
/// </summary>
internal static class PowerSpectrum
{
    private static readonly ConcurrentDictionary<int, FftPlan> Plans = new();

    /// <summary>
    /// Returns the squared magnitude of DFT bins 0 through <c>frame.Length / 2</c>. Power-of-two
    /// lengths use a real-input FFT. Other lengths use a direct DFT.
    /// </summary>
    public static float[] Compute(ReadOnlySpan<double> frame)
    {
        if (frame.IsEmpty)
            return [];

        var spectrum = new float[frame.Length / 2 + 1];
        Compute(frame, spectrum);
        return spectrum;
    }

    /// <summary>
    /// Writes the squared magnitude of DFT bins 0 through <c>frame.Length / 2</c> to
    /// <paramref name="spectrum"/>. See <see cref="Compute(ReadOnlySpan{double})"/>.
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="spectrum"/> is shorter than <c>frame.Length / 2 + 1</c></exception>
    public static void Compute(ReadOnlySpan<double> frame, Span<float> spectrum)
    {
        if (frame.IsEmpty)
            return;
        var bins = frame.Length / 2 + 1;
        if (spectrum.Length < bins)
            throw new ArgumentException($"The spectrum needs {bins} bins, got {spectrum.Length}.", nameof(spectrum));

        if (BitOperations.IsPow2(frame.Length))
            ComputeFft(frame, spectrum[..bins]);
        else
            ComputeDft(frame, spectrum[..bins]);
    }

    private static void ComputeFft(ReadOnlySpan<double> frame, Span<float> spectrum)
    {
        var bins = spectrum.Length;
        var realBuffer = ArrayPool<double>.Shared.Rent(bins);
        var imaginaryBuffer = ArrayPool<double>.Shared.Rent(bins);

        try
        {
            var real = realBuffer.AsSpan(0, bins);
            var imaginary = imaginaryBuffer.AsSpan(0, bins);
            RealFft(frame, real, imaginary);

            for (var bin = 0; bin < bins; bin++)
                spectrum[bin] = (float)(real[bin] * real[bin] + imaginary[bin] * imaginary[bin]);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(realBuffer);
            ArrayPool<double>.Shared.Return(imaginaryBuffer);
        }
    }

    /// <summary>
    /// Writes DFT bins 0 through <c>frame.Length / 2</c> of a real sequence of power-of-two length.
    /// The even and odd samples are packed into one complex sequence of half the length, which is
    /// transformed with <see cref="Fft"/> and then split into the bins of the real sequence.
    /// </summary>
    /// <param name="frame">The real sequence. It must not overlap the outputs</param>
    /// <param name="real">Receives the real parts. Needs at least <c>frame.Length / 2 + 1</c> entries</param>
    /// <param name="imaginary">Receives the imaginary parts. Needs at least <c>frame.Length / 2 + 1</c> entries</param>
    /// <exception cref="ArgumentException">The length is not a power of two or an output is too short.</exception>
    internal static void RealFft(ReadOnlySpan<double> frame, Span<double> real, Span<double> imaginary)
    {
        var length = frame.Length;
        if (!BitOperations.IsPow2(length))
            throw new ArgumentException($"The real FFT needs a power-of-two length, got {length}.", nameof(frame));
        var half = length / 2;
        if (real.Length <= half || imaginary.Length <= half)
            throw new ArgumentException($"The real FFT of length {length} writes {half + 1} bins.");

        if (length == 1)
        {
            real[0] = frame[0];
            imaginary[0] = 0;
            return;
        }

        // z[k] = x[2k] + i x[2k + 1], transformed in place in the first half of the outputs.
        for (var k = 0; k < half; k++)
        {
            real[k] = frame[2 * k];
            imaginary[k] = frame[2 * k + 1];
        }
        Fft(real[..half], imaginary[..half]);

        // With Z = FFT(z), the even and odd sample spectra are E[k] = (Z[k] + conj(Z[half - k])) / 2
        // and O[k] = (Z[k] - conj(Z[half - k])) / 2i. Then X[k] = E[k] + W^k O[k] and
        // X[half - k] = conj(E[k] - W^k O[k]), with W = exp(-2 pi i / length). Each pair is
        // computed from the same two inputs, so it can overwrite them.
        var plan = Plans.GetOrAdd(length, static size => new FftPlan(size));
        var z0Real = real[0];
        var z0Imaginary = imaginary[0];
        real[0] = z0Real + z0Imaginary;
        imaginary[0] = 0;
        real[half] = z0Real - z0Imaginary;
        imaginary[half] = 0;

        for (var k = 1; k <= half / 2; k++)
        {
            var mirror = half - k;
            double aReal = real[k], aImaginary = imaginary[k];
            double bReal = real[mirror], bImaginary = imaginary[mirror];

            var evenReal = 0.5 * (aReal + bReal);
            var evenImaginary = 0.5 * (aImaginary - bImaginary);
            var oddReal = 0.5 * (aImaginary + bImaginary);
            var oddImaginary = -0.5 * (aReal - bReal);

            double cos = plan.Cosine[k], sin = plan.Sine[k];
            var twiddledReal = oddReal * cos - oddImaginary * sin;
            var twiddledImaginary = oddReal * sin + oddImaginary * cos;

            real[k] = evenReal + twiddledReal;
            imaginary[k] = evenImaginary + twiddledImaginary;
            real[mirror] = evenReal - twiddledReal;
            imaginary[mirror] = twiddledImaginary - evenImaginary;
        }
    }

    /// <summary>
    /// Replaces a complex sequence with its DFT, using a radix-2 FFT. Both spans hold the sequence
    /// in natural order and must have the same power-of-two length.
    /// </summary>
    /// <exception cref="ArgumentException">The lengths differ or are not a power of two.</exception>
    internal static void Fft(Span<double> real, Span<double> imaginary)
    {
        var length = real.Length;
        if (imaginary.Length != length || !BitOperations.IsPow2(length))
            throw new ArgumentException($"FFT needs two spans of the same power-of-two length, got {length} and {imaginary.Length}.");

        var plan = Plans.GetOrAdd(length, static size => new FftPlan(size));

        for (var i = 0; i < length; i++)
        {
            var j = plan.BitReversed[i];
            if (i < j)
            {
                (real[i], real[j]) = (real[j], real[i]);
                (imaginary[i], imaginary[j]) = (imaginary[j], imaginary[i]);
            }
        }

        for (var size = 2; size <= length; size <<= 1)
        {
            var half = size / 2;
            var twiddleStep = length / size;

            for (var start = 0; start < length; start += size)
            {
                for (var offset = 0; offset < half; offset++)
                {
                    var twiddleIndex = offset * twiddleStep;
                    var twiddleReal = plan.Cosine[twiddleIndex];
                    var twiddleImaginary = plan.Sine[twiddleIndex];
                    var even = start + offset;
                    var odd = even + half;

                    var oddReal = real[odd] * twiddleReal - imaginary[odd] * twiddleImaginary;
                    var oddImaginary = real[odd] * twiddleImaginary + imaginary[odd] * twiddleReal;

                    real[odd] = real[even] - oddReal;
                    imaginary[odd] = imaginary[even] - oddImaginary;
                    real[even] += oddReal;
                    imaginary[even] += oddImaginary;
                }
            }
        }
    }

    private static void ComputeDft(ReadOnlySpan<double> frame, Span<float> spectrum)
    {
        for (var bin = 0; bin < spectrum.Length; bin++)
        {
            double real = 0, imaginary = 0;
            for (var n = 0; n < frame.Length; n++)
            {
                var angle = -2 * Math.PI * bin * n / frame.Length;
                real += frame[n] * Math.Cos(angle);
                imaginary += frame[n] * Math.Sin(angle);
            }

            spectrum[bin] = (float)(real * real + imaginary * imaginary);
        }
    }

    private sealed class FftPlan
    {
        public int[] BitReversed { get; }
        public double[] Cosine { get; }
        public double[] Sine { get; }

        public FftPlan(int length)
        {
            var bits = BitOperations.TrailingZeroCount(length);
            BitReversed = new int[length];
            for (var i = 1; i < length; i++)
                BitReversed[i] = (BitReversed[i >> 1] >> 1) | ((i & 1) << (bits - 1));

            Cosine = new double[length / 2];
            Sine = new double[length / 2];
            for (var i = 0; i < Cosine.Length; i++)
            {
                var angle = -2 * Math.PI * i / length;
                Cosine[i] = Math.Cos(angle);
                Sine[i] = Math.Sin(angle);
            }
        }
    }
}