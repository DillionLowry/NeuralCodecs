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
    /// lengths use a radix-2 FFT. Other lengths use a direct DFT.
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
        var length = frame.Length;
        var realBuffer = ArrayPool<double>.Shared.Rent(length);
        var imaginaryBuffer = ArrayPool<double>.Shared.Rent(length);

        try
        {
            var real = realBuffer.AsSpan(0, length);
            var imaginary = imaginaryBuffer.AsSpan(0, length);
            frame.CopyTo(real);
            imaginary.Clear();

            Fft(real, imaginary);

            for (var bin = 0; bin < spectrum.Length; bin++)
                spectrum[bin] = (float)(real[bin] * real[bin] + imaginary[bin] * imaginary[bin]);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(realBuffer);
            ArrayPool<double>.Shared.Return(imaginaryBuffer);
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