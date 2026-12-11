using NeuralCodecs.Onnx.Audio;
using System.Numerics;
using System.Numerics.Tensors;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Computes energy, spectral centroid and pitch like the <c>Features</c> class of outetts 0.4.4
/// (<c>version/v3/audio_processor.py</c>). Each value is from 0 to 100.
/// </summary>
internal static class AudioFeatureExtractor
{
    private const double Epsilon = 1e-10;
    private const double MinPitch = 75.0;
    private const double MaxPitch = 600.0;
    private const int PitchFrame = 400;
    private const int PitchHop = 160;
    private const double VoicingThreshold = 0.3;

    /// <summary>
    /// Computes the features of mono audio. Empty audio and audio holding NaN or infinity give
    /// zeros.
    /// </summary>
    public static OuteTtsAudioFeatures ExtractFeatures(ReadOnlySpan<float> audio, int sampleRate)
    {
        if (audio.IsEmpty)
            return new OuteTtsAudioFeatures(0, 0, 0);

        foreach (var sample in audio)
        {
            if (!float.IsFinite(sample))
                return new OuteTtsAudioFeatures(0, 0, 0);
        }

        return new OuteTtsAudioFeatures(
            Scale(Energy(audio)),
            Scale(SpectralCentroid(audio, sampleRate)),
            Scale(Pitch(audio, sampleRate)));
    }

    // Rounds half to even, as Python's round does. The clamp keeps the value inside the token range.
    private static int Scale(double value) => (int)Math.Round(Math.Clamp(value, 0.0, 1.0) * 100.0);

    private static double Energy(ReadOnlySpan<float> audio)
    {
        double sum = 0;
        foreach (var sample in audio)
            sum += (double)sample * sample;
        return Math.Sqrt(sum / audio.Length);
    }

    /// <summary>
    /// Magnitude-weighted mean frequency as a fraction of Nyquist. Bin frequencies are evenly
    /// spaced from 0 to Nyquist, also for odd lengths.
    /// </summary>
    private static double SpectralCentroid(ReadOnlySpan<float> audio, int sampleRate)
    {
        var magnitudes = Magnitudes(audio);
        var nyquist = sampleRate / 2.0;
        var step = magnitudes.Length > 1 ? nyquist / (magnitudes.Length - 1) : 0;

        double weighted = 0, total = 0;
        for (int i = 0; i < magnitudes.Length; i++)
        {
            weighted += i * step * magnitudes[i];
            total += magnitudes[i];
        }
        return weighted / (total + Epsilon) / nyquist;
    }

    /// <summary>
    /// DFT magnitudes of bins 0 to N/2 for any length N (Bluestein's algorithm).
    /// </summary>
    internal static double[] Magnitudes(ReadOnlySpan<float> signal)
    {
        var n = signal.Length;
        var size = (int)BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, 2 * n - 1));
        var aReal = new double[size];
        var aImaginary = new double[size];
        var bReal = new double[size];
        var bImaginary = new double[size];

        for (int i = 0; i < n; i++)
        {
            // i*i mod 2N keeps the chirp angle accurate for long signals.
            var angle = Math.PI * ((long)i * i % (2L * n)) / n;
            var cos = Math.Cos(angle);
            var sin = Math.Sin(angle);
            aReal[i] = signal[i] * cos;
            aImaginary[i] = -signal[i] * sin;
            bReal[i] = cos;
            bImaginary[i] = sin;
            if (i > 0)
            {
                bReal[size - i] = cos;
                bImaginary[size - i] = sin;
            }
        }

        // Circular convolution of the chirps. The inverse FFT is a forward FFT of the conjugate,
        // and only output magnitudes are used.
        PowerSpectrum.Fft(aReal, aImaginary);
        PowerSpectrum.Fft(bReal, bImaginary);
        for (int i = 0; i < size; i++)
        {
            var real = aReal[i] * bReal[i] - aImaginary[i] * bImaginary[i];
            var imaginary = aReal[i] * bImaginary[i] + aImaginary[i] * bReal[i];
            aReal[i] = real;
            aImaginary[i] = -imaginary;
        }
        PowerSpectrum.Fft(aReal, aImaginary);

        var magnitudes = new double[n / 2 + 1];
        for (int i = 0; i < magnitudes.Length; i++)
            magnitudes[i] = Math.Sqrt(aReal[i] * aReal[i] + aImaginary[i] * aImaginary[i]) / size;
        return magnitudes;
    }

    /// <summary>
    /// Mean autocorrelation pitch of Hann-windowed frames, mapped from 75..600 Hz to 0..1.
    /// Unvoiced frames count as 75 Hz.
    /// </summary>
    private static double Pitch(ReadOnlySpan<float> audio, int sampleRate)
    {
        // Upstream pads the end with (frame - length % hop) % hop zeros.
        var length = audio.Length + (PitchFrame - audio.Length % PitchHop) % PitchHop;
        // Upstream fails on audio shorter than one frame. Such audio is treated as unvoiced.
        if (length < PitchFrame)
            return 0;

        var minLag = Math.Max(1, (int)(sampleRate / MaxPitch));
        var maxLag = Math.Min(PitchFrame, (int)(sampleRate / MinPitch));
        if (minLag >= maxLag)
            return 0;

        var window = new double[PitchFrame];
        for (int i = 0; i < PitchFrame; i++)
            window[i] = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / PitchFrame);

        var frame = new double[PitchFrame];
        var correlation = new double[PitchFrame];
        // The peak lies in [minLag, maxLag), and interpolation reads one lag on each side of it.
        var firstLag = Math.Max(1, minLag - 1);
        var lastLag = Math.Min(PitchFrame - 1, maxLag);
        var frames = (length - PitchFrame) / PitchHop + 1;
        double total = 0;

        for (int f = 0; f < frames; f++)
        {
            var start = f * PitchHop;
            for (int i = 0; i < PitchFrame; i++)
                frame[i] = start + i < audio.Length ? audio[start + i] * window[i] : 0;

            // Only lag 0 and the lags around the pitch range are read below.
            correlation[0] = TensorPrimitives.Dot(frame, frame);
            for (int lag = firstLag; lag <= lastLag; lag++)
                correlation[lag] = TensorPrimitives.Dot(frame.AsSpan(0, PitchFrame - lag), frame.AsSpan(lag));

            var peak = minLag;
            for (int lag = minLag + 1; lag < maxLag; lag++)
            {
                if (correlation[lag] > correlation[peak])
                    peak = lag;
            }

            // Parabolic interpolation around the peak.
            var index = Math.Clamp(peak, 1, PitchFrame - 2);
            var alpha = correlation[index - 1];
            var beta = correlation[index];
            var gamma = correlation[index + 1];
            var delta = peak < PitchFrame - 1
                ? 0.5 * (alpha - gamma) / (alpha - 2 * beta + gamma + 1e-8)
                : 0;

            var period = (peak + delta) / sampleRate;
            var pitch = period > 0 ? 1.0 / period : 0;
            if (correlation[peak] / (correlation[0] + 1e-8) <= VoicingThreshold)
                pitch = 0;
            total += Math.Clamp(pitch, MinPitch, MaxPitch);
        }

        return (total / frames - MinPitch) / (MaxPitch - MinPitch);
    }
}
