using System.Numerics;

namespace NeuralCodecs.Onnx.Modules.OuteTTS;

/// <summary>
/// Extracts audio features for OuteTTS speaker profiling.
/// Features include energy, spectral centroid, and pitch.
/// </summary>
public class AudioFeatureExtractor
{
    private const float EPS = 1e-10f;

    /// <summary>
    /// Scales a value from [0,1] to [0,100] and rounds to nearest integer.
    /// </summary>
    private static int ScaleValue(float value)
    {
        return (int)Math.Round(Math.Clamp(value, 0f, 1f) * 100f);
    }

    /// <summary>
    /// Validates audio data before processing.
    /// </summary>
    private static bool ValidateAudio(float[] audio)
    {
        if (audio == null || audio.Length == 0)
            return false;

        return !audio.Any(sample => float.IsNaN(sample) || float.IsInfinity(sample));
    }

    /// <summary>
    /// Returns default features when audio is invalid.
    /// </summary>
    private static AudioFeatures GetDefaultFeatures()
    {
        return new AudioFeatures(0, 0, 0);
    }

    /// <summary>
    /// Extracts audio features from a mono audio segment.
    /// </summary>
    /// <param name="audio">Mono audio samples</param>
    /// <param name="sampleRate">Sample rate in Hz</param>
    /// <returns>Extracted and normalized features</returns>
    public static AudioFeatures ExtractFeatures(float[] audio, int sampleRate)
    {
        if (!ValidateAudio(audio))
            return GetDefaultFeatures();

        // Convert to mono if needed (average all channels)
        var monoAudio = audio;

        // Extract features
        var energy = CalculateEnergy(monoAudio);
        var spectralCentroid = CalculateSpectralCentroid(monoAudio, sampleRate);
        var pitch = CalculatePitch(monoAudio, sampleRate);

        return new AudioFeatures(
            ScaleValue(energy),
            ScaleValue(spectralCentroid),
            ScaleValue(pitch)
        );
    }

    /// <summary>
    /// Calculates RMS energy (loudness) normalized to [0, 1].
    /// </summary>
    private static float CalculateEnergy(float[] audio)
    {
        if (audio.Length == 0)
            return 0f;

        double sumSquares = 0;
        foreach (var sample in audio)
        {
            sumSquares += sample * sample;
        }

        var rms = (float)Math.Sqrt(sumSquares / audio.Length);
        return Math.Clamp(rms, 0f, 1f);
    }

    /// <summary>
    /// Calculates spectral centroid normalized to [0, 1].
    /// The spectral centroid indicates where the "center of mass" of the spectrum is located.
    /// </summary>
    private static float CalculateSpectralCentroid(float[] audio, int sampleRate)
    {
        if (audio.Length == 0)
            return 0f;

        // Perform FFT
        var fftSize = GetNextPowerOfTwo(audio.Length);
        var complex = new Complex[fftSize];

        for (int i = 0; i < audio.Length; i++)
        {
            complex[i] = new Complex(audio[i], 0);
        }

        // Simple DFT for small sizes (FFT would be more efficient but adds complexity)
        var spectrum = ComputeDFT(complex);

        // Calculate magnitude spectrum
        var magnitudes = spectrum.Take(fftSize / 2).Select(c => (float)c.Magnitude).ToArray();

        // Calculate centroid
        var freqResolution = sampleRate / (float)fftSize;
        float weightedSum = 0;
        float totalMagnitude = 0;

        for (int i = 0; i < magnitudes.Length; i++)
        {
            var freq = i * freqResolution;
            weightedSum += freq * magnitudes[i];
            totalMagnitude += magnitudes[i];
        }

        if (totalMagnitude < EPS)
            return 0f;

        var centroid = weightedSum / totalMagnitude;
        var nyquist = sampleRate / 2f;

        return Math.Clamp(centroid / nyquist, 0f, 1f);
    }

    /// <summary>
    /// Calculates average pitch using autocorrelation, normalized to [0, 1].
    /// </summary>
    private static float CalculatePitch(float[] audio, int sampleRate, float minFreq = 75f, float maxFreq = 600f)
    {
        if (audio.Length < 400)
            return 0f;

        int frameLength = Math.Min(400, audio.Length);
        int minLag = (int)(sampleRate / maxFreq);
        int maxLag = Math.Min((int)(sampleRate / minFreq), frameLength);

        // Autocorrelation
        var autocorr = new float[maxLag + 1];
        for (int lag = minLag; lag <= maxLag; lag++)
        {
            float sum = 0;
            for (int i = 0; i < frameLength - lag; i++)
            {
                sum += audio[i] * audio[i + lag];
            }
            autocorr[lag] = sum;
        }

        // Find peak
        int bestLag = minLag;
        float maxCorr = autocorr[minLag];

        for (int lag = minLag + 1; lag <= maxLag; lag++)
        {
            if (autocorr[lag] > maxCorr)
            {
                maxCorr = autocorr[lag];
                bestLag = lag;
            }
        }

        // Calculate pitch
        if (maxCorr <= 0 || bestLag == 0)
            return 0f;

        var estimatedFreq = sampleRate / (float)bestLag;

        // Normalize to [0, 1] range
        var normalized = (estimatedFreq - minFreq) / (maxFreq - minFreq);
        return Math.Clamp(normalized, 0f, 1f);
    }

    /// <summary>
    /// Simple DFT implementation (Discrete Fourier Transform).
    /// For production, consider using a proper FFT library.
    /// </summary>
    private static Complex[] ComputeDFT(Complex[] input)
    {
        int N = input.Length;
        var output = new Complex[N];

        for (int k = 0; k < N; k++)
        {
            Complex sum = Complex.Zero;
            for (int n = 0; n < N; n++)
            {
                double angle = -2.0 * Math.PI * k * n / N;
                var w = new Complex(Math.Cos(angle), Math.Sin(angle));
                sum += input[n] * w;
            }
            output[k] = sum;
        }

        return output;
    }

    /// <summary>
    /// Gets the next power of two for FFT.
    /// </summary>
    private static int GetNextPowerOfTwo(int n)
    {
        int power = 1;
        while (power < n)
        {
            power *= 2;
        }
        return power;
    }
}