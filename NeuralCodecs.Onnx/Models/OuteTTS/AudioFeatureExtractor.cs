using NeuralCodecs.Onnx.Audio;
using System.Numerics;

namespace NeuralCodecs.Onnx.Models.OuteTTS;

/// <summary>
/// Extracts audio features for OuteTTS speaker profiling. Features include energy, spectral
/// centroid, and pitch.
/// </summary>
internal class AudioFeatureExtractor
{
    private const float EPS = 1e-10f;

    /// <summary>
    /// Scales a value from [0,1] to [0,100] and rounds to nearest integer.
    /// </summary>
    private static int ScaleValue(float value)
    {
        return (int)Math.Round(Math.Clamp(value, 0f, 1f) * 100f);
    }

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

        var monoAudio = audio;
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
    /// Calculates spectral centroid normalized to [0, 1]. The spectral centroid indicates where the
    /// "center of mass" of the spectrum is located.
    /// </summary>
    private static float CalculateSpectralCentroid(float[] audio, int sampleRate)
    {
        if (audio.Length == 0)
            return 0f;

        // Zero-pad to a power of two so PowerSpectrum takes its radix-2 FFT path.
        var fftSize = (int)BitOperations.RoundUpToPowerOf2((uint)audio.Length);
        var padded = new double[fftSize];
        for (int i = 0; i < audio.Length; i++)
            padded[i] = audio[i];

        // Power spectrum bins 0..N/2. The centroid uses bins 0..N/2-1 (Nyquist excluded).
        var power = PowerSpectrum.Compute(padded);

        var freqResolution = sampleRate / (float)fftSize;
        float weightedSum = 0;
        float totalMagnitude = 0;

        for (int i = 0; i < fftSize / 2; i++)
        {
            var magnitude = MathF.Sqrt(power[i]);
            var freq = i * freqResolution;
            weightedSum += freq * magnitude;
            totalMagnitude += magnitude;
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
}