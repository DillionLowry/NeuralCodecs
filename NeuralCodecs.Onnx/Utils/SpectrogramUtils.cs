using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics;
using System.Runtime.CompilerServices;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace NeuralCodecs.Onnx.Utils;

/// <summary>
/// Audio feature extraction utilities for ASR preprocessing and speech analysis.
/// Provides mel-spectrogram, MFCC, and voice activity detection with caching.
/// </summary>
public static class SpectrogramUtils
{
    private const float EpsilonLog = 1e-10f;

    /// <summary>
    /// Cached mel filterbank matrices to avoid recomputation.
    /// </summary>
    private static readonly Dictionary<MelFilterbankKey, float[,]> MelFilterbankCache = new();
    private static readonly object CacheLock = new();

    private readonly struct MelFilterbankKey : IEquatable<MelFilterbankKey>
    {
        public readonly int NumMels;
        public readonly int FftSize;
        public readonly int SampleRate;
        public readonly float FMin;
        public readonly float FMax;

        public MelFilterbankKey(int numMels, int fftSize, int sampleRate, float fMin, float fMax)
        {
            NumMels = numMels;
            FftSize = fftSize;
            SampleRate = sampleRate;
            FMin = fMin;
            FMax = fMax;
        }

        public bool Equals(MelFilterbankKey other) =>
            NumMels == other.NumMels &&
            FftSize == other.FftSize &&
            SampleRate == other.SampleRate &&
            MathF.Abs(FMin - other.FMin) < 0.1f &&
            MathF.Abs(FMax - other.FMax) < 0.1f;

        public override bool Equals(object? obj) => obj is MelFilterbankKey key && Equals(key);

        public override int GetHashCode() =>
            HashCode.Combine(NumMels, FftSize, SampleRate, FMin, FMax);
    }

    /// <summary>
    /// Converts frequency to mel scale.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HzToMel(float hz)
    {
        return 2595.0f * MathF.Log10(1.0f + hz / 700.0f);
    }

    /// <summary>
    /// Converts mel scale to frequency.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float MelToHz(float mel)
    {
        return 700.0f * (MathF.Pow(10.0f, mel / 2595.0f) - 1.0f);
    }

    /// <summary>
    /// Creates a mel filterbank matrix with caching.
    /// </summary>
    /// <param name="numMels">Number of mel frequency bins</param>
    /// <param name="fftSize">FFT size</param>
    /// <param name="sampleRate">Audio sample rate</param>
    /// <param name="fMin">Minimum frequency (Hz)</param>
    /// <param name="fMax">Maximum frequency (Hz)</param>
    /// <returns>Mel filterbank matrix [numMels, fftSize/2 + 1]</returns>
    public static float[,] CreateMelFilterbank(
        int numMels,
        int fftSize,
        int sampleRate,
        float fMin = 0.0f,
        float fMax = 8000.0f)
    {
        var key = new MelFilterbankKey(numMels, fftSize, sampleRate, fMin, fMax);

        lock (CacheLock)
        {
            if (MelFilterbankCache.TryGetValue(key, out var cached))
                return cached;
        }

        int numFreqs = fftSize / 2 + 1;
        var filterbank = new float[numMels, numFreqs];

        // Convert Hz to mel scale
        float melMin = HzToMel(fMin);
        float melMax = HzToMel(fMax);

        // Create mel points evenly spaced in mel scale
        var melPoints = new float[numMels + 2];
        float melStep = (melMax - melMin) / (numMels + 1);
        for (int i = 0; i < melPoints.Length; i++)
        {
            melPoints[i] = melMin + i * melStep;
        }

        // Convert mel points back to Hz
        var hzPoints = new float[melPoints.Length];
        for (int i = 0; i < hzPoints.Length; i++)
        {
            hzPoints[i] = MelToHz(melPoints[i]);
        }

        // Convert Hz to FFT bin numbers
        var bins = new float[hzPoints.Length];
        for (int i = 0; i < bins.Length; i++)
        {
            bins[i] = (fftSize + 1) * hzPoints[i] / sampleRate;
        }

        // Create triangular filters
        for (int m = 0; m < numMels; m++)
        {
            float leftBin = bins[m];
            float centerBin = bins[m + 1];
            float rightBin = bins[m + 2];

            for (int k = 0; k < numFreqs; k++)
            {
                float weight = 0.0f;

                if (k >= leftBin && k <= centerBin)
                {
                    // Rising slope
                    weight = (k - leftBin) / (centerBin - leftBin);
                }
                else if (k > centerBin && k <= rightBin)
                {
                    // Falling slope
                    weight = (rightBin - k) / (rightBin - centerBin);
                }

                filterbank[m, k] = weight;
            }
        }

        lock (CacheLock)
        {
            if (!MelFilterbankCache.ContainsKey(key))
            {
                MelFilterbankCache[key] = filterbank;
            }
        }

        return filterbank;
    }

    /// <summary>
    /// Applies mel filterbank to a power spectrum.
    /// </summary>
    /// <param name="powerSpectrum">Power spectrum [numFrames, fftSize/2 + 1]</param>
    /// <param name="melFilterbank">Mel filterbank matrix [numMels, fftSize/2 + 1]</param>
    /// <returns>Mel spectrum [numFrames, numMels]</returns>
    public static float[,] ApplyMelFilterbank(float[,] powerSpectrum, float[,] melFilterbank)
    {
        int numFrames = powerSpectrum.GetLength(0);
        int numFreqs = powerSpectrum.GetLength(1);
        int numMels = melFilterbank.GetLength(0);

        if (melFilterbank.GetLength(1) != numFreqs)
            throw new ArgumentException("Filterbank dimension mismatch");

        var melSpectrum = new float[numFrames, numMels];

        // Matrix multiplication: melSpectrum = powerSpectrum * melFilterbank^T
        for (int frame = 0; frame < numFrames; frame++)
        {
            for (int mel = 0; mel < numMels; mel++)
            {
                float sum = 0.0f;
                for (int freq = 0; freq < numFreqs; freq++)
                {
                    sum += powerSpectrum[frame, freq] * melFilterbank[mel, freq];
                }
                melSpectrum[frame, mel] = Math.Max(sum, EpsilonLog);
            }
        }

        return melSpectrum;
    }

    /// <summary>
    /// Computes log-mel spectrogram from mel spectrum.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float[,] ToLogMel(float[,] melSpectrum)
    {
        int rows = melSpectrum.GetLength(0);
        int cols = melSpectrum.GetLength(1);
        var logMel = new float[rows, cols];

        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                logMel[i, j] = MathF.Log(melSpectrum[i, j] + EpsilonLog);
            }
        }

        return logMel;
    }

    /// <summary>
    /// Normalizes features by mean and standard deviation along time axis.
    /// </summary>
    /// <param name="features">Input features [numFrames, numFeatures]</param>
    /// <param name="epsilon">Small value to prevent division by zero</param>
    public static void NormalizeFeatures(float[,] features, float epsilon = 1e-8f)
    {
        int numFrames = features.GetLength(0);
        int numFeatures = features.GetLength(1);

        // Compute mean and variance for each feature dimension
        var means = new float[numFeatures];
        var variances = new float[numFeatures];

        // Calculate means
        for (int j = 0; j < numFeatures; j++)
        {
            float sum = 0.0f;
            for (int i = 0; i < numFrames; i++)
            {
                sum += features[i, j];
            }
            means[j] = sum / numFrames;
        }

        // Calculate variances
        for (int j = 0; j < numFeatures; j++)
        {
            float sumSquares = 0.0f;
            for (int i = 0; i < numFrames; i++)
            {
                float diff = features[i, j] - means[j];
                sumSquares += diff * diff;
            }
            variances[j] = sumSquares / numFrames;
        }

        // Normalize
        for (int i = 0; i < numFrames; i++)
        {
            for (int j = 0; j < numFeatures; j++)
            {
                float std = MathF.Sqrt(variances[j] + epsilon);
                features[i, j] = (features[i, j] - means[j]) / std;
            }
        }
    }

    /// <summary>
    /// Applies a windowing function to an audio frame.
    /// </summary>
    public enum WindowType
    {
        Hann,
        Hamming,
        Blackman,
        Rectangular
    }

    public static float[] CreateWindow(int size, WindowType windowType)
    {
        var window = new float[size];

        for (int i = 0; i < size; i++)
        {
            float n = i;
            float N = size - 1;

            window[i] = windowType switch
            {
                WindowType.Hann => 0.5f * (1.0f - MathF.Cos(2.0f * MathF.PI * n / N)),
                WindowType.Hamming => 0.54f - 0.46f * MathF.Cos(2.0f * MathF.PI * n / N),
                WindowType.Blackman => 0.42f - 0.5f * MathF.Cos(2.0f * MathF.PI * n / N) +
                                       0.08f * MathF.Cos(4.0f * MathF.PI * n / N),
                WindowType.Rectangular => 1.0f,
                _ => 1.0f
            };
        }

        return window;
    }

    /// <summary>
    /// Computes power spectrum from audio frames using FFT.
    /// Note: This is a simplified implementation. For production, use a proper FFT library like MathNet.Numerics.
    /// </summary>
    public static float[,] ComputePowerSpectrum(
        float[][] frames,
        int fftSize,
        float[] window)
    {
        int numFrames = frames.Length;
        int numFreqs = fftSize / 2 + 1;
        var powerSpectrum = new float[numFrames, numFreqs];

        for (int f = 0; f < numFrames; f++)
        {
            var frame = frames[f];

            // Apply window
            var windowed = new float[fftSize];
            for (int i = 0; i < Math.Min(frame.Length, window.Length); i++)
            {
                windowed[i] = frame[i] * window[i];
            }

            // Compute FFT (simplified - in production use proper FFT)
            var spectrum = SimpleDft(windowed);

            // Compute power spectrum (magnitude squared)
            for (int i = 0; i < numFreqs; i++)
            {
                float real = spectrum[i * 2];
                float imag = spectrum[i * 2 + 1];
                powerSpectrum[f, i] = real * real + imag * imag;
            }
        }

        return powerSpectrum;
    }

    /// <summary>
    /// Simplified DFT for demonstration. In production, use FFTSharp or MathNet.Numerics.
    /// </summary>
    private static float[] SimpleDft(float[] input)
    {
        int n = input.Length;
        var result = new float[n * 2]; // Complex output (real, imag pairs)

        for (int k = 0; k < n / 2 + 1; k++)
        {
            float real = 0.0f;
            float imag = 0.0f;

            for (int t = 0; t < n; t++)
            {
                float angle = -2.0f * MathF.PI * k * t / n;
                real += input[t] * MathF.Cos(angle);
                imag += input[t] * MathF.Sin(angle);
            }

            result[k * 2] = real;
            result[k * 2 + 1] = imag;
        }

        return result;
    }

    /// <summary>
    /// Simple energy-based Voice Activity Detection.
    /// </summary>
    /// <param name="audio">Audio samples</param>
    /// <param name="frameSize">Frame size in samples</param>
    /// <param name="hopSize">Hop size in samples</param>
    /// <param name="energyThreshold">Energy threshold (0-1 range, default 0.02)</param>
    /// <returns>Boolean array indicating voice activity per frame</returns>
    public static bool[] VoiceActivityDetection(
        ReadOnlySpan<float> audio,
        int frameSize,
        int hopSize,
        float energyThreshold = 0.02f)
    {
        int numFrames = (audio.Length - frameSize) / hopSize + 1;
        var voiceActivity = new bool[numFrames];

        for (int i = 0; i < numFrames; i++)
        {
            int start = i * hopSize;
            var frame = audio.Slice(start, Math.Min(frameSize, audio.Length - start));

            // Calculate frame energy (RMS)
            float energy = AudioBufferUtils.CalculateRMS(frame);

            voiceActivity[i] = energy > energyThreshold;
        }

        return voiceActivity;
    }

    /// <summary>
    /// Computes delta features (first-order derivatives).
    /// </summary>
    public static float[,] ComputeDeltas(float[,] features, int width = 2)
    {
        int numFrames = features.GetLength(0);
        int numFeatures = features.GetLength(1);
        var deltas = new float[numFrames, numFeatures];

        float denominator = 2.0f * width * (width + 1) * (2 * width + 1) / 3.0f;

        for (int t = 0; t < numFrames; t++)
        {
            for (int f = 0; f < numFeatures; f++)
            {
                float sum = 0.0f;

                for (int d = 1; d <= width; d++)
                {
                    int tPlus = Math.Min(t + d, numFrames - 1);
                    int tMinus = Math.Max(t - d, 0);
                    sum += d * (features[tPlus, f] - features[tMinus, f]);
                }

                deltas[t, f] = sum / denominator;
            }
        }

        return deltas;
    }

    /// <summary>
    /// Applies mean subtraction and variance normalization with running statistics.
    /// </summary>
    public class RunningNormalizer
    {
        private readonly int _numFeatures;
        private float[] _runningMean;
        private float[] _runningVariance;
        private long _count;

        public RunningNormalizer(int numFeatures)
        {
            _numFeatures = numFeatures;
            _runningMean = new float[numFeatures];
            _runningVariance = new float[numFeatures];
            _count = 0;
        }

        /// <summary>
        /// Updates running statistics with new features.
        /// </summary>
        public void Update(float[,] features)
        {
            int numFrames = features.GetLength(0);

            for (int j = 0; j < _numFeatures; j++)
            {
                for (int i = 0; i < numFrames; i++)
                {
                    float x = features[i, j];
                    _count++;

                    float delta = x - _runningMean[j];
                    _runningMean[j] += delta / _count;

                    float delta2 = x - _runningMean[j];
                    _runningVariance[j] += delta * delta2;
                }
            }
        }

        /// <summary>
        /// Normalizes features using running statistics.
        /// </summary>
        public void Normalize(float[,] features, float epsilon = 1e-8f)
        {
            int numFrames = features.GetLength(0);

            for (int i = 0; i < numFrames; i++)
            {
                for (int j = 0; j < _numFeatures; j++)
                {
                    float variance = _runningVariance[j] / (_count - 1);
                    float std = MathF.Sqrt(variance + epsilon);
                    features[i, j] = (features[i, j] - _runningMean[j]) / std;
                }
            }
        }

        public void Reset()
        {
            Array.Clear(_runningMean);
            Array.Clear(_runningVariance);
            _count = 0;
        }
    }

    /// <summary>
    /// Clears the mel filterbank cache.
    /// </summary>
    public static void ClearCache()
    {
        lock (CacheLock)
        {
            MelFilterbankCache.Clear();
        }
    }
}
