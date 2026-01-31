using System.Runtime.CompilerServices;
using NAudio.Dsp;

namespace NeuralCodecs.Onnx.Modules.Qwen3TTS;

/// <summary>
/// Configuration for mel spectrogram computation.
/// Matches Qwen3-TTS Python/Rust implementation (Slaney scale, librosa-compatible).
/// </summary>
public readonly struct MelSpecConfig
{
    /// <summary>Sample rate in Hz (default: 24000)</summary>
    public int SampleRate { get; init; }
    
    /// <summary>FFT size (default: 1024)</summary>
    public int NFft { get; init; }
    
    /// <summary>Hop length in samples (default: 256)</summary>
    public int HopLength { get; init; }
    
    /// <summary>Window length in samples (default: 1024)</summary>
    public int WinLength { get; init; }
    
    /// <summary>Number of mel frequency bins (default: 128)</summary>
    public int NMels { get; init; }
    
    /// <summary>Minimum frequency in Hz (default: 0.0)</summary>
    public float Fmin { get; init; }
    
    /// <summary>Maximum frequency in Hz (default: 12000.0)</summary>
    public float Fmax { get; init; }

    /// <summary>
    /// Creates a MelSpecConfig with default values matching Qwen3-TTS speaker encoder.
    /// </summary>
    public static MelSpecConfig Default => new()
    {
        SampleRate = 24000,
        NFft = 1024,
        HopLength = 256,
        WinLength = 1024,
        NMels = 128,
        Fmin = 0.0f,
        Fmax = 12000.0f
    };
}

/// <summary>
/// Mel spectrogram computation using Slaney mel scale (librosa-compatible).
/// Ported from Qwen3-TTS-ONNX-Rust/src/audio/mel.rs.
/// </summary>
public static class MelSpectrogram
{
    private const float LOG_FLOOR = 1e-5f;

    // Slaney mel scale constants (matches librosa default)
    private const float F_SP = 200.0f / 3.0f;
    private const float MIN_LOG_HZ = 1000.0f;
    private static readonly float MIN_LOG_MEL = (MIN_LOG_HZ - 0.0f) / F_SP;
    private static readonly float LOG_STEP = MathF.Log(6.4f) / 27.0f;

    /// <summary>
    /// Computes log-mel spectrogram from audio samples.
    /// </summary>
    /// <param name="audio">Audio samples (mono, normalized to [-1, 1])</param>
    /// <param name="config">Mel spectrogram configuration</param>
    /// <returns>Log-mel spectrogram as [n_mels, n_frames] array</returns>
    public static float[,] Compute(ReadOnlySpan<float> audio, MelSpecConfig config)
    {
        // Create Hann window and center-pad to FFT size if needed
        var rawWindow = CreateHannWindow(config.WinLength);
        var window = PadCenter(rawWindow, config.NFft);
        
        // Create mel filterbank
        var melFilterbank = CreateMelFilterbank(
            config.NMels,
            config.NFft,
            config.SampleRate,
            config.Fmin,
            config.Fmax);

        // Pad audio with reflection padding (matches librosa's "center" padding)
        // Rust: (n_fft - hop_length) / 2
        int padLength = (config.NFft - config.HopLength) / 2;
        var padded = ReflectPad(audio, padLength);

        // Calculate number of frames
        int numFrames = (padded.Length - config.NFft) / config.HopLength + 1;
        if (numFrames <= 0)
        {
            return new float[config.NMels, 0];
        }

        // Compute STFT magnitude
        int numFreqs = config.NFft / 2 + 1;
        var magSpec = new float[numFrames, numFreqs];

        // Pre-allocate buffers for FFT
        var fftBuffer = new Complex[config.NFft];

        for (int frame = 0; frame < numFrames; frame++)
        {
            int start = frame * config.HopLength;

            // Apply window and copy to FFT buffer
            for (int i = 0; i < config.NFft; i++)
            {
                int sampleIdx = start + i;
                float sample = sampleIdx < padded.Length ? padded[sampleIdx] : 0.0f;
                float windowed = sample * window[i];
                fftBuffer[i].X = windowed;
                fftBuffer[i].Y = 0;
            }

            // Compute FFT using NAudio's FFT
            FastFourierTransform.FFT(true, (int)Math.Log2(config.NFft), fftBuffer);

            // Compute magnitude spectrum (not power) to match Rust implementation
            // Rust uses: magnitude = sqrt(re^2 + im^2 + 1e-9)
            // NAudio FFT output is scaled, need to adjust
            float scale = config.NFft;
            for (int k = 0; k < numFreqs; k++)
            {
                float real = fftBuffer[k].X * scale;
                float imag = fftBuffer[k].Y * scale;
                // Magnitude with epsilon for numerical stability (matches Rust)
                magSpec[frame, k] = MathF.Sqrt(real * real + imag * imag + 1e-9f);
            }
        }

        // Apply mel filterbank and log compression
        var melSpec = new float[config.NMels, numFrames];
        for (int frame = 0; frame < numFrames; frame++)
        {
            for (int mel = 0; mel < config.NMels; mel++)
            {
                float sum = 0.0f;
                for (int k = 0; k < numFreqs; k++)
                {
                    sum += magSpec[frame, k] * melFilterbank[mel, k];
                }
                // Log compression with floor
                melSpec[mel, frame] = MathF.Log(MathF.Max(sum, LOG_FLOOR));
            }
        }

        return melSpec;
    }

    /// <summary>
    /// Converts frequency (Hz) to mel scale using Slaney formula.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HzToMel(float hz)
    {
        // Slaney scale: linear below 1000 Hz, logarithmic above
        if (hz < MIN_LOG_HZ)
        {
            return (hz - 0.0f) / F_SP;
        }
        return MIN_LOG_MEL + MathF.Log(hz / MIN_LOG_HZ) / LOG_STEP;
    }

    /// <summary>
    /// Converts mel scale to frequency (Hz) using Slaney formula.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float MelToHz(float mel)
    {
        if (mel < MIN_LOG_MEL)
        {
            return 0.0f + F_SP * mel;
        }
        return MIN_LOG_HZ * MathF.Exp(LOG_STEP * (mel - MIN_LOG_MEL));
    }

    /// <summary>
    /// Creates a Hann window of specified length.
    /// </summary>
    public static float[] CreateHannWindow(int length)
    {
        var window = new float[length];
        for (int i = 0; i < length; i++)
        {
            // Periodic Hann window: 0.5 * (1 - cos(2*pi*n/N))
            window[i] = 0.5f * (1.0f - MathF.Cos(2.0f * MathF.PI * i / length));
        }
        return window;
    }

    /// <summary>
    /// Center-pads a window to the target size (matches librosa/Rust pad_center).
    /// </summary>
    private static float[] PadCenter(float[] window, int size)
    {
        if (window.Length >= size)
        {
            // Truncate if window is larger
            var result = new float[size];
            Array.Copy(window, result, size);
            return result;
        }

        // Center-pad with zeros
        var padded = new float[size];
        int left = (size - window.Length) / 2;
        Array.Copy(window, 0, padded, left, window.Length);
        return padded;
    }

    /// <summary>
    /// Creates mel filterbank matrix with Slaney normalization.
    /// </summary>
    /// <returns>Filterbank matrix [n_mels, n_fft/2 + 1]</returns>
    public static float[,] CreateMelFilterbank(int nMels, int nFft, int sampleRate, float fmin, float fmax)
    {
        int numFreqs = nFft / 2 + 1;
        var filterbank = new float[nMels, numFreqs];

        // Compute mel points evenly spaced in mel scale
        float melMin = HzToMel(fmin);
        float melMax = HzToMel(fmax);
        var melPoints = new float[nMels + 2];
        float melStep = (melMax - melMin) / (nMels + 1);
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

        // Create triangular filters with Slaney normalization
        for (int m = 0; m < nMels; m++)
        {
            float left = hzPoints[m];
            float center = hzPoints[m + 1];
            float right = hzPoints[m + 2];

            // Slaney normalization: 2 / (right - left)
            float norm = 2.0f / (right - left);

            for (int k = 0; k < numFreqs; k++)
            {
                float freq = (float)k * sampleRate / nFft;
                float weight = 0.0f;

                if (freq >= left && freq <= center)
                {
                    // Rising slope
                    weight = (freq - left) / (center - left);
                }
                else if (freq > center && freq <= right)
                {
                    // Falling slope
                    weight = (right - freq) / (right - center);
                }

                filterbank[m, k] = weight * norm;
            }
        }

        return filterbank;
    }

    /// <summary>
    /// Applies reflection padding to audio.
    /// </summary>
    private static float[] ReflectPad(ReadOnlySpan<float> audio, int padLength)
    {
        int len = audio.Length;
        var padded = new float[len + 2 * padLength];

        // Left reflection padding
        for (int i = 0; i < padLength; i++)
        {
            int srcIdx = padLength - i;
            if (srcIdx >= len) srcIdx = len - 1;
            if (srcIdx < 0) srcIdx = 0;
            padded[i] = audio[srcIdx];
        }

        // Original audio
        audio.CopyTo(padded.AsSpan(padLength));

        // Right reflection padding
        for (int i = 0; i < padLength; i++)
        {
            int srcIdx = len - 2 - i;
            if (srcIdx < 0) srcIdx = 0;
            padded[len + padLength + i] = audio[srcIdx];
        }

        return padded;
    }
}
