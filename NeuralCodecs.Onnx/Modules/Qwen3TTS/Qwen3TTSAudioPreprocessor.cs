using NAudio.Wave;
using NAudio.Wave.SampleProviders;

namespace NeuralCodecs.Onnx.Modules.Qwen3TTS;

/// <summary>
/// Audio preprocessing utilities for Qwen3-TTS.
/// Provides WAV I/O and resampling using NAudio.
/// Ported from Qwen3-TTS-ONNX-Rust/src/audio/.
/// </summary>
public static class Qwen3TTSAudioPreprocessor
{
    /// <summary>
    /// Default sample rate for Qwen3-TTS (24kHz).
    /// </summary>
    public const int DefaultSampleRate = 24000;

    /// <summary>
    /// Loads a WAV file and converts to mono float32 samples.
    /// </summary>
    /// <param name="path">Path to the WAV file</param>
    /// <returns>Tuple of (samples, sample_rate)</returns>
    public static (float[] Samples, int SampleRate) LoadWavMono(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Audio file not found: {path}");

        using var reader = new WaveFileReader(path);
        var format = reader.WaveFormat;

        // Convert to IEEE float samples
        var sampleProvider = reader.ToSampleProvider();

        // Convert to mono if stereo
        if (format.Channels > 1)
        {
            sampleProvider = sampleProvider.ToMono();
        }

        // Read all samples
        var samples = new List<float>();
        var buffer = new float[4096];
        int read;
        while ((read = sampleProvider.Read(buffer.AsSpan())) > 0)
        {
            for (int i = 0; i < read; i++)
            {
                samples.Add(buffer[i]);
            }
        }

        return (samples.ToArray(), format.SampleRate);
    }

    /// <summary>
    /// Loads a WAV file and resamples to target sample rate.
    /// </summary>
    /// <param name="path">Path to the WAV file</param>
    /// <param name="targetSampleRate">Target sample rate (default: 24000)</param>
    /// <returns>Resampled mono audio samples</returns>
    public static float[] LoadAndResample(string path, int targetSampleRate = DefaultSampleRate)
    {
        var (samples, sampleRate) = LoadWavMono(path);

        if (sampleRate == targetSampleRate)
            return samples;

        return Resample(samples, sampleRate, targetSampleRate);
    }

    /// <summary>
    /// Resamples audio using NAudio's WDL resampler.
    /// </summary>
    /// <param name="samples">Input audio samples</param>
    /// <param name="sourceSampleRate">Source sample rate</param>
    /// <param name="targetSampleRate">Target sample rate</param>
    /// <returns>Resampled audio samples</returns>
    public static float[] Resample(float[] samples, int sourceSampleRate, int targetSampleRate)
    {
        if (sourceSampleRate == targetSampleRate)
            return samples;

        // Use NAudio's WDL resampler directly
        var waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sourceSampleRate, 1);
        var sampleProvider = new FloatArraySampleProvider(waveFormat, samples);
        var resampler = new WdlResamplingSampleProvider(sampleProvider, targetSampleRate);

        // Calculate output length
        var outputLength = (int)((long)samples.Length * targetSampleRate / sourceSampleRate);
        var output = new float[outputLength];
        resampler.Read(output.AsSpan());

        return output;
    }

    /// <summary>
    /// Simple sample provider that wraps a float array.
    /// </summary>
    private class FloatArraySampleProvider : ISampleProvider
    {
        private readonly float[] _samples;
        private int _position;

        public WaveFormat WaveFormat { get; }

        public FloatArraySampleProvider(WaveFormat waveFormat, float[] samples)
        {
            WaveFormat = waveFormat;
            _samples = samples;
            _position = 0;
        }

        public int Read(float[] buffer, int offset, int count)
        {
            return Read(buffer.AsSpan(offset, count));
        }

        public int Read(Span<float> buffer)
        {
            int available = _samples.Length - _position;
            int toRead = Math.Min(available, buffer.Length);
            if (toRead <= 0) return 0;

            _samples.AsSpan(_position, toRead).CopyTo(buffer);
            _position += toRead;
            return toRead;
        }
    }

    /// <summary>
    /// Saves audio samples to a WAV file.
    /// </summary>
    /// <param name="path">Output file path</param>
    /// <param name="samples">Audio samples</param>
    /// <param name="sampleRate">Sample rate (default: 24000)</param>
    public static void SaveWav(string path, float[] samples, int sampleRate = DefaultSampleRate)
    {
        var waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);
        using var writer = new WaveFileWriter(path, waveFormat);
        writer.WriteSamples(samples, 0, samples.Length);
    }

    /// <summary>
    /// Saves audio samples as 16-bit PCM WAV file.
    /// </summary>
    /// <param name="path">Output file path</param>
    /// <param name="samples">Audio samples (normalized to [-1, 1])</param>
    /// <param name="sampleRate">Sample rate (default: 24000)</param>
    public static void SaveWavPcm16(string path, float[] samples, int sampleRate = DefaultSampleRate)
    {
        var waveFormat = new WaveFormat(sampleRate, 16, 1);
        using var writer = new WaveFileWriter(path, waveFormat);

        // Convert float to 16-bit PCM
        var buffer = new byte[samples.Length * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            // Clamp and convert to short
            float sample = Math.Clamp(samples[i], -1.0f, 1.0f);
            short pcmSample = (short)(sample * 32767.0f);
            buffer[i * 2] = (byte)(pcmSample & 0xFF);
            buffer[i * 2 + 1] = (byte)((pcmSample >> 8) & 0xFF);
        }

        writer.Write(buffer, 0, buffer.Length);
    }

    /// <summary>
    /// Normalizes audio to have peak amplitude of 1.0.
    /// </summary>
    /// <param name="samples">Audio samples</param>
    /// <returns>Normalized audio samples</returns>
    public static float[] Normalize(float[] samples)
    {
        float maxAbs = 0.0f;
        foreach (var s in samples)
        {
            float abs = MathF.Abs(s);
            if (abs > maxAbs) maxAbs = abs;
        }

        if (maxAbs < 1e-8f)
            return samples;

        var normalized = new float[samples.Length];
        float scale = 1.0f / maxAbs;
        for (int i = 0; i < samples.Length; i++)
        {
            normalized[i] = samples[i] * scale;
        }

        return normalized;
    }

    /// <summary>
    /// Computes mel spectrogram from audio file for speaker encoder.
    /// </summary>
    /// <param name="audioPath">Path to audio file</param>
    /// <param name="config">Mel spectrogram configuration (optional, uses default if null)</param>
    /// <returns>Mel spectrogram as [n_mels, n_frames] array</returns>
    public static float[,] ComputeMelFromFile(string audioPath, MelSpecConfig? config = null)
    {
        var cfg = config ?? MelSpecConfig.Default;
        var samples = LoadAndResample(audioPath, cfg.SampleRate);
        return MelSpectrogram.Compute(samples, cfg);
    }

    /// <summary>
    /// Prepares mel spectrogram tensor for speaker encoder ONNX model.
    /// Transposes from [n_mels, n_frames] to [1, n_frames, n_mels] for batch inference.
    /// </summary>
    /// <param name="melSpec">Mel spectrogram [n_mels, n_frames]</param>
    /// <returns>Tensor shaped [1, n_frames, n_mels]</returns>
    public static float[] PrepareMelForOnnx(float[,] melSpec)
    {
        int nMels = melSpec.GetLength(0);
        int nFrames = melSpec.GetLength(1);

        // Output shape: [1, n_frames, n_mels]
        var tensor = new float[1 * nFrames * nMels];

        for (int frame = 0; frame < nFrames; frame++)
        {
            for (int mel = 0; mel < nMels; mel++)
            {
                tensor[frame * nMels + mel] = melSpec[mel, frame];
            }
        }

        return tensor;
    }

    /// <summary>
    /// Pads or truncates audio to a specific length.
    /// </summary>
    /// <param name="samples">Input audio samples</param>
    /// <param name="targetLength">Target length in samples</param>
    /// <param name="paddingValue">Value to use for padding (default: 0.0)</param>
    /// <returns>Padded or truncated audio</returns>
    public static float[] PadOrTruncate(float[] samples, int targetLength, float paddingValue = 0.0f)
    {
        if (samples.Length == targetLength)
            return samples;

        var result = new float[targetLength];
        if (samples.Length > targetLength)
        {
            // Truncate
            Array.Copy(samples, result, targetLength);
        }
        else
        {
            // Pad
            Array.Copy(samples, result, samples.Length);
            for (int i = samples.Length; i < targetLength; i++)
            {
                result[i] = paddingValue;
            }
        }

        return result;
    }
}
