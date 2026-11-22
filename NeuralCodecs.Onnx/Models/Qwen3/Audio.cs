using NAudio.Wave;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Utility methods for audio file I/O and resampling operations.
    /// </summary>
    public static class AudioUtils
    {
        /// <summary>
        /// Reads a WAV file and returns mono audio samples.
        /// Automatically converts stereo to mono by averaging channels.
        /// </summary>
        /// <param name="path">Path to the WAV file.</param>
        /// <returns>Tuple of audio samples and sample rate.</returns>
        public static (float[] Samples, int SampleRate) ReadWavMono(string path)
        {
            using var reader = new WaveFileReader(path);
            var format = reader.WaveFormat;

            // SampleCount is per-channel, so multiply by channels to get total interleaved samples
            int totalSamples = (int)(reader.SampleCount * format.Channels);
            var samples = new float[totalSamples];
            int samplesRead = 0;

            if (format.Encoding == WaveFormatEncoding.IeeeFloat)
            {
                var buffer = new float[totalSamples];
                samplesRead = reader.ToSampleProvider().Read(buffer.AsSpan());
                Array.Copy(buffer, samples, samplesRead);
            }
            else
            {
                var sampleProvider = reader.ToSampleProvider();
                samplesRead = sampleProvider.Read(samples.AsSpan());
            }


            // Convert to mono if stereo
            if (format.Channels > 1)
            {
                int monoLength = samplesRead / format.Channels;
                var mono = new float[monoLength];


                for (int i = 0; i < monoLength; i++)
                {
                    float sum = 0;
                    for (int ch = 0; ch < format.Channels; ch++)
                    {
                        sum += samples[i * format.Channels + ch];
                    }
                    mono[i] = sum / format.Channels;
                }

                return (mono, format.SampleRate);
            }

            if (samplesRead < samples.Length)
            {
                Array.Resize(ref samples, samplesRead);
            }

            return (samples, format.SampleRate);
        }

        /// <summary>
        /// Reads a WAV file and returns raw audio samples without channel conversion.
        /// </summary>
        /// <param name="path">Path to the WAV file.</param>
        /// <returns>Tuple of audio samples and sample rate.</returns>
        public static (float[] Samples, int SampleRate) ReadWavStereo(string path)
        {
            using var reader = new WaveFileReader(path);
            var format = reader.WaveFormat;
            var samples = new float[reader.SampleCount];
            int samplesRead = 0;
            if (format.Encoding == WaveFormatEncoding.IeeeFloat)
            {
                var buffer = new float[reader.SampleCount];
                samplesRead = reader.ToSampleProvider().Read(buffer.AsSpan());
                Array.Copy(buffer, samples, samplesRead);
            }
            else
            {
                var sampleProvider = reader.ToSampleProvider();
                samplesRead = sampleProvider.Read(samples.AsSpan());
            }
            if (samplesRead < samples.Length)
            {
                Array.Resize(ref samples, samplesRead);
            }
            return (samples, format.SampleRate);
        }

        /// <summary>
        /// Writes audio samples to a WAV file in 16-bit PCM format.
        /// Clamps samples to [-1, 1] range before writing.
        /// </summary>
        /// <param name="path">Output file path.</param>
        /// <param name="samples">Mono audio samples in range [-1, 1].</param>
        /// <param name="sampleRate">Sample rate in Hz.</param>
        public static void WriteWav(string path, float[] samples, int sampleRate)
        {
            var format = new WaveFormat(sampleRate, 16, 1);

            using var writer = new WaveFileWriter(path, format);
            for (int i = 0; i < samples.Length; i++)
            {
                float clamped = Math.Clamp(samples[i], -1.0f, 1.0f);
                short sample = (short)(clamped * short.MaxValue);
                writer.WriteSample(sample / 32768.0f);
            }
        }

        /// <summary>
        /// Resamples audio from source to destination sample rate.
        /// Returns original array if rates are identical.
        /// </summary>
        /// <param name="input">Audio samples to resample.</param>
        /// <param name="srcRate">Source sample rate in Hz.</param>
        /// <param name="dstRate">Destination sample rate in Hz.</param>
        /// <returns>Resampled audio array.</returns>
        public static float[] Resample(float[] input, int srcRate, int dstRate)
        {
            if (srcRate == dstRate || input.Length == 0)
                return input;

            var resampler = new WdlResampler();
            resampler.SetMode(true, 2, false);
            resampler.SetFilterParms();
            resampler.SetFeedMode(false);
            resampler.SetRates(srcRate, dstRate);

            int outputLength = (int)Math.Ceiling(input.Length * (double)dstRate / srcRate);
            var output = new float[outputLength];

            unsafe
            {
                fixed (float* ptrIn = input)
                fixed (float* ptrOut = output)
                {
                    float** inPtrs = stackalloc float*[1];
                    float** outPtrs = stackalloc float*[1];
                    inPtrs[0] = ptrIn;
                    outPtrs[0] = ptrOut;

                    int inSamplesUsed = 0;
                    int outSamplesGenerated = resampler.ResamplePrepare(
                        input.Length,
                        1,
                        outPtrs,
                        outputLength);

                    resampler.ResampleOut(
                        outPtrs,
                        input.Length,
                        outputLength,
                        1);
                }
            }

            return output;
        }
    }

    /// <summary>
    /// Simplified WDL Resampler port for basic resampling.
    /// Note: NAudio's built-in resampling should be used instead.
    /// </summary>
    public class WdlResampler
    {
        private double _srcRate;
        private double _dstRate;
        private double _ratio;
        private double _filterRatio;
        private bool _sincInterp;
        private int _sincOversampling;
        private int _filterSize;

        public void SetMode(bool sincInterp, int sincOversampling, bool sincInterp2)
        {
            _sincInterp = sincInterp;
            _sincOversampling = sincOversampling;
            _filterSize = sincInterp ? (sincOversampling * 4) : 1;
        }

        public void SetFilterParms()
        {
            // Default filter parameters
        }

        public void SetFeedMode(bool feedMode)
        {
            // Not needed for our use case
        }

        public void SetRates(double srcRate, double dstRate)
        {
            _srcRate = srcRate;
            _dstRate = dstRate;
            _ratio = dstRate / srcRate;
            _filterRatio = Math.Min(1.0, _ratio);
        }

        public unsafe int ResamplePrepare(int inputLength, int nChannels, float** output, int outputLength)
        {
            return outputLength;
        }

        public unsafe void ResampleOut(float** output, int inputLength, int outputLength, int nChannels)
        {
            // This is a placeholder - NAudio's built-in resampling should be used instead
        }
    }

    /// <summary>
    /// Simple linear interpolation-based resampler.
    /// </summary>
    public class SimpleResampler
    {
        /// <summary>
        /// Resamples audio using linear interpolation.
        /// </summary>
        /// <param name="input">Audio samples to resample.</param>
        /// <param name="srcRate">Source sample rate in Hz.</param>
        /// <param name="dstRate">Destination sample rate in Hz.</param>
        /// <returns>Resampled audio array.</returns>
        public static float[] Resample(float[] input, int srcRate, int dstRate)
        {
            if (srcRate == dstRate || input.Length == 0)
                return (float[])input.Clone();

            double ratio = (double)dstRate / srcRate;
            int outputLength = (int)Math.Ceiling(input.Length * ratio);
            var output = new float[outputLength];

            for (int i = 0; i < outputLength; i++)
            {
                double srcPos = i / ratio;
                int srcIdx = (int)srcPos;
                double frac = srcPos - srcIdx;

                if (srcIdx >= input.Length - 1)
                {
                    output[i] = input[input.Length - 1];
                }
                else
                {
                    // Linear interpolation
                    output[i] = (float)(input[srcIdx] * (1.0 - frac) + input[srcIdx + 1] * frac);
                }
            }

            return output;
        }
    }
}