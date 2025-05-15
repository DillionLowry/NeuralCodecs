using Microsoft.ML.OnnxRuntime;
using System.Numerics;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Defines the type of window function to apply.
    /// </summary>
    public enum WindowType
    {
        Hann,
        Hamming,
        Blackman,
        Rectangular
    }

    /// <summary>
    /// Provides audio preprocessing utilities specifically designed for ONNX model inputs.
    /// </summary>
    public class OnnxAudioPreprocessor
    {
        private readonly int _sampleRate;
        private readonly int _fftSize;
        private readonly int _hopSize;
        private readonly int _melBins;
        private readonly float _minFreq;
        private readonly float _maxFreq;

        /// <summary>
        /// Initializes a new instance of the <see cref="OnnxAudioPreprocessor"/> class.
        /// </summary>
        /// <param name="sampleRate">The sample rate of the audio.</param>
        /// <param name="fftSize">The FFT size for spectral analysis. Defaults to 2048.</param>
        /// <param name="hopSize">The hop size for windowing. Defaults to 512.</param>
        /// <param name="melBins">The number of mel-scale bins. Defaults to 80.</param>
        /// <param name="minFreq">The minimum frequency for mel-scale. Defaults to 0.</param>
        /// <param name="maxFreq">The maximum frequency for mel-scale. Defaults to sample_rate/2.</param>
        public OnnxAudioPreprocessor(int sampleRate, int fftSize = 2048, int hopSize = 512, int melBins = 80, float minFreq = 0f, float? maxFreq = null)
        {
            _sampleRate = sampleRate;
            _fftSize = fftSize;
            _hopSize = hopSize;
            _melBins = melBins;
            _minFreq = minFreq;
            _maxFreq = maxFreq ?? sampleRate / 2f;
        }

        /// <summary>
        /// Preprocesses raw audio to a named ONNX value with proper normalization.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <param name="inputName">The name of the input tensor.</param>
        /// <param name="normalize">Whether to normalize the audio to [-1, 1] range.</param>
        /// <returns>A named ONNX value containing the preprocessed audio.</returns>
        public NamedOnnxValue PreprocessAudio(float[] audio, string inputName, bool normalize = true)
        {
            var processedAudio = normalize ? NormalizeAudio(audio) : audio;
            var shape = new int[] { 1, 1, processedAudio.Length }; // [batch, channels, samples]
            return OnnxTensorConverter.ToNamedOnnxValue(inputName, processedAudio, shape);
        }

        /// <summary>
        /// Applies windowing to audio data for frame-based processing.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <param name="windowSize">The size of each window.</param>
        /// <param name="hopSize">The hop size between windows.</param>
        /// <param name="inputName">The name of the input tensor.</param>
        /// <param name="windowType">The type of window to apply.</param>
        /// <returns>A named ONNX value containing the windowed audio frames.</returns>
        public NamedOnnxValue ApplyWindowing(float[] audio, int windowSize, int hopSize, string inputName, WindowType windowType = WindowType.Hann)
        {
            var window = CreateWindow(windowSize, windowType);
            var frames = CreateFrames(audio, windowSize, hopSize);
            
            // Apply window to each frame
            for (int i = 0; i < frames.GetLength(0); i++)
            {
                for (int j = 0; j < windowSize; j++)
                {
                    frames[i, j] *= window[j];
                }
            }

            // Flatten for ONNX: [batch, frames, window_size]
            var flatFrames = new float[frames.GetLength(0) * frames.GetLength(1)];
            Buffer.BlockCopy(frames, 0, flatFrames, 0, flatFrames.Length * sizeof(float));
            
            var shape = new int[] { 1, frames.GetLength(0), frames.GetLength(1) };
            return OnnxTensorConverter.ToNamedOnnxValue(inputName, flatFrames, shape);
        }

        /// <summary>
        /// Converts audio to mel-scale spectrogram for TTS and other applications.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <param name="inputName">The name of the input tensor.</param>
        /// <param name="logScale">Whether to apply logarithmic scaling.</param>
        /// <returns>A named ONNX value containing the mel spectrogram.</returns>
        public NamedOnnxValue ToMelSpectrogram(float[] audio, string inputName, bool logScale = true)
        {
            var spectrogram = ComputeSpectrogram(audio);
            var melSpectrogram = ApplyMelFilterBank(spectrogram);
            
            if (logScale)
            {
                for (int i = 0; i < melSpectrogram.GetLength(0); i++)
                {
                    for (int j = 0; j < melSpectrogram.GetLength(1); j++)
                    {
                        melSpectrogram[i, j] = MathF.Log(Math.Max(melSpectrogram[i, j], 1e-10f));
                    }
                }
            }

            // Flatten for ONNX: [batch, mel_bins, time_frames]
            var flatMel = new float[melSpectrogram.GetLength(0) * melSpectrogram.GetLength(1)];
            Buffer.BlockCopy(melSpectrogram, 0, flatMel, 0, flatMel.Length * sizeof(float));
            
            var shape = new int[] { 1, melSpectrogram.GetLength(0), melSpectrogram.GetLength(1) };
            return OnnxTensorConverter.ToNamedOnnxValue(inputName, flatMel, shape);
        }

        /// <summary>
        /// Postprocesses audio output from ONNX models.
        /// </summary>
        /// <param name="output">The ONNX output value.</param>
        /// <param name="expectedLength">The expected length of the output audio.</param>
        /// <param name="denormalize">Whether to denormalize from [-1, 1] range.</param>
        /// <returns>The postprocessed audio waveform.</returns>
        public float[] PostprocessAudio(OrtValue output, int expectedLength, bool denormalize = false)
        {
            var audio = OnnxTensorConverter.FromOnnxValue(output);
            
            // Trim or pad to expected length
            if (audio.Length != expectedLength)
            {
                if (audio.Length > expectedLength)
                {
                    var trimmed = new float[expectedLength];
                    Array.Copy(audio, trimmed, expectedLength);
                    audio = trimmed;
                }
                else
                {
                    var padded = new float[expectedLength];
                    Array.Copy(audio, padded, audio.Length);
                    audio = padded;
                }
            }

            if (denormalize)
            {
                audio = DenormalizeAudio(audio);
            }

            return audio;
        }

        /// <summary>
        /// Resamples audio to a target sample rate using linear interpolation.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <param name="sourceSampleRate">The source sample rate.</param>
        /// <param name="targetSampleRate">The target sample rate.</param>
        /// <param name="inputName">The name of the input tensor.</param>
        /// <returns>A named ONNX value containing the resampled audio.</returns>
        public NamedOnnxValue ResampleAudio(float[] audio, int sourceSampleRate, int targetSampleRate, string inputName)
        {
            if (sourceSampleRate == targetSampleRate)
            {
                return PreprocessAudio(audio, inputName);
            }

            var ratio = (double)targetSampleRate / sourceSampleRate;
            var outputLength = (int)(audio.Length * ratio);
            var resampled = new float[outputLength];

            for (int i = 0; i < outputLength; i++)
            {
                var sourceIndex = i / ratio;
                var lowerIndex = (int)Math.Floor(sourceIndex);
                var upperIndex = Math.Min(lowerIndex + 1, audio.Length - 1);
                var fraction = sourceIndex - lowerIndex;

                resampled[i] = audio[lowerIndex] * (1 - (float)fraction) + audio[upperIndex] * (float)fraction;
            }

            return PreprocessAudio(resampled, inputName, normalize: false);
        }

        /// <summary>
        /// Applies gain adjustment to audio.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <param name="gainDb">The gain adjustment in decibels.</param>
        /// <param name="inputName">The name of the input tensor.</param>
        /// <returns>A named ONNX value containing the gain-adjusted audio.</returns>
        public NamedOnnxValue ApplyGain(float[] audio, float gainDb, string inputName)
        {
            var gainLinear = MathF.Pow(10, gainDb / 20f);
            var adjustedAudio = audio.Select(sample => sample * gainLinear).ToArray();
            return PreprocessAudio(adjustedAudio, inputName, normalize: false);
        }

        /// <summary>
        /// Removes silence from the beginning and end of audio.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <param name="threshold">The silence threshold (0-1).</param>
        /// <param name="inputName">The name of the input tensor.</param>
        /// <returns>A named ONNX value containing the trimmed audio.</returns>
        public NamedOnnxValue TrimSilence(float[] audio, float threshold, string inputName)
        {
            int start = 0, end = audio.Length - 1;

            // Find start of non-silence
            while (start < audio.Length && Math.Abs(audio[start]) < threshold)
                start++;

            // Find end of non-silence
            while (end >= 0 && Math.Abs(audio[end]) < threshold)
                end--;

            if (start >= end)
            {
                // All silence - return minimal audio
                return PreprocessAudio(new float[] { 0f }, inputName);
            }

            var trimmed = new float[end - start + 1];
            Array.Copy(audio, start, trimmed, 0, trimmed.Length);
            return PreprocessAudio(trimmed, inputName);
        }

        /// <summary>
        /// Normalizes audio to the [-1, 1] range.
        /// </summary>
        private static float[] NormalizeAudio(float[] audio)
        {
            var maxAbs = audio.Max(Math.Abs);
            if (maxAbs == 0) return audio;
            
            return audio.Select(sample => sample / maxAbs).ToArray();
        }

        /// <summary>
        /// Denormalizes audio from the [-1, 1] range to the original scale.
        /// </summary>
        private static float[] DenormalizeAudio(float[] audio)
        {
            var maxAbs = audio.Max(Math.Abs);
            if (maxAbs == 0) return audio;
            
            var scale = 32767f; // 16-bit audio scale
            return audio.Select(sample => sample * scale).ToArray();
        }

        /// <summary>
        /// Creates a window function of the specified type.
        /// </summary>
        private static float[] CreateWindow(int size, WindowType windowType)
        {
            var window = new float[size];
            
            switch (windowType)
            {
                case WindowType.Hann:
                    for (int i = 0; i < size; i++)
                    {
                        window[i] = 0.5f * (1 - MathF.Cos(2 * MathF.PI * i / (size - 1)));
                    }
                    break;
                    
                case WindowType.Hamming:
                    for (int i = 0; i < size; i++)
                    {
                        window[i] = 0.54f - 0.46f * MathF.Cos(2 * MathF.PI * i / (size - 1));
                    }
                    break;
                    
                case WindowType.Blackman:
                    for (int i = 0; i < size; i++)
                    {
                        window[i] = 0.42f - 0.5f * MathF.Cos(2 * MathF.PI * i / (size - 1)) + 0.08f * MathF.Cos(4 * MathF.PI * i / (size - 1));
                    }
                    break;
                    
                case WindowType.Rectangular:
                    Array.Fill(window, 1.0f);
                    break;
                    
                default:
                    throw new ArgumentException($"Unsupported window type: {windowType}");
            }
            
            return window;
        }

        /// <summary>
        /// Creates overlapping frames from audio data.
        /// </summary>
        private static float[,] CreateFrames(float[] audio, int frameSize, int hopSize)
        {
            var numFrames = (audio.Length - frameSize) / hopSize + 1;
            var frames = new float[numFrames, frameSize];
            
            for (int i = 0; i < numFrames; i++)
            {
                var startIndex = i * hopSize;
                for (int j = 0; j < frameSize; j++)
                {
                    if (startIndex + j < audio.Length)
                    {
                        frames[i, j] = audio[startIndex + j];
                    }
                }
            }
            
            return frames;
        }

        /// <summary>
        /// Computes the magnitude spectrogram of the audio.
        /// </summary>
        private float[,] ComputeSpectrogram(float[] audio)
        {
            var frames = CreateFrames(audio, _fftSize, _hopSize);
            var window = CreateWindow(_fftSize, WindowType.Hann);
            var numFrames = frames.GetLength(0);
            var spectrogram = new float[_fftSize / 2 + 1, numFrames];
            
            for (int i = 0; i < numFrames; i++)
            {
                // Apply window
                var frame = new Complex[_fftSize];
                for (int j = 0; j < _fftSize; j++)
                {
                    frame[j] = new Complex(frames[i, j] * window[j], 0);
                }
                
                // Compute FFT (simplified - in practice would use optimized FFT)
                var fft = ComputeFFT(frame);
                
                // Compute magnitude spectrum
                for (int j = 0; j < _fftSize / 2 + 1; j++)
                {
                    spectrogram[j, i] = (float)fft[j].Magnitude;
                }
            }
            
            return spectrogram;
        }

        /// <summary>
        /// Applies mel-scale filter bank to the spectrogram.
        /// </summary>
        private float[,] ApplyMelFilterBank(float[,] spectrogram)
        {
            var freqBins = spectrogram.GetLength(0);
            var timeFrames = spectrogram.GetLength(1);
            var melSpectrogram = new float[_melBins, timeFrames];
            
            // Create mel filter bank
            var melFilters = CreateMelFilterBank(freqBins);
            
            for (int t = 0; t < timeFrames; t++)
            {
                for (int m = 0; m < _melBins; m++)
                {
                    float melValue = 0;
                    for (int f = 0; f < freqBins; f++)
                    {
                        melValue += spectrogram[f, t] * melFilters[m, f];
                    }
                    melSpectrogram[m, t] = melValue;
                }
            }
            
            return melSpectrogram;
        }

        /// <summary>
        /// Creates a mel-scale filter bank.
        /// </summary>
        private float[,] CreateMelFilterBank(int freqBins)
        {
            var filters = new float[_melBins, freqBins];
            
            // Convert frequency bounds to mel scale
            var minMel = FreqToMel(_minFreq);
            var maxMel = FreqToMel(_maxFreq);
            
            // Create mel points
            var melPoints = new float[_melBins + 2];
            for (int i = 0; i < melPoints.Length; i++)
            {
                melPoints[i] = minMel + (maxMel - minMel) * i / (_melBins + 1);
            }
            
            // Convert mel points back to frequency
            var freqPoints = melPoints.Select(MelToFreq).ToArray();
            
            // Convert frequencies to bin indices
            var binPoints = freqPoints.Select(f => (int)Math.Round(f * freqBins / (_sampleRate / 2.0))).ToArray();
            
            // Create triangular filters
            for (int m = 0; m < _melBins; m++)
            {
                var left = binPoints[m];
                var center = binPoints[m + 1];
                var right = binPoints[m + 2];
                
                for (int f = left; f < center; f++)
                {
                    if (f >= 0 && f < freqBins)
                        filters[m, f] = (float)(f - left) / (center - left);
                }
                
                for (int f = center; f < right; f++)
                {
                    if (f >= 0 && f < freqBins)
                        filters[m, f] = (float)(right - f) / (right - center);
                }
            }
            
            return filters;
        }

        /// <summary>
        /// Converts frequency to mel scale.
        /// </summary>
        private static float FreqToMel(float freq)
        {
            return 2595f * MathF.Log10(1 + freq / 700f);
        }

        /// <summary>
        /// Converts mel scale to frequency.
        /// </summary>
        private static float MelToFreq(float mel)
        {
            return 700f * (MathF.Pow(10, mel / 2595f) - 1);
        }

        /// <summary>
        /// Simplified FFT computation (in practice, use optimized FFT library).
        /// </summary>
        private static Complex[] ComputeFFT(Complex[] input)
        {
            var n = input.Length;
            if (n <= 1) return input;
            
            // Simple DFT for demonstration - replace with optimized FFT
            var output = new Complex[n];
            for (int k = 0; k < n; k++)
            {
                output[k] = Complex.Zero;
                for (int j = 0; j < n; j++)
                {
                    var angle = -2.0 * Math.PI * k * j / n;
                    var twiddle = new Complex(Math.Cos(angle), Math.Sin(angle));
                    output[k] += input[j] * twiddle;
                }
            }
            
            return output;
        }
    }
}
