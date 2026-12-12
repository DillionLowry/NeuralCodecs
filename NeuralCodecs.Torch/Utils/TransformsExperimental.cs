using NAudio.Dsp;
using NAudio.Wave;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace NeuralCodecs.Torch.Utils;

public class HighQualityAudioProcessor
{
    private readonly int sampleRate;
    private readonly int channels;
    private readonly AudioQualitySettings qualitySettings;

    public class AudioQualitySettings
    {
        public int FftSize { get; set; } = 4096;
        public int OverlapFactor { get; set; } = 8;
        public bool EnablePhaseLocking { get; set; } = true;
        public bool EnableTransientPreservation { get; set; } = true;
        public bool EnableFormantCorrection { get; set; } = true;
        public bool EnableAntiAliasing { get; set; } = true;
        public int ResamplingQuality { get; set; } = 5; // 1-5, higher is better
        public float TransientThreshold { get; set; } = 3.0f;
        public int FilterOrder { get; set; } = 128;
    }

    public HighQualityAudioProcessor(int sampleRate, int channels = 1, AudioQualitySettings settings = null)
    {
        this.sampleRate = sampleRate;
        this.channels = channels;
        this.qualitySettings = settings ?? new AudioQualitySettings();
    }

    /// <summary>
    /// High-quality speed and pitch adjustment with all enhancements
    /// </summary>
    public float[] ProcessHighQuality(float[] input, float speedFactor, float pitchFactor)
    {
        // Pre-process: remove DC offset
        input = RemoveDCOffset(input);

        // Detect transients for preservation
        var transientInfo = qualitySettings.EnableTransientPreservation ?
            DetectTransients(input) : null;

        // Time-stretch with enhanced phase vocoder
        var timeStretched = EnhancedPhaseVocoderStretch(input, speedFactor, transientInfo);

        // Apply formant correction if needed (important for voice)
        if (qualitySettings.EnableFormantCorrection && Math.Abs(pitchFactor - 1.0f) > 0.01f)
        {
            timeStretched = ApplyFormantCorrection(timeStretched, pitchFactor);
        }

        // High-quality resampling with anti-aliasing
        var resampled = HighQualityResample(timeStretched, pitchFactor);

        // Post-process: normalize and apply slight compression
        var output = PostProcess(resampled);

        return output;
    }

    /// <summary>
    /// Enhanced phase vocoder with phase locking and better frequency resolution
    /// </summary>
    private float[] EnhancedPhaseVocoderStretch(float[] input, float stretchFactor, TransientInfo transientInfo)
    {
        int fftSize = qualitySettings.FftSize;
        int hopSize = fftSize / qualitySettings.OverlapFactor;
        int outputLength = (int)(input.Length * stretchFactor);
        float[] output = new float[outputLength];

        // Use Kaiser-Bessel window for better frequency resolution
        float[] window = CreateKaiserWindow(fftSize, 7.0f);
        float windowSum = window.Sum();

        // Phase vocoder state
        Complex[] fftBuffer = new Complex[fftSize];
        float[] magnitude = new float[fftSize / 2 + 1];
        float[] phase = new float[fftSize / 2 + 1];
        float[] lastPhase = new float[fftSize / 2 + 1];
        float[] phaseAccum = new float[fftSize / 2 + 1];
        float[] phaseLockingFreq = new float[fftSize / 2 + 1];

        // Initialize frequency bins
        for (int i = 0; i <= fftSize / 2; i++)
        {
            phaseLockingFreq[i] = 2.0f * (float)Math.PI * i / fftSize;
        }

        int inputPos = 0;
        int outputPos = 0;
        float outputHopSize = hopSize * stretchFactor;

        while (inputPos + fftSize < input.Length && outputPos + fftSize < output.Length)
        {
            // Check if we're in a transient region
            bool isTransient = transientInfo != null &&
                transientInfo.IsTransient(inputPos, inputPos + fftSize);

            float localStretch = isTransient ? 1.0f : stretchFactor;

            // Get windowed frame
            for (int i = 0; i < fftSize; i++)
            {
                if (inputPos + i < input.Length)
                {
                    fftBuffer[i] = new Complex { X = input[inputPos + i] * window[i], Y = 0 };
                }
                else
                {
                    fftBuffer[i] = new Complex { X = 0, Y = 0 };
                }
            }

            // Forward FFT
            FastFourierTransform.FFT(true, (int)Math.Log(frameSize, 2), fftBuffer);

            // Analyze phase
            for (int bin = 0; bin <= fftSize / 2; bin++)
            {
                magnitude[bin] = ComputeMagnitude(fftBuffer[bin]);
                phase[bin] = (float)fftBuffer[bin].Phase;
            }

            // Phase locking for better quality
            if (qualitySettings.EnablePhaseLocking)
            {
                ApplyPhaseLocking(magnitude, phase, lastPhase, phaseAccum,
                    phaseLockingFreq, hopSize, outputHopSize, localStretch);
            }
            else
            {
                // Standard phase vocoder processing
                ProcessPhaseStandard(phase, lastPhase, phaseAccum,
                    hopSize, outputHopSize, fftSize);
            }

            // Reconstruct spectrum
            for (int bin = 0; bin <= fftSize / 2; bin++)
            {
                fftBuffer[bin] = Complex.FromPolarCoordinates(magnitude[bin], phaseAccum[bin]);
                if (bin > 0 && bin < fftSize / 2)
                {
                    fftBuffer[fftSize - bin] = Conjugate(fftBuffer[bin]);
                }
            }

            // Inverse FFT
            Fourier.Inverse(fftBuffer, FourierOptions.Matlab);

            // Overlap-add with proper windowing
            for (int i = 0; i < fftSize && outputPos + i < output.Length; i++)
            {
                output[outputPos + i] += (float)(fftBuffer[i].X * window[i] / windowSum);
            }

            Array.Copy(phase, lastPhase, phase.Length);
            inputPos += hopSize;
            outputPos += (int)outputHopSize;
        }

        return output;
    }
    private static Complex Conjugate(Complex complex)
    {
        return new Complex
        {
            X = complex.X,
            Y = -complex.Y
        };
    }

    private static Complex MultiplyComplex(Complex a, Complex b)
    {
        return new Complex
        {
            X = a.X * b.X - a.Y * b.Y, // Real part
            Y = a.X * b.Y + a.Y * b.X  // Imaginary part
        };
    }
    /// <summary>
    /// Phase locking for improved phase coherence
    /// </summary>
    private void ApplyPhaseLocking(float[] magnitude, float[] phase, float[] lastPhase,
        float[] phaseAccum, float[] phaseLockingFreq, int hopSize, float outputHopSize, float stretch)
    {
        int numBins = magnitude.Length;
        float[] instantFreq = new float[numBins];
        float[] phaseDiff = new float[numBins];

        // Calculate instantaneous frequencies
        for (int bin = 0; bin < numBins; bin++)
        {
            phaseDiff[bin] = phase[bin] - lastPhase[bin];
            phaseDiff[bin] = WrapPhase(phaseDiff[bin]);

            float expectedPhase = phaseLockingFreq[bin] * hopSize;
            float deviation = WrapPhase(phaseDiff[bin] - expectedPhase);
            instantFreq[bin] = (expectedPhase + deviation) / hopSize;
        }

        // Find peaks for phase locking
        List<int> peaks = FindSpectralPeaks(magnitude, 0.1f);

        // Lock phases to peaks
        foreach (int peakBin in peaks)
        {
            // Define influence region around peak
            int regionStart = Math.Max(0, peakBin - 2);
            int regionEnd = Math.Min(numBins - 1, peakBin + 2);

            // Lock phases in region to peak
            for (int bin = regionStart; bin <= regionEnd; bin++)
            {
                if (bin != peakBin)
                {
                    float binRatio = (float)bin / peakBin;
                    instantFreq[bin] = instantFreq[peakBin] * binRatio;
                }
            }
        }

        // Update phase accumulator
        for (int bin = 0; bin < numBins; bin++)
        {
            phaseAccum[bin] += instantFreq[bin] * outputHopSize;
        }
    }

    /// <summary>
    /// High-quality resampling with anti-aliasing filter
    /// </summary>
    private float[] HighQualityResample(float[] input, float resampleFactor)
    {
        if (Math.Abs(resampleFactor - 1.0f) < 0.001f)
            return input;

        // Apply anti-aliasing filter if downsampling
        if (resampleFactor > 1.0f && qualitySettings.EnableAntiAliasing)
        {
            float cutoffFreq = 0.45f / resampleFactor; // Slightly below Nyquist
            input = ApplyLowPassFilter(input, cutoffFreq);
        }

        int outputLength = (int)(input.Length / resampleFactor);
        float[] output = new float[outputLength];

        // Use sinc interpolation with Kaiser window
        int filterLength = qualitySettings.ResamplingQuality * 16;
        float beta = qualitySettings.ResamplingQuality * 2.0f;

        for (int i = 0; i < outputLength; i++)
        {
            float srcPos = i * resampleFactor;
            int centerIdx = (int)Math.Floor(srcPos);
            float fraction = srcPos - centerIdx;

            float sum = 0;
            float weightSum = 0;

            for (int j = -filterLength; j <= filterLength; j++)
            {
                int sampleIdx = centerIdx + j;
                if (sampleIdx >= 0 && sampleIdx < input.Length)
                {
                    float x = j - fraction;
                    float sinc = x == 0 ? 1.0f : (float)(Math.Sin(Math.PI * x) / (Math.PI * x));
                    float kaiser = KaiserWindow(j + filterLength, 2 * filterLength + 1, beta);
                    float weight = sinc * kaiser;

                    sum += input[sampleIdx] * weight;
                    weightSum += weight;
                }
            }

            output[i] = weightSum > 0 ? sum / weightSum : 0;
        }

        return output;
    }

    /// <summary>
    /// Apply time stretching using the AudioTransforms TimeStretch module.
    /// Converted from Python torchaudio implementation for better quality.
    /// </summary>
    /// <param name="audioTensor">Input audio tensor [samples]</param>
    /// <param name="stretchFactor">Stretch factor (1.0 = no change, 0.5 = twice as slow, 2.0 = twice as fast)</param>
    /// <param name="nFft">FFT window size (defaults to SampleRate / 64)</param>
    /// <param name="hopLength">Hop length for STFT (defaults to nFft / 32)</param>
    /// <returns>Time-stretched audio tensor</returns>
    private Tensor ApplyTimeStretch(Tensor audioTensor, float stretchFactor, int? nFft = null, int? hopLength = null)
    {
        using var scope = torch.NewDisposeScope();

        if (Math.Abs(stretchFactor - 1.0f) < 1e-6f)
        {
            return audioTensor.clone().MoveToOuterDisposeScope();
        }

        // Use default values similar to Python implementation
        nFft ??= _config.SampleRate / 64;
        hopLength ??= nFft.Value / 32;

        // Determine input shape - handle both [samples] and [batch, channels, samples]
        long batchSize, channels, samples;
        bool needsReshape = false;

        if (audioTensor.dim() == 1)
        {
            // Single audio tensor [samples] - add batch and channel dimensions
            batchSize = 1;
            channels = 1;
            samples = audioTensor.shape[0];
            audioTensor = audioTensor.unsqueeze(0).unsqueeze(0); // [1, 1, samples]
            needsReshape = true;
        }
        else if (audioTensor.dim() == 2)
        {
            // [channels, samples] - add batch dimension
            batchSize = 1;
            channels = audioTensor.shape[0];
            samples = audioTensor.shape[1];
            audioTensor = audioTensor.unsqueeze(0); // [1, channels, samples]
            needsReshape = true;
        }
        else
        {
            // [batch, channels, samples]
            batchSize = audioTensor.shape[0];
            channels = audioTensor.shape[1];
            samples = audioTensor.shape[2];
        }

        // Reshape input to combine batch and channel dimensions [batch*channels, samples]
        var reshapedInput = audioTensor.reshape(batchSize * channels, samples);

        // Apply STFT
        var complexSpecgram = torch.stft(
            input: reshapedInput,
            n_fft: nFft.Value,
            hop_length: hopLength.Value,
            return_complex: true
        );

        // Add extra dimension as in Python version [1, batch*channels, freq_bins, time_frames]
        complexSpecgram = complexSpecgram.unsqueeze(0);

        // Create TimeStretch module with fixed rate (inverse of stretch factor)
        var timeStretch = new TimeStretch(
            hopLength: hopLength.Value,
            nFreq: (int)complexSpecgram.shape[2], // freq_bins
            fixedRate: 1.0f / stretchFactor  // Use inverse of stretch factor like Python
        );

        // Apply time stretching
        var stretchedSpecgram = timeStretch.forward(complexSpecgram);

        // Remove extra dimension [batch*channels, freq_bins, time_frames]
        stretchedSpecgram = stretchedSpecgram.squeeze(0);

        // Convert back to audio using inverse STFT (use same hop_length, not modified)
        var outputAudio = torch.istft(
            input: stretchedSpecgram,
            n_fft: nFft.Value,
            hop_length: hopLength.Value  // Use original hop_length, not modified
        );

        // Reshape back to original dimensions
        outputAudio = outputAudio.reshape(batchSize, channels, outputAudio.shape[1]);

        // Remove added dimensions if they were added
        if (needsReshape)
        {
            if (batchSize == 1 && channels == 1)
            {
                outputAudio = outputAudio.squeeze(0).squeeze(0); // Back to [samples]
            }
            else if (batchSize == 1)
            {
                outputAudio = outputAudio.squeeze(0); // Back to [channels, samples]
            }
        }

        return outputAudio.MoveToOuterDisposeScope();
    }
    /// <summary>
    /// Apply formant correction to preserve voice characteristics
    /// </summary>
    private float[] ApplyFormantCorrection(float[] input, float pitchFactor)
    {
        int fftSize = 2048;
        int hopSize = fftSize / 4;
        float[] output = new float[input.Length];
        float[] window = CreateKaiserWindow(fftSize, 5.0f);

        Complex[] fftBuffer = new Complex[fftSize];
        float[] envelope = new float[fftSize / 2 + 1];
        float[] spectrum = new float[fftSize / 2 + 1];

        for (int pos = 0; pos + fftSize < input.Length; pos += hopSize)
        {
            // Get windowed frame
            for (int i = 0; i < fftSize; i++)
            {
                fftBuffer[i] = new Complex(input[pos + i] * window[i], 0);
            }

            // FFT
            Fourier.Forward(fftBuffer, FourierOptions.Matlab);

            // Extract spectral envelope
            ExtractSpectralEnvelope(fftBuffer, envelope);

            // Shift spectrum
            for (int i = 0; i <= fftSize / 2; i++)
            {
                spectrum[i] = (float)fftBuffer[i].Magnitude();
            }

            // Apply formant-preserved pitch shifting
            ApplyFormantPreservedShift(fftBuffer, envelope, spectrum, pitchFactor);

            // IFFT
            Fourier.Inverse(fftBuffer, FourierOptions.Matlab);

            // Overlap-add
            for (int i = 0; i < fftSize && pos + i < output.Length; i++)
            {
                output[pos + i] += (float)(fftBuffer[i].Real * window[i]);
            }
        }

        return output;
    }

    /// <summary>
    /// Extract spectral envelope using cepstral analysis
    /// </summary>
    private void ExtractSpectralEnvelope(Complex[] spectrum, float[] envelope)
    {
        int size = spectrum.Length / 2 + 1;
        float[] logSpectrum = new float[size];

        // Log magnitude spectrum
        for (int i = 0; i < size; i++)
        {
            logSpectrum[i] = (float)Math.Log(spectrum[i].Magnitude() + 1e-10);
        }

        // Cepstral smoothing
        int cepstrumCutoff = 50;
        Complex[] cepstrum = new Complex[spectrum.Length];

        // Convert to cepstrum
        for (int i = 0; i < size; i++)
        {
            cepstrum[i] = new Complex(logSpectrum[i], 0);
        }
        Fourier.Inverse(cepstrum, FourierOptions.Matlab);

        // Lifter (low-pass in cepstral domain)
        for (int i = cepstrumCutoff; i < cepstrum.Length - cepstrumCutoff; i++)
        {
            cepstrum[i] = Complex.Zero;
        }

        // Back to frequency domain
        Fourier.Forward(cepstrum, FourierOptions.Matlab);

        // Extract envelope
        for (int i = 0; i < size; i++)
        {
            envelope[i] = (float)Math.Exp(cepstrum[i].Real);
        }
    }

    /// <summary>
    /// Transient detection for preservation
    /// </summary>
    private TransientInfo DetectTransients(float[] input)
    {
        var info = new TransientInfo();
        int windowSize = 2048;
        int hopSize = windowSize / 4;

        float[] energy = new float[(input.Length / hopSize) + 1];
        float[] spectralFlux = new float[energy.Length];

        // Calculate energy and spectral flux
        for (int i = 0; i < energy.Length; i++)
        {
            int start = i * hopSize;
            int end = Math.Min(start + windowSize, input.Length);

            // Energy
            for (int j = start; j < end; j++)
            {
                energy[i] += input[j] * input[j];
            }
            energy[i] = (float)Math.Sqrt(energy[i] / (end - start));

            // Spectral flux (simplified)
            if (i > 0)
            {
                spectralFlux[i] = Math.Max(0, energy[i] - energy[i - 1]);
            }
        }

        // Detect transients using adaptive threshold
        float threshold = spectralFlux.Average() * qualitySettings.TransientThreshold;

        for (int i = 1; i < spectralFlux.Length - 1; i++)
        {
            if (spectralFlux[i] > threshold &&
                spectralFlux[i] > spectralFlux[i - 1] &&
                spectralFlux[i] > spectralFlux[i + 1])
            {
                info.TransientPositions.Add(i * hopSize);
            }
        }

        return info;
    }

    /// <summary>
    /// Post-processing for final output
    /// </summary>
    private float[] PostProcess(float[] input)
    {
        // Remove DC offset
        float[] output = RemoveDCOffset(input);

        // Apply gentle compression
        output = ApplySoftKneeCompression(output, 0.7f, 3.0f);

        // Normalize with headroom
        float maxValue = output.Max(Math.Abs);
        if (maxValue > 0.95f)
        {
            float scale = 0.95f / maxValue;
            for (int i = 0; i < output.Length; i++)
            {
                output[i] *= scale;
            }
        }

        // Apply dithering for bit depth reduction
        var random = new Random();
        for (int i = 0; i < output.Length; i++)
        {
            output[i] += (float)((random.NextDouble() - 0.5) * 1e-6);
        }

        return output;
    }

    /// <summary>
    /// Quality analysis and metrics
    /// </summary>
    public class QualityMetrics
    {
        public float SignalToNoiseRatio { get; set; }
        public float TotalHarmonicDistortion { get; set; }
        public float SpectralCentroid { get; set; }
        public float[] SpectralRolloff { get; set; }
    }

    public QualityMetrics AnalyzeQuality(float[] original, float[] processed)
    {
        var metrics = new QualityMetrics();

        // Calculate SNR
        float signal = original.Sum(x => x * x) / original.Length;
        float noise = 0;
        int minLength = Math.Min(original.Length, processed.Length);

        for (int i = 0; i < minLength; i++)
        {
            float diff = original[i] - processed[i];
            noise += diff * diff;
        }
        noise /= minLength;

        metrics.SignalToNoiseRatio = 10 * (float)Math.Log10(signal / (noise + 1e-10));

        // Calculate THD
        metrics.TotalHarmonicDistortion = CalculateTHD(processed);

        // Spectral characteristics
        var spectralInfo = CalculateSpectralFeatures(processed);
        metrics.SpectralCentroid = spectralInfo.Item1;
        metrics.SpectralRolloff = spectralInfo.Item2;

        return metrics;
    }

    // Helper methods
    private float[] CreateKaiserWindow(int length, float beta)
    {
        float[] window = new float[length];
        float besseli0Beta = BesselI0(beta);

        for (int i = 0; i < length; i++)
        {
            float x = 2.0f * i / (length - 1) - 1.0f;
            window[i] = BesselI0(beta * (float)Math.Sqrt(1 - x * x)) / besseli0Beta;
        }

        return window;
    }

    private float BesselI0(float x)
    {
        float sum = 1.0f;
        float term = 1.0f;
        float xSquaredOver4 = x * x / 4.0f;

        for (int k = 1; k < 50; k++)
        {
            term *= xSquaredOver4 / (k * k);
            sum += term;
            if (term < 1e-10f * sum) break;
        }

        return sum;
    }

    private float KaiserWindow(int n, int length, float beta)
    {
        if (n < 0 || n >= length) return 0;
        float x = 2.0f * n / (length - 1) - 1.0f;
        return BesselI0(beta * (float)Math.Sqrt(1 - x * x)) / BesselI0(beta);
    }

    private float WrapPhase(float phase)
    {
        while (phase > Math.PI) phase -= 2 * (float)Math.PI;
        while (phase < -Math.PI) phase += 2 * (float)Math.PI;
        return phase;
    }

    private float[] RemoveDCOffset(float[] input)
    {
        float mean = input.Average();
        float[] output = new float[input.Length];
        for (int i = 0; i < input.Length; i++)
        {
            output[i] = input[i] - mean;
        }
        return output;
    }

    private float[] ApplyLowPassFilter(float[] input, float cutoffFreq)
    {
        int filterOrder = qualitySettings.FilterOrder;
        float[] filter = DesignLowPassFilter(filterOrder, cutoffFreq);
        return Convolve(input, filter);
    }

    private float[] DesignLowPassFilter(int order, float cutoff)
    {
        float[] filter = new float[order + 1];
        float sum = 0;

        for (int i = 0; i <= order; i++)
        {
            int n = i - order / 2;
            if (n == 0)
            {
                filter[i] = 2 * cutoff;
            }
            else
            {
                filter[i] = (float)(Math.Sin(2 * Math.PI * cutoff * n) / (Math.PI * n));
            }

            // Apply Blackman window
            float window = 0.42f - 0.5f * (float)Math.Cos(2 * Math.PI * i / order) +
                          0.08f * (float)Math.Cos(4 * Math.PI * i / order);
            filter[i] *= window;
            sum += filter[i];
        }

        // Normalize
        for (int i = 0; i <= order; i++)
        {
            filter[i] /= sum;
        }

        return filter;
    }

    private float[] Convolve(float[] signal, float[] filter)
    {
        int signalLength = signal.Length;
        int filterLength = filter.Length;
        int outputLength = signalLength + filterLength - 1;
        float[] output = new float[outputLength];

        for (int i = 0; i < outputLength; i++)
        {
            for (int j = 0; j < filterLength; j++)
            {
                if (i - j >= 0 && i - j < signalLength)
                {
                    output[i] += signal[i - j] * filter[j];
                }
            }
        }

        // Trim to original length
        float[] trimmed = new float[signalLength];
        int offset = (filterLength - 1) / 2;
        Array.Copy(output, offset, trimmed, 0, signalLength);
        return trimmed;
    }

    private List<int> FindSpectralPeaks(float[] magnitude, float threshold)
    {
        List<int> peaks = new List<int>();
        float maxMag = magnitude.Max();
        float absThreshold = maxMag * threshold;

        for (int i = 1; i < magnitude.Length - 1; i++)
        {
            if (magnitude[i] > absThreshold &&
                magnitude[i] > magnitude[i - 1] &&
                magnitude[i] > magnitude[i + 1])
            {
                peaks.Add(i);
            }
        }

        return peaks;
    }

    private float[] ApplySoftKneeCompression(float[] input, float threshold, float ratio)
    {
        float[] output = new float[input.Length];
        float knee = 0.1f;

        for (int i = 0; i < input.Length; i++)
        {
            float level = Math.Abs(input[i]);
            float gain = 1.0f;

            if (level > threshold - knee / 2)
            {
                if (level < threshold + knee / 2)
                {
                    // Soft knee region
                    float x = level - threshold + knee / 2;
                    float kneeRatio = x / knee;
                    gain = 1.0f - (1.0f - 1.0f / ratio) * kneeRatio * kneeRatio;
                }
                else
                {
                    // Above threshold
                    gain = threshold / level + (1.0f - threshold / level) / ratio;
                }
            }

            output[i] = input[i] * gain;
        }

        return output;
    }

    private float CalculateTHD(float[] signal)
    {
        // Simplified THD calculation
        int fftSize = 8192;
        Complex[] fft = new Complex[fftSize];

        // Window and FFT
        for (int i = 0; i < Math.Min(signal.Length, fftSize); i++)
        {
            fft[i] = new Complex() { X = (float)(signal[i] * (0.5 - 0.5 * Math.Cos(2 * Math.PI * i / fftSize))), Y = 0 };
        }

        FastFourierTransform.FFT(true, (int)Math.Log(fftSize, 2), fft);

        // Find fundamental
        int fundamentalBin = 0;
        float maxMag = 0;
        for (int i = 10; i < fftSize / 4; i++)
        {
            float mag = ComputeMagnitude(fft[i]);
            if (mag > maxMag)
            {
                maxMag = mag;
                fundamentalBin = i;
            }
        }

        // Calculate harmonics
        float fundamentalPower = maxMag * maxMag;
        float harmonicPower = 0;

        for (int harmonic = 2; harmonic <= 5; harmonic++)
        {
            int bin = fundamentalBin * harmonic;
            if (bin < fftSize / 2)
            {
                float mag = ComputeMagnitude(fft[bin]);
                harmonicPower += mag * mag;
            }
        }

        return (float)Math.Sqrt(harmonicPower / fundamentalPower);
    }
    private float ComputeMagnitude(Complex complex)
    {
        return (float)Math.Sqrt(complex.X * complex.X + complex.Y * complex.Y);
    }
    private (float, float[]) CalculateSpectralFeatures(float[] signal)
    {
        int fftSize = 4096;
        Complex[] fft = new Complex[fftSize];

        for (int i = 0; i < Math.Min(signal.Length, fftSize); i++)
        {
            fft[i] = new Complex(signal[i], 0);
        }

        Fourier.Forward(fft, FourierOptions.Matlab);

        // Spectral centroid
        float weightedSum = 0;
        float magnitudeSum = 0;

        for (int i = 0; i <= fftSize / 2; i++)
        {
            float mag = (float)fft[i].Magnitude();
            float freq = i * sampleRate / (float)fftSize;
            weightedSum += freq * mag;
            magnitudeSum += mag;
        }

        float centroid = magnitudeSum > 0 ? weightedSum / magnitudeSum : 0;

        // Spectral rolloff
        float[] rolloff = new float[3]; // 85%, 95%, 99%
        float[] thresholds = { 0.85f, 0.95f, 0.99f };
        float totalEnergy = 0;

        for (int i = 0; i <= fftSize / 2; i++)
        {
            totalEnergy += (float)Math.Pow(fft[i].Magnitude(), 2);
        }

        float cumulativeEnergy = 0;
        int rolloffIndex = 0;

        for (int i = 0; i <= fftSize / 2 && rolloffIndex < 3; i++)
        {
            cumulativeEnergy += (float)Math.Pow(fft[i].Magnitude(), 2);

            while (rolloffIndex < 3 && cumulativeEnergy >= totalEnergy * thresholds[rolloffIndex])
            {
                rolloff[rolloffIndex] = i * sampleRate / (float)fftSize;
                rolloffIndex++;
            }
        }

        return (centroid, rolloff);
    }

    private void ApplyFormantPreservedShift(Complex[] spectrum, float[] envelope,
        float[] magnitude, float pitchFactor)
    {
        int size = spectrum.Length / 2 + 1;
        Complex[] shiftedSpectrum = new Complex[spectrum.Length];

        // Shift magnitude spectrum
        for (int i = 0; i < size; i++)
        {
            int srcBin = (int)(i * pitchFactor);
            if (srcBin < size)
            {
                shiftedSpectrum[i] = spectrum[srcBin];
            }
        }

        // Reapply original envelope
        for (int i = 0; i < size; i++)
        {
            if (envelope[i] > 0)
            {
                float currentMag = (float)shiftedSpectrum[i].Magnitude()();
                float targetMag = currentMag * envelope[i] / (currentMag + 1e-10f);
                float phase = (float)shiftedSpectrum[i].Phase;
                spectrum[i] = Complex.FromPolarCoordinates(targetMag, phase);
            }
        }
    }

    private void ProcessPhaseStandard(float[] phase, float[] lastPhase, float[] phaseAccum,
           int hopSize, float outputHopSize, int fftSize)
    {
        for (int bin = 0; bin < phase.Length; bin++)
        {
            float phaseDiff = phase[bin] - lastPhase[bin];
            phaseDiff = WrapPhase(phaseDiff);

            float expectedPhase = 2.0f * (float)Math.PI * bin * hopSize / fftSize;
            float deviation = WrapPhase(phaseDiff - expectedPhase);
            float instantFreq = (expectedPhase + deviation) / hopSize;

            phaseAccum[bin] += instantFreq * outputHopSize;
        }
    }

    private class TransientInfo
    {
        public List<int> TransientPositions { get; } = new List<int>();

        public bool IsTransient(int startPos, int endPos)
        {
            return TransientPositions.Any(t => t >= startPos && t <= endPos);
        }
    }
}

/// <summary>
/// Advanced usage example with quality analysis
/// </summary>
public class ProfessionalAudioProcessing
{
    public static void ProcessWithQualityAnalysis()
    {
        // Load audio
        float[] audioData;
        int sampleRate;

        using (var reader = new AudioFileReader("input.wav"))
        {
            sampleRate = reader.WaveFormat.SampleRate;
            var sampleProvider = reader.ToSampleProvider();
            var samples = new List<float>();
            var buffer = new float[1024];
            int read;

            while ((read = sampleProvider.Read(buffer, 0, buffer.Length)) > 0)
            {
                for (int i = 0; i < read; i++)
                {
                    samples.Add(buffer[i]);
                }
            }

            audioData = samples.ToArray();
        }

        // Create processor with custom quality settings
        var qualitySettings = new HighQualityAudioProcessor.AudioQualitySettings
        {
            FftSize = 4096,
            OverlapFactor = 8,
            EnablePhaseLocking = true,
            EnableTransientPreservation = true,
            EnableFormantCorrection = true,
            EnableAntiAliasing = true,
            ResamplingQuality = 5,
            TransientThreshold = 2.5f,
            FilterOrder = 256
        };

        var processor = new HighQualityAudioProcessor(sampleRate, 1, qualitySettings);

        // Process with different settings and analyze quality
        var results = new Dictionary<string, (float[] audio, HighQualityAudioProcessor.QualityMetrics metrics)>();

        // Test different speed/pitch combinations
        var testCases = new[]
        {
           ("30% slower, 15% lower", 1.3f, 1.15f),
           ("20% faster, same pitch", 0.8f, 1.0f),
           ("Same speed, octave up", 1.0f, 0.5f),
           ("Half speed, same pitch", 2.0f, 1.0f)
       };

        foreach (var (name, speed, pitch) in testCases)
        {
            Console.WriteLine($"Processing: {name}");

            var processed = processor.ProcessHighQuality(audioData, speed, pitch);
            var metrics = processor.AnalyzeQuality(audioData, processed);

            results[name] = (processed, metrics);

            Console.WriteLine($"  SNR: {metrics.SignalToNoiseRatio:F2} dB");
            Console.WriteLine($"  THD: {metrics.TotalHarmonicDistortion:P2}");
            Console.WriteLine($"  Spectral Centroid: {metrics.SpectralCentroid:F2} Hz");
            Console.WriteLine($"  Spectral Rolloff (95%): {metrics.SpectralRolloff[1]:F2} Hz");
        }

        // Save best quality result
        var bestResult = results.OrderByDescending(r => r.Value.metrics.SignalToNoiseRatio).First();
        //SaveAudioFile(bestResult.Value.audio, sampleRate, "output_best.wav");
    }

}// Add a helper method to calculate the magnitude of a Complex struct
// Complex number construction and magnitude helpers.

public static class ComplexExtensions
{
    public static Complex Complex(float x, float y)
    {
        return new Complex { X = x, Y = y };
    }
    /// <summary>
    /// Calculates the magnitude of a Complex number.
    /// </summary>
    /// <param name="complex">The Complex number.</param>
    /// <returns>The magnitude of the Complex number.</returns>
    public static float Magnitude(this Complex complex)
    {
        return (float)Math.Sqrt(complex.X * complex.X + complex.Y * complex.Y);
    }
    public static Complex FromPolarCoordinates(float magnitude, float phase)
    {
        return new Complex
        {
            X = magnitude * (float)Math.Cos(phase),
            Y = magnitude * (float)Math.Sin(phase)
        };
    }
    public static Complex Zero => new Complex { X = 0, Y = 0 };
    public static Complex Conjugate(this Complex complex)
    {
        return new Complex { X = complex.X, Y = -complex.Y };
    }
    public static Complex Multiply(this Complex a, Complex b)
    {
        return new Complex
        {
            X = a.X * b.X - a.Y * b.Y, // Real part
            Y = a.X * b.Y + a.Y * b.X  // Imaginary part
        };
    }
    public static float Phase(this Complex complex)
    {
        return (float)Math.Atan2(complex.Y, complex.X);

    }
}