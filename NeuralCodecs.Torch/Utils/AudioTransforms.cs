using NAudio.Dsp;
using NAudio.Wave;
using System;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using static TorchSharp.torch.utils;

namespace NeuralCodecs.Torch.Utils
{    
    /// <summary>
    /// Stretch STFT in time without modifying pitch for a given rate.
    /// </summary>
    public class TimeStretch : Module<Tensor, Tensor>
    {
        private readonly float? _fixedRate;
        private readonly Tensor? _phaseAdvance;

        /// <summary>
        /// Initializes a new instance of the TimeStretch class.
        /// </summary>
        /// <param name="hopLength">Length of hop between STFT windows. If null, defaults to win_length // 4.</param>
        /// <param name="nFreq">Number of filter banks from stft.</param>
        /// <param name="fixedRate">Rate to speed up or slow down by. If null, rate will be passed to forward function.</param>
        public TimeStretch(int? hopLength = null, int nFreq = 201, float? fixedRate = null)
            : base("TimeStretch")
        {
            _fixedRate = fixedRate;

            int nFft = (nFreq - 1) * 2;
            int actualHopLength = hopLength ?? nFft / 2;
            
            var phaseAdvance = torch.linspace(0, Math.PI * actualHopLength, nFreq)
                .unsqueeze(-1);
            
            register_buffer("phase_advance", phaseAdvance);
            _phaseAdvance = get_buffer("phase_advance");
        }

        /// <summary>
        /// Applies time stretching to the given complex spectrogram.
        /// </summary>
        /// <param name="complexSpecgrams">The complex spectrogram to stretch.</param>
        /// <returns>The time-stretched complex spectrogram.</returns>
        public override Tensor forward(Tensor complexSpecgrams)
        {
            return forward(complexSpecgrams, null);
        }

        /// <summary>
        /// Speeds up a complex STFT in time by a factor of rate, without changing pitch.
        /// </summary>
        /// <param name="complexSpecgrams">Complex spectrogram of shape (..., freq, num_frame).</param>
        /// <param name="overridingRate">Rate for this batch. Null uses self.fixed_rate.</param>
        /// <returns>Complex spectrogram of shape (..., freq, ceil(num_frame / rate)).</returns>
        public Tensor forward(Tensor complexSpecgrams, float? overridingRate = null)
        {
            if (!complexSpecgrams.is_complex())
            {
                Console.WriteLine("Warning: The input to TimeStretch must be complex type. " +
                    "Providing non-complex tensor produces invalid results.");
            }

            float rate;
            if (overridingRate.HasValue)
            {
                rate = overridingRate.Value;
            }
            else if (_fixedRate.HasValue)
            {
                rate = _fixedRate.Value;
            }
            else
            {
                throw new ArgumentException("If no fixed_rate is specified, must pass a valid rate to the forward method.");
            }

            return PhaseVocoder(complexSpecgrams, rate, _phaseAdvance!);
        }

        /// <summary>
        /// Given a STFT tensor, speed up in time without modifying pitch by a factor of rate.
        /// </summary>
        public static Tensor PhaseVocoder(Tensor complexSpecgrams, float rate, Tensor phaseAdvance)
        {
            if (Math.Abs(rate - 1.0f) < 1e-7f)
            {
                return complexSpecgrams;
            }

            // Pack batch
            var shape = complexSpecgrams.shape;
            complexSpecgrams = complexSpecgrams.reshape(-1, shape[^2], shape[^1]);

            var realDtype = complexSpecgrams.view_as_real().dtype;
            var timeSteps = torch.arange(0, complexSpecgrams.shape[^1], rate, 
                device: complexSpecgrams.device, dtype: realDtype);

            var alphas = timeSteps % 1.0f;
            var phase0 = complexSpecgrams[.., .., ..1].angle();

            // Time Padding
            complexSpecgrams = torch.nn.functional.pad(complexSpecgrams, new long[] { 0, 2 });

            var complexSpecgrams0 = complexSpecgrams.index_select(-1, timeSteps.to(ScalarType.Int64));
            var complexSpecgrams1 = complexSpecgrams.index_select(-1, (timeSteps + 1).to(ScalarType.Int64));

            var angle0 = complexSpecgrams0.angle();
            var angle1 = complexSpecgrams1.angle();

            var norm0 = complexSpecgrams0.abs();
            var norm1 = complexSpecgrams1.abs();

            var phase = angle1 - angle0 - phaseAdvance;
            phase = phase - 2 * Math.PI * torch.round(phase / (2 * Math.PI));

            // Compute Phase Accumulation - FIXED: Proper phase unwrapping
            phase = phase + phaseAdvance;
            
            // Create proper phase accumulation starting from phase0
            var phaseShifts = torch.cat(new[] { 
                torch.zeros_like(phase0), 
                phase[.., .., ..^1] 
            }, dim: -1);
            var phaseAcc = phase0 + torch.cumsum(phaseShifts, -1);            var mag = alphas.unsqueeze(-2) * norm1 + (1 - alphas.unsqueeze(-2)) * norm0;

            // Ensure magnitude is non-negative and finite to prevent artifacts
            mag = torch.clamp(mag, min: 1e-8f);

            var complexSpecgramsStretch = torch.polar(mag, phaseAcc);

            // Unpack batch
            var newShape = new long[shape.Length];
            Array.Copy(shape, newShape, shape.Length - 2);
            newShape[^2] = complexSpecgramsStretch.shape[^2];
            newShape[^1] = complexSpecgramsStretch.shape[^1];
            
            complexSpecgramsStretch = complexSpecgramsStretch.reshape(newShape);
            return complexSpecgramsStretch;
        }
    }

    /// <summary>
    /// Shift the pitch of a waveform by n_steps steps.
    /// </summary>
    public class PitchShift : Module<Tensor, Tensor>
    {
        private readonly int _sampleRate;
        private readonly int _nSteps;
        private readonly int _binsPerOctave;
        private readonly int _nFft;
        private readonly int _winLength;
        private readonly int _hopLength;
        private readonly Tensor? _window;
        private readonly int _origFreq;
        private readonly int _gcd;
        
        private Tensor? _kernel;
        private int _width = -1;
        private bool _needsResampling;        
        
        /// <summary>
        /// Initializes a new instance of the PitchShift class.
        /// </summary>
        /// <param name="sampleRate">Sample rate of the input waveform.</param>
        /// <param name="nSteps">Number of semitones to shift (positive = up, negative = down).</param>
        /// <param name="binsPerOctave">Number of bins per octave for pitch shifting resolution.</param>
        /// <param name="nFft">FFT size for STFT analysis.</param>
        /// <param name="winLength">Window length for STFT analysis.</param>
        /// <param name="hopLength">Hop length for STFT analysis.</param>
        public PitchShift(int sampleRate, int nSteps, int binsPerOctave = 12, int nFft = 512, 
            int? winLength = null, int? hopLength = null) : base("PitchShift")
        {
            _sampleRate = sampleRate;
            _nSteps = nSteps;
            _binsPerOctave = binsPerOctave;
            _nFft = nFft;
            _winLength = winLength ?? nFft;
            _hopLength = hopLength ?? _winLength / 4;

            var window = torch.hann_window(_winLength);
            register_buffer("window", window);
            _window = get_buffer("window");

            var rate = Math.Pow(2.0, -_nSteps / (double)binsPerOctave);
            _origFreq = (int)(sampleRate / rate);
            _gcd = Gcd(_origFreq, sampleRate);
            _needsResampling = _origFreq != sampleRate;
        }

        /// <summary>
        /// Applies pitch shifting to the input waveform.
        /// </summary>
        /// <param name="waveform">The input waveform to pitch shift.</param>
        /// <returns>The pitch-shifted waveform.</returns>
        public override Tensor forward(Tensor waveform)
        {
            var shape = waveform.shape;            
            var waveformStretch = StretchWaveform(waveform, _nSteps, _binsPerOctave, 
                _nFft, _winLength, _hopLength, _window!);

            Tensor waveformShift;
            if (_needsResampling)
            {
                InitializeResamplingKernel(waveform);
                waveformShift = ApplySincResampleKernel(waveformStretch, _origFreq, 
                    _sampleRate, _gcd, _kernel!, _width);
            }
            else
            {
                waveformShift = waveformStretch;
            }

            return AudioFunctional.FixWaveformShape(waveformShift, shape);
        }

        private void InitializeResamplingKernel(Tensor input)
        {
            if (_needsResampling && _kernel is null)
            {
                (_kernel, _width) = GetSincResampleKernel(_origFreq, _sampleRate, _gcd, 
                    input.dtype, input.device);
            }
        }

        private static int Gcd(int a, int b)
        {
            while (b != 0)
            {
                int temp = b;
                b = a % b;
                a = temp;
            }
            return a;
        }

        private static (Tensor kernel, int width) GetSincResampleKernel(int origFreq, int newFreq, 
            int gcd, ScalarType dtype, Device device)
        {
            var ratio = (double)newFreq / origFreq;
            
            // Calculate proper kernel parameters for high-quality resampling
            var cutoff = Math.Min(0.5, 0.5 / Math.Max(ratio, 1.0 / ratio));
            var halfWidth = 0.6 / Math.Max(ratio, 1.0 / ratio);
            var kernelSize = (int)Math.Ceiling(12.0 / cutoff) | 1; // Ensure odd size
            kernelSize = Math.Max(kernelSize, 15); // Minimum kernel size
            
            var kernel = CreateKaiserSincKernel((float)cutoff, (float)halfWidth, kernelSize, dtype, device);
            return (kernel, kernelSize);
        }

        private static Tensor CreateKaiserSincKernel(float cutoff, float halfWidth, int kernelSize, ScalarType dtype, Device device)
        {
            var halfSize = kernelSize / 2;
            var even = kernelSize % 2 == 0;

            // Calculate Kaiser window parameters for optimal anti-aliasing
            var deltaF = 4 * halfWidth;
            var A = (2.285f * (halfSize - 1) * (float)Math.PI * deltaF) + 7.95f;
            var beta = A > 50.0f ? 0.1102f * (A - 8.7f) :
                       A >= 21.0f ? (0.5842f * (float)Math.Pow(A - 21, 0.4)) + (0.07886f * (A - 21.0f)) : 0.0f;

            // Create Kaiser window
            var window = torch.kaiser_window(kernelSize, beta: beta, dtype: dtype, device: device);

            // Create time indices
            Tensor time;
            if (even)
            {
                time = torch.arange(-halfSize, halfSize, dtype: dtype, device: device) + 0.5f;
            }
            else
            {
                time = torch.arange(kernelSize, dtype: dtype, device: device) - halfSize;
            }

            // Create sinc filter with Kaiser windowing
            Tensor kernel;
            const float epsilon = 1e-7f; // Small tolerance for floating-point comparison
            if (Math.Abs(cutoff) < epsilon)
            {
                kernel = torch.zeros_like(time);
            }
            else
            {
                kernel = 2 * cutoff * window * torch.sinc(2 * cutoff * time);
                // Normalize to preserve energy
                kernel = kernel / kernel.sum();
            }

            return kernel.reshape(1, 1, kernelSize);
        }

        private static Tensor ApplySincResampleKernel(Tensor waveform, int origFreq, int newFreq, 
            int gcd, Tensor kernel, int width)
        {
            var ratio = (double)newFreq / origFreq;
            var upFactor = newFreq / gcd;
            var downFactor = origFreq / gcd;
            
            // Handle both 1D and 2D input tensors
            var needsUnsqueeze = waveform.dim() == 1;
            if (needsUnsqueeze)
            {
                waveform = waveform.unsqueeze(0);
            }
            
            using var scope = NewDisposeScope();
            
            // Step 1: Upsample by upFactor using transposed convolution
            var kernelUp = kernel.repeat(waveform.shape[0], 1, 1);
            var upsampled = torch.nn.functional.conv_transpose1d(
                waveform.unsqueeze(1), 
                kernelUp, 
                stride: upFactor, 
                padding: width / 2,
                groups: waveform.shape[0]
            ).squeeze(1);
            
            // Step 2: Apply anti-aliasing filter and downsample
            if (downFactor > 1)
            {
                // Create downsampling filter
                var downsampleCutoff = 0.5f / downFactor;
                var downsampleKernel = CreateKaiserSincKernel(downsampleCutoff, 0.6f / downFactor, width, kernel.dtype, kernel.device);
                var kernelDown = downsampleKernel.repeat(upsampled.shape[0], 1, 1);
                
                // Apply filter and downsample
                var padLeft = width / 2;
                var padRight = width / 2;
                var padded = torch.nn.functional.pad(upsampled.unsqueeze(1), new long[] { padLeft, padRight }, mode: PaddingModes.Replicate);
                var filtered = torch.nn.functional.conv1d(padded, kernelDown, stride: downFactor, groups: upsampled.shape[0]);
                upsampled = filtered.squeeze(1);
            }
            
            var result = upsampled.MoveToOuterDisposeScope();
            
            if (needsUnsqueeze)
            {
                result = result.squeeze(0);
            }
            
            return result;
        }

        private static Tensor StretchWaveform(Tensor waveform, int nSteps, int binsPerOctave, 
            int nFft, int winLength, int hopLength, Tensor window)
        {
            // Pack batch
            var shape = waveform.shape;
            waveform = waveform.reshape(-1, shape[^1]);

            var oriLen = shape[^1];
            var rate = Math.Pow(2.0, -nSteps / (double)binsPerOctave);
            
            var specF = torch.stft(waveform, nFft, hopLength, winLength, 
                window, center: true, pad_mode: PaddingModes.Reflect, normalized: false, 
                onesided: true, return_complex: true);

            var phaseAdvance = torch.linspace(0, Math.PI * hopLength, specF.shape[^2], 
                device: specF.device).unsqueeze(-1);
            
            var specStretch = TimeStretch.PhaseVocoder(specF, (float)rate, phaseAdvance);
            var lenStretch = (int)Math.Round(oriLen / rate);
            
            var waveformStretch = torch.istft(specStretch, nFft, hopLength, 
                winLength, window, length: lenStretch);
            
            return waveformStretch;
        }
    }    
    
    /// <summary>
    /// Functional interface for pitch shifting.
    /// </summary>
    public static class AudioFunctional
    {
        /// <summary>
        /// Shift the pitch of a waveform by a specified number of semitones.
        /// </summary>
        /// <param name="waveform">Input waveform tensor.</param>
        /// <param name="sampleRate">Sample rate of the waveform.</param>
        /// <param name="nSteps">Number of semitones to shift (positive = up, negative = down).</param>
        /// <param name="binsPerOctave">Number of bins per octave for pitch resolution.</param>
        /// <param name="nFft">FFT size for STFT analysis.</param>
        /// <param name="winLength">Window length for STFT analysis.</param>
        /// <param name="hopLength">Hop length for STFT analysis.</param>
        /// <param name="window">Window function for STFT analysis.</param>
        /// <returns>Pitch-shifted waveform tensor.</returns>
        public static Tensor PitchShift(Tensor waveform, int sampleRate, int nSteps, 
            int binsPerOctave = 12, int nFft = 512, int? winLength = null, 
            int? hopLength = null, Tensor? window = null)
        {
            var waveformStretch = StretchWaveform(waveform, nSteps, binsPerOctave, 
                nFft, winLength, hopLength, window);
            
            var rate = Math.Pow(2.0, -nSteps / (double)binsPerOctave);
            var origSampleRate = (int)(sampleRate / rate);
            
            // Use torch functional resampling
            var waveformShift = torch.nn.functional.interpolate(
                waveformStretch.unsqueeze(1), 
                size: new long[] { (int)(waveformStretch.shape[^1] * sampleRate / (double)origSampleRate) }, 
                mode: InterpolationMode.Linear, align_corners: false).squeeze(1);

            return FixWaveformShape(waveformShift, waveform.shape);
        }        
        
        /// <summary>
        /// Stretch a waveform in time without changing pitch using phase vocoder.
        /// </summary>
        /// <param name="waveform">Input waveform tensor.</param>
        /// <param name="nSteps">Number of semitones to stretch (affects timing only).</param>
        /// <param name="binsPerOctave">Number of bins per octave for stretch resolution.</param>
        /// <param name="nFft">FFT size for STFT analysis.</param>
        /// <param name="winLength">Window length for STFT analysis.</param>
        /// <param name="hopLength">Hop length for STFT analysis.</param>
        /// <param name="window">Window function for STFT analysis.</param>
        /// <returns>Time-stretched waveform tensor.</returns>
        public static Tensor StretchWaveform(Tensor waveform, int nSteps, int binsPerOctave = 12, 
            int nFft = 512, int? winLength = null, int? hopLength = null, Tensor? window = null)
        {
            hopLength ??= nFft / 4;
            winLength ??= nFft;
            window ??= torch.hann_window(winLength.Value, device: waveform.device);

            // Pack batch
            var shape = waveform.shape;
            waveform = waveform.reshape(-1, shape[^1]);

            var oriLen = shape[^1];
            var rate = Math.Pow(2.0, -nSteps / (double)binsPerOctave);
            
            var specF = torch.stft(waveform, nFft, hopLength.Value, winLength.Value, 
                window, center: true, pad_mode: PaddingModes.Reflect, normalized: false, 
                onesided: true, return_complex: true);

            var phaseAdvance = torch.linspace(0, Math.PI * hopLength.Value, specF.shape[^2], 
                device: specF.device).unsqueeze(-1);
            
            var specStretch = TimeStretch.PhaseVocoder(specF, (float)rate, phaseAdvance);
            var lenStretch = (int)Math.Round(oriLen / rate);
            
            var waveformStretch = torch.istft(specStretch, nFft, hopLength.Value, 
                winLength.Value, window, length: lenStretch);
            
            return waveformStretch;
        }

        /// <summary>
        /// Adjusts the shape of a waveform to match the original shape after processing.
        /// </summary>
        /// <param name="waveformShift">The processed waveform tensor.</param>
        /// <param name="shape">The target shape to match.</param>
        /// <returns>Waveform tensor with the corrected shape.</returns>
        public static Tensor FixWaveformShape(Tensor waveformShift, long[] shape)
        {
            var oriLen = shape[^1];
            var shiftLen = waveformShift.shape[^1];
            
            if (shiftLen > oriLen)
            {
                waveformShift = waveformShift[.., ..(int)oriLen];
            }
            else if (shiftLen < oriLen)
            {
                waveformShift = torch.nn.functional.pad(waveformShift, 
                    new long[] { 0, oriLen - shiftLen });
            }

            // Unpack batch
            var newShape = new long[shape.Length];
            Array.Copy(shape, newShape, shape.Length - 1);
            newShape[^1] = waveformShift.shape[^1];
            
            waveformShift = waveformShift.view(newShape);
            return waveformShift;
        }

        /// <summary>
        /// High-quality pitch shifting using PSOLA algorithm (best for speech)
        /// </summary>
        /// <param name="waveform">Input waveform</param>
        /// <param name="sampleRate">Sample rate</param>
        /// <param name="nSteps">Number of semitones to shift (positive = up, negative = down)</param>
        /// <param name="minF0">Minimum fundamental frequency for pitch detection</param>
        /// <param name="maxF0">Maximum fundamental frequency for pitch detection</param>
        /// <returns>Pitch-shifted waveform</returns>
        public static Tensor PitchShiftPSOLA(
            Tensor waveform, 
            int sampleRate, 
            float nSteps,
            float minF0 = 80.0f,
            float maxF0 = 400.0f)
        {
            return PSOLAPitchShift.PitchShiftSemitones(waveform, sampleRate, nSteps, minF0, maxF0);
        }

        /// <summary>
        /// High-quality pitch shifting using WSOLA algorithm (good for general audio)
        /// </summary>
        /// <param name="waveform">Input waveform</param>
        /// <param name="sampleRate">Sample rate</param>
        /// <param name="nSteps">Number of semitones to shift</param>
        /// <param name="frameSize">Analysis frame size</param>
        /// <param name="overlapRatio">Frame overlap ratio</param>
        /// <returns>Pitch-shifted waveform</returns>
        public static Tensor PitchShiftWSOLA(
            Tensor waveform,
            int sampleRate,
            float nSteps,
            int frameSize = 1024,
            float overlapRatio = 0.5f)
        {
            return WSOLAPitchShift.PitchShiftSemitones(waveform, sampleRate, nSteps, frameSize, overlapRatio);
        }

        /// <summary>
        /// Improved phase vocoder with better parameters for high quality (recommended for 44.1kHz speech)
        /// </summary>
        /// <param name="waveform">Input waveform</param>
        /// <param name="sampleRate">Sample rate</param>
        /// <param name="nSteps">Number of semitones to shift</param>
        /// <param name="binsPerOctave">Pitch resolution</param>
        /// <param name="nFft">FFT size for better frequency resolution (2048 recommended for 44.1kHz)</param>
        /// <param name="winLength">Window length</param>
        /// <param name="hopLength">Hop length for better time resolution (256 recommended for 44.1kHz)</param>
        /// <param name="window">Window function</param>
        /// <returns>Pitch-shifted waveform</returns>
        public static Tensor PitchShiftHighQuality(
            Tensor waveform, 
            int sampleRate, 
            int nSteps,
            int binsPerOctave = 12, 
            int nFft = 2048, 
            int? winLength = null, 
            int? hopLength = null, 
            Tensor? window = null)
        {
            // Optimal parameters for 44.1kHz audio
            winLength ??= nFft;
            hopLength ??= nFft / 8; // Better time resolution (256 for nFft=2048)
            
            // Use Kaiser window for optimal side-lobe suppression
            window ??= torch.kaiser_window(winLength.Value, beta: 8.0f, device: waveform.device);

            var waveformStretch = StretchWaveform(waveform, nSteps, binsPerOctave, 
                nFft, winLength, hopLength, window);
            
            var rate = Math.Pow(2.0, -nSteps / (double)binsPerOctave);
            var origSampleRate = (int)(sampleRate / rate);
            
            // Use high-quality sinc resampling instead of linear interpolation
            var gcd = Gcd(origSampleRate, sampleRate);
            var (kernel, width) = SincResampling.GetSincResampleKernel(origSampleRate, sampleRate, gcd, 
                waveformStretch.dtype, waveformStretch.device);
            
            var waveformShift = SincResampling.ApplySincResampleKernel(waveformStretch, origSampleRate, 
                sampleRate, gcd, kernel, width);

            return FixWaveformShape(waveformShift, waveform.shape);
        }

        /// <summary>
        /// Ultra-fast, high-quality pitch shifting using resampling (changes duration)
        /// Often the best quality with minimal artifacts for most use cases
        /// </summary>
        /// <param name="waveform">Input waveform</param>
        /// <param name="sampleRate">Sample rate</param>
        /// <param name="nSteps">Number of semitones to shift</param>
        /// <returns>Pitch-shifted waveform (duration changed)</returns>
        public static Tensor PitchShiftResampling(
            Tensor waveform,
            int sampleRate,
            float nSteps)
        {
            return ResamplingPitchShift.PitchShiftSemitonesSimple(waveform, sampleRate, nSteps);
        }

        /// <summary>
        /// High-quality pitch shifting using resampling with duration preservation
        /// Excellent balance of quality, speed, and preserved timing
        /// </summary>
        /// <param name="waveform">Input waveform</param>
        /// <param name="sampleRate">Sample rate</param>
        /// <param name="nSteps">Number of semitones to shift</param>
        /// <param name="quality">Quality setting: "fast", "balanced", "high"</param>
        /// <returns>Pitch-shifted waveform (original duration)</returns>
        public static Tensor PitchShiftResamplingDurationPreserving(
            Tensor waveform,
            int sampleRate,
            float nSteps,
            string quality = "balanced")
        {
            return ResamplingPitchShift.PitchShiftSemitones(waveform, sampleRate, nSteps, quality);
        }

        /// <summary>
        /// Formant-preserving pitch shifting using resampling
        /// Best for speech when vocal characteristics must be preserved
        /// </summary>
        /// <param name="waveform">Input waveform</param>
        /// <param name="sampleRate">Sample rate</param>
        /// <param name="nSteps">Number of semitones to shift</param>
        /// <returns>Pitch-shifted waveform with preserved formants</returns>
        public static Tensor PitchShiftResamplingFormantPreserving(
            Tensor waveform,
            int sampleRate,
            float nSteps)
        {
            return ResamplingPitchShift.PitchShiftSemitonesPreserveFormants(waveform, sampleRate, nSteps);
        }

        /// <summary>
        /// Automatically selects the optimal pitch shifting method based on audio characteristics
        /// </summary>
        /// <param name="waveform">Input waveform</param>
        /// <param name="sampleRate">Sample rate</param>
        /// <param name="nSteps">Number of semitones to shift</param>
        /// <param name="preserveFormants">Whether to preserve formants (better for speech)</param>
        /// <param name="preserveDuration">Whether to preserve original duration</param>
        /// <returns>Optimally pitch-shifted waveform</returns>
        public static Tensor PitchShiftOptimal(
            Tensor waveform,
            int sampleRate,
            float nSteps,
            bool preserveFormants = false,
            bool preserveDuration = true)
        {
            // For small shifts, use high-quality phase vocoder
            if (Math.Abs(nSteps) < 3.0f)
            {
                return PitchShiftHighQuality(waveform, sampleRate, (int)Math.Round(nSteps), 12, 2048);
            }
            
            // For larger shifts, use resampling for better quality
            if (preserveFormants)
            {
                return PitchShiftResamplingFormantPreserving(waveform, sampleRate, nSteps);
            }
            else if (preserveDuration)
            {
                return PitchShiftResamplingDurationPreserving(waveform, sampleRate, nSteps);
            }
            else
            {
                return PitchShiftResampling(waveform, sampleRate, nSteps);
            }
        }

        private static int Gcd(int a, int b)
        {
            while (b != 0)
            {
                int temp = b;
                b = a % b;
                a = temp;
            }
            return a;
        }
    }    
    
    /// <summary>
    /// Enhanced sinc resampling implementation for high-quality audio resampling
    /// </summary>
    public static class SincResampling
    {
        /// <summary>
        /// Creates a sinc resampling kernel for high-quality audio resampling.
        /// </summary>
        /// <param name="origFreq">Original sample rate.</param>
        /// <param name="newFreq">Target sample rate.</param>
        /// <param name="gcd">Greatest common divisor of the sample rates.</param>
        /// <param name="dtype">Data type for the kernel.</param>
        /// <param name="device">Device for tensor creation.</param>
        /// <param name="filterCutoff">Filter cutoff parameter for kernel width calculation.</param>
        /// <returns>A tuple containing the resampling kernel and its width.</returns>
        public static (Tensor kernel, int width) GetSincResampleKernel(int origFreq, int newFreq, 
            int gcd, ScalarType dtype, Device device, int filterCutoff = 64)
        {
            var reducedOrig = origFreq / gcd;
            var reducedNew = newFreq / gcd;
            
            // Calculate the anti-aliasing filter parameters
            var maxFreq = Math.Max(reducedOrig, reducedNew);
            var cutoff = Math.Min(reducedOrig, reducedNew) / (2.0 * maxFreq);
            
            // Kernel width based on the resampling ratio
            var width = Math.Max(filterCutoff, (int)(2 * maxFreq / Math.Min(reducedOrig, reducedNew) * filterCutoff));
            width = (width % 2 == 0) ? width + 1 : width; // Ensure odd width
            
            var halfWidth = width / 2;
            var indices = torch.arange(-halfWidth, halfWidth + 1, dtype: dtype, device: device);
            
            // Sinc function with Kaiser window
            var kernel = torch.where(
                indices == 0,
                torch.tensor(cutoff * 2, dtype: dtype, device: device),
                torch.sin(2 * Math.PI * cutoff * indices) / (Math.PI * indices)
            );
            
            // Apply Kaiser window
            var beta = 8.0; // Kaiser window parameter
            var kaiserWindow = KaiserWindow(indices, halfWidth, beta, dtype, device);
            kernel = kernel * kaiserWindow;
            
            // Normalize
            kernel = kernel / kernel.sum();
            
            return (kernel, width);
        }

        private static Tensor KaiserWindow(Tensor n, int halfWidth, double beta, ScalarType dtype, Device device)
        {
            var alpha = halfWidth;
            var arg = beta * torch.sqrt(1 - torch.pow(n / alpha, 2));
            return ModifiedBesselI0(arg) / ModifiedBesselI0(torch.tensor(beta, dtype: dtype, device: device));
        }        
        
        private static Tensor ModifiedBesselI0(Tensor x)
        {
            // Improved approximation of modified Bessel function of the first kind, order 0
            var ax = torch.abs(x);
            var ans = torch.ones_like(x);
            
            // For small x (|x| < 3.75)
            var y = torch.pow(x / 3.75, 2);
            var mask = ax < 3.75;
            
            var smallXResult = 1.0 + y * (3.5156229 + y * (3.0899424 + y * (1.2067492 
                + y * (0.2659732 + y * (0.360768e-1 + y * 0.45813e-2)))));
            
            // For large x (|x| >= 3.75) - improved precision
            var z = 3.75 / ax;
            var largeXResult = (torch.exp(ax) / torch.sqrt(ax)) * (0.39894228 + z * (0.1328592e-1 
                + z * (0.225319e-2 + z * (-0.157565e-2 + z * (0.916281e-2 
                + z * (-0.2057706e-1 + z * (0.2635537e-1 + z * (-0.1647633e-1 
                + z * 0.392377e-2))))))));
            
            // Combine results using masks for better numerical stability
            ans = torch.where(mask, smallXResult, largeXResult);
            
            return ans;        
        }

        /// <summary>
        /// Applies a sinc resampling kernel to resample audio waveform with high quality.
        /// </summary>
        /// <param name="waveform">Input waveform tensor (1D or 2D).</param>
        /// <param name="origFreq">Original sample rate.</param>
        /// <param name="newFreq">Target sample rate.</param>
        /// <param name="gcd">Greatest common divisor of the sample rates.</param>
        /// <param name="kernel">The resampling kernel to apply.</param>
        /// <param name="width">Width of the resampling kernel.</param>
        /// <returns>Resampled waveform tensor.</returns>
        public static Tensor ApplySincResampleKernel(Tensor waveform, int origFreq, int newFreq, 
            int gcd, Tensor kernel, int width)
        {
            using var scope = torch.NewDisposeScope();
            
            var reducedOrig = origFreq / gcd;
            var reducedNew = newFreq / gcd;
            
            // Handle both 1D and 2D tensors
            bool is1D = waveform.ndim == 1;
            Tensor workingWaveform;
            
            if (is1D)
            {
                // Convert 1D to 2D: [samples] -> [1, samples]
                workingWaveform = waveform.unsqueeze(0);
            }
            else
            {
                workingWaveform = waveform;
            }
            
            var numChannels = workingWaveform.shape[0];
            var numSamples = workingWaveform.shape[1];
              // Upsample by reducedNew factor
            var upsampledLength = numSamples * reducedNew;
            var upsampled = torch.zeros(numChannels, upsampledLength, 
                dtype: workingWaveform.dtype, device: workingWaveform.device);
            
            var upsampleIndices = torch.arange(0, upsampledLength, reducedNew, device: workingWaveform.device);
            upsampled[.., TensorIndex.Tensor(upsampleIndices)] = workingWaveform;

            // Apply anti-aliasing filter with proper amplitude scaling
            var filtered = ApplyFilter(upsampled, kernel);
            
            // Scale by upsampling factor to maintain amplitude
            filtered = filtered * reducedNew;
            
            // Downsample by reducedOrig factor
            var downsampleIndices = torch.arange(0, filtered.shape[1], reducedOrig, device: filtered.device);
            var downsampled = filtered[.., TensorIndex.Tensor(downsampleIndices)];
            
            // Convert back to original dimensionality
            if (is1D)
            {
                return downsampled.squeeze(0).MoveToOuterDisposeScope();
            }
            else
            {
                return downsampled.MoveToOuterDisposeScope();
            }
        }        
        
        private static Tensor ApplyFilter(Tensor signal, Tensor kernel)
        {
            using var scope = torch.NewDisposeScope();
            
            // Improved padding for convolution to prevent edge artifacts
            var padSize = kernel.shape[0] / 2;
            var paddedSignal = torch.nn.functional.pad(signal, new long[] { padSize, padSize }, mode: PaddingModes.Reflect);
            
            // Apply 1D convolution with proper reshaping
            // Input shape: [channels, samples] -> [channels, 1, samples] for conv1d
            // Kernel shape: [kernel_size] -> [1, 1, kernel_size] for conv1d
            var reshapedKernel = kernel.view(1, 1, -1);
            
            var filtered = torch.nn.functional.conv1d(
                paddedSignal.unsqueeze(1), 
                reshapedKernel, 
                padding: 0,
                groups: 1
            ).squeeze(1);
            
            return filtered.MoveToOuterDisposeScope();
        }
    }    
    
}

