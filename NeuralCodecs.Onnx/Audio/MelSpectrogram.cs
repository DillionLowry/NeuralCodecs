using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Audio
{
    /// <summary>
    /// Mel spectrogram computation using Short-Time Fourier Transform and mel-scale filterbank.
    /// Uses caching for FFT twiddle factors and mel filterbank to minimize per-call allocations.
    /// Output is written directly in [T, numMels] row-major layout.
    /// </summary>
    internal class MelSpectrogram
    {
        /// <summary>
        /// Configuration parameters for mel spectrogram computation.
        /// </summary>
        internal class Config
        {
            /// <summary>
            /// Sample rate in Hz. Default: 24000.
            /// </summary>
            public int SampleRate { get; set; } = 24000;

            /// <summary>
            /// FFT window size. Default: 1024.
            /// </summary>
            public int NFft { get; set; } = 1024;

            /// <summary>
            /// Hop length between frames. Default: 256.
            /// </summary>
            public int HopLength { get; set; } = 256;

            /// <summary>
            /// Window length. Default: 1024.
            /// </summary>
            public int WinLength { get; set; } = 1024;

            /// <summary>
            /// Number of mel frequency bins. Default: 128.
            /// </summary>
            public int NumMels { get; set; } = 128;

            /// <summary>
            /// Minimum frequency in Hz. Default: 0.
            /// </summary>
            public float Fmin { get; set; } = 0.0f;

            /// <summary>
            /// Maximum frequency in Hz. Default: 12000.
            /// </summary>
            public float Fmax { get; set; } = 12000.0f;
        }

        // Cache filterbank, window, and twiddle data by the configuration fields that affect them.
        private static readonly System.Collections.Concurrent.ConcurrentDictionary<
                (int sr, int nFft, int hop, int win, int mels, float fmin, float fmax),
                CachedFilterState>
            _cache = new();

        private sealed class CachedFilterState
        {
            // Filterbank [numMels, freqBins] with the nonzero range of each filter
            public readonly SparseFilterbank<float> Filterbank;

            public readonly int NumMels;
            public readonly int FreqBins;

            // Hann window zero-padded to NFft, flat float[NFft]
            public readonly float[] Window;

            public CachedFilterState(float[] filterbank, int numMels, int freqBins, float[] window)
            {
                Filterbank = new SparseFilterbank<float>(filterbank, numMels, freqBins);
                NumMels = numMels;
                FreqBins = freqBins;
                Window = window;
            }
        }

        /// <summary>
        /// Computes the mel spectrogram and writes [T, numMels] directly to <paramref name="dest"/>
        /// (row-major). The layout matches the [1, T, numMels] ORT tensor expected by
        /// <c>ComputeMelOrt</c>. Returns the number of frames written.
        /// </summary>
        public static int ComputeInto(float[] samples, Config config, Span<float> dest)
        {
            if (samples.Length == 0 || config.NFft == 0) return 0;

            var state = GetOrCreateState(config);
            int nFft = config.NFft;
            int hopLen = config.HopLength;
            int freqBins = state.FreqBins;
            int numMels = state.NumMels;

            int padding = (nFft - hopLen) / 2;
            int paddedLen = samples.Length + padding * 2;
            int frameCount = paddedLen < nFft ? 0 : 1 + (paddedLen - nFft) / hopLen;
            if (frameCount == 0) return 0;

            // Buffers are rented and shared across frames. specBuf stores magnitudes [frameCount * freqBins].
            double[] frameBuf = ArrayPool<double>.Shared.Rent(nFft);
            double[] fftRe = ArrayPool<double>.Shared.Rent(freqBins);
            double[] fftIm = ArrayPool<double>.Shared.Rent(freqBins);
            float[] specBuf = ArrayPool<float>.Shared.Rent(freqBins * frameCount);

            try
            {
                var window = state.Window;
                for (int frame = 0; frame < frameCount; frame++)
                {
                    int start = frame * hopLen;

                    int offset = start - padding;
                    if (offset >= 0 && offset + nFft <= samples.Length)
                    {
                        for (int i = 0; i < nFft; i++)
                            frameBuf[i] = samples[offset + i] * window[i];
                    }
                    else
                    {
                        for (int i = 0; i < nFft; i++)
                            frameBuf[i] = ReadPadded(samples, offset + i) * window[i];
                    }

                    PowerSpectrum.RealFft(frameBuf.AsSpan(0, nFft), fftRe, fftIm);

                    int specOff = frame * freqBins;
                    for (int bin = 0; bin < freqBins; bin++)
                    {
                        double re = fftRe[bin], im = fftIm[bin];
                        specBuf[specOff + bin] = (float)Math.Sqrt(re * re + im * im + 1e-9);
                    }
                }

                var fb = state.Filterbank;
                for (int frame = 0; frame < frameCount; frame++)
                {
                    int specOff = frame * freqBins;
                    int dstOff = frame * numMels;
                    for (int m = 0; m < numMels; m++)
                    {
                        var weights = fb.Weights(m);
                        var spec = specBuf.AsSpan(specOff + fb.Start(m), weights.Length);
                        float sum = TensorPrimitives.Dot(weights, spec);
                        dest[dstOff + m] = MathF.Log(MathF.Max(sum, 1e-5f));
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(frameBuf);
                ArrayPool<double>.Shared.Return(fftRe);
                ArrayPool<double>.Shared.Return(fftIm);
                ArrayPool<float>.Shared.Return(specBuf);
            }

            return frameCount;
        }

        /// <summary>Returns the number of mel frames for a signal of <paramref name="sampleCount"/> samples.</summary>
        /// <param name="sampleCount">Total input sample count</param>
        /// <param name="config">Configuration parameters</param>
        /// <returns>Number of mel spectrogram frames</returns>
        public static int FrameCount(int sampleCount, Config config)
        {
            if (sampleCount == 0 || config.NFft == 0) return 0;
            int padding = (config.NFft - config.HopLength) / 2;
            int paddedLen = sampleCount + padding * 2;
            return paddedLen < config.NFft ? 0 : 1 + (paddedLen - config.NFft) / config.HopLength;
        }

        private static CachedFilterState GetOrCreateState(Config cfg)
            => _cache.GetOrAdd(
                (cfg.SampleRate, cfg.NFft, cfg.HopLength, cfg.WinLength,
                 cfg.NumMels, cfg.Fmin, cfg.Fmax),
                static key =>
                {
                    var (sr, nFft, hop, win, numMels, fmin, fmax) = key;
                    var tmpCfg = new Config
                    {
                        SampleRate = sr,
                        NFft = nFft,
                        HopLength = hop,
                        WinLength = win,
                        NumMels = numMels,
                        Fmin = fmin,
                        Fmax = fmax
                    };
                    int freqBins = nFft / 2 + 1;
                    return new CachedFilterState(
                        BuildFilterbankFlat(tmpCfg, freqBins), numMels, freqBins,
                        BuildWindow(win, nFft));
                });

        // Reads signal[i] with reflect padding (edge sample not repeated) without allocating a
        // padded copy. Reflection is periodic with period 2*(len-1), so indices more than one
        // signal length outside the signal (pad > len - 1) still land inside it.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static float ReadPadded(float[] signal, int i)
        {
            int len = signal.Length;
            if ((uint)i < (uint)len) return signal[i];
            if (len == 1) return signal[0];

            int period = 2 * (len - 1);
            int k = i % period;
            if (k < 0) k += period;
            return signal[k < len ? k : period - k];
        }

        private static float[] BuildWindow(int winLength, int nFft)
        {
            // Hann window of winLength, zero-padded/centered to nFft
            var win = new float[nFft];
            int left = (nFft - winLength) / 2;
            for (int i = 0; i < winLength && i < nFft; i++)
                win[left + i] = 0.5f - 0.5f * MathF.Cos(2f * MathF.PI * i / winLength);
            return win;
        }

        // Filterbank construction (cached, flat row-major)
        private static float[] BuildFilterbankFlat(Config config, int nFreqs)
        {
            float fmin = Math.Max(config.Fmin, 0f);
            float fmax = Math.Min(config.Fmax, config.SampleRate / 2f);
            float melMin = HzToMel(fmin), melMax = HzToMel(fmax);

            var melPts = new float[config.NumMels + 2];
            for (int i = 0; i < melPts.Length; i++)
            {
                float t = i / (float)(config.NumMels + 1);
                melPts[i] = MelToHz(melMin + t * (melMax - melMin));
            }

            var fftFreqs = new float[nFreqs];
            for (int i = 0; i < nFreqs; i++)
                fftFreqs[i] = i * config.SampleRate / (float)config.NFft;

            var fb = new float[config.NumMels * nFreqs];
            for (int m = 0; m < config.NumMels; m++)
            {
                float lf = melPts[m], cf = melPts[m + 1], rf = melPts[m + 2];
                float ls = Math.Max(cf - lf, 1e-9f);
                float rs = Math.Max(rf - cf, 1e-9f);
                float enorm = rf > lf ? 2f / (rf - lf) : 0f;
                int off = m * nFreqs;
                for (int k = 0; k < nFreqs; k++)
                {
                    float freq = fftFreqs[k];
                    float lower = (freq - lf) / ls;
                    float upper = (rf - freq) / rs;
                    fb[off + k] = Math.Max(0f, Math.Min(lower, upper)) * enorm;
                }
            }
            return fb;
        }

        private static float HzToMel(float hz)
        {
            const float fSp = 200f / 3f;
            const float minLogHz = 1000f;
            const float minLogMel = minLogHz / fSp;
            float logStep = (float)(Math.Log(6.4) / 27.0);
            return hz < minLogHz
                ? hz / fSp
                : minLogMel + MathF.Log(hz / minLogHz) / logStep;
        }

        private static float MelToHz(float mel)
        {
            const float fSp = 200f / 3f;
            const float minLogHz = 1000f;
            const float minLogMel = minLogHz / fSp;
            float logStep = (float)(Math.Log(6.4) / 27.0);
            return mel < minLogMel
                ? fSp * mel
                : minLogHz * MathF.Exp(logStep * (mel - minLogMel));
        }
    }
}