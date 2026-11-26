using System.Buffers;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Audio
{
    /// <summary>
    /// Mel spectrogram computation using Short-Time Fourier Transform and mel-scale filterbank.
    /// Uses caching for FFT twiddle factors and mel filterbank to minimize per-call allocations.
    /// Supports both legacy [numMels, T] output and optimized [T, numMels] direct-write paths.
    /// </summary>
    public class MelSpectrogram
    {
        /// <summary>
        /// Configuration parameters for mel spectrogram computation.
        /// </summary>
        public class Config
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

        // Cached per-config state CreateMelFilterbank and the Hann window only depend on Config
        // values which are fixed for the model's lifetime. We cache them keyed by a value-tuple of
        // the relevant fields so repeated calls to Compute with the same config pay zero
        // recomputation cost.
        private static readonly System.Collections.Concurrent.ConcurrentDictionary<
                (int sr, int nFft, int hop, int win, int mels, float fmin, float fmax),
                CachedFilterState>
            _cache = new();

        private sealed class CachedFilterState
        {
            // Filterbank: flat row-major [numMels, freqBins] float
            public readonly float[] Filterbank;

            public readonly int NumMels;
            public readonly int FreqBins;

            // Hann window zero-padded to NFft, flat float[NFft]
            public readonly float[] Window;

            // Precomputed FFT twiddle factors for each butterfly stage. _twiddles[stage] =
            // Complex[] of length (len/2) where len = 2^(stage+1). Eliminates recomputing wlen/w
            // inside the inner FFT loop every frame.
            public readonly (float cos, float sin)[][] Twiddles;

            public CachedFilterState(
                float[] filterbank, int numMels, int freqBins,
                float[] window,
                (float, float)[][] twiddles)
            {
                Filterbank = filterbank;
                NumMels = numMels;
                FreqBins = freqBins;
                Window = window;
                Twiddles = twiddles;
            }
        }

        /// <summary>
        /// Computes the mel spectrogram and writes the result transposed as [T, numMels] into
        /// <paramref name="dest"/> (row-major). This matches the [1, T, numMels] ORT tensor layout
        /// expected by <c>ComputeMelOrt</c>, eliminating the intermediate <c>float[,]</c>
        /// allocation and the transpose copy that followed it. Returns the number of frames T written.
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

            // Rent buffers from ArrayPool — zero GC pressure for steady-state calls.
            // fftBuf:  complex scratch [nFft] — one rent shared across all frames
            // specBuf: magnitude [freqBins * frameCount] — replaces double[,] spectrogram
            float[] fftRe = ArrayPool<float>.Shared.Rent(nFft);
            float[] fftIm = ArrayPool<float>.Shared.Rent(nFft);
            float[] specBuf = ArrayPool<float>.Shared.Rent(freqBins * frameCount);

            try
            {
                // STFT
                var window = state.Window;
                for (int frame = 0; frame < frameCount; frame++)
                {
                    int start = frame * hopLen;

                    for (int i = 0; i < nFft; i++)
                    {
                        float sample = ReadPadded(samples, start + i - padding, padding);
                        fftRe[i] = sample * window[i];
                        fftIm[i] = 0f;
                    }

                    FFT(fftRe, fftIm, nFft, state.Twiddles);

                    int specOff = frame * freqBins;
                    for (int bin = 0; bin < freqBins; bin++)
                    {
                        float re = fftRe[bin], im = fftIm[bin];
                        specBuf[specOff + bin] = MathF.Sqrt(re * re + im * im + 1e-9f);
                    }
                }

                // Mel filterbank multiply + log, written directly into dest dest layout: [T,
                // numMels] (row = frame, col = mel bin) filterbank layout: [numMels, freqBins] flat row-major
                var fb = state.Filterbank;
                for (int frame = 0; frame < frameCount; frame++)
                {
                    int specOff = frame * freqBins;
                    int dstOff = frame * numMels;
                    for (int m = 0; m < numMels; m++)
                    {
                        int fbOff = m * freqBins;
                        float sum = 0f;
                        for (int k = 0; k < freqBins; k++)
                            sum += fb[fbOff + k] * specBuf[specOff + k];
                        dest[dstOff + m] = MathF.Log(MathF.Max(sum, 1e-5f));
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(fftRe);
                ArrayPool<float>.Shared.Return(fftIm);
                ArrayPool<float>.Shared.Return(specBuf);
            }

            return frameCount;
        }

        /// <summary>
        /// Legacy entry point returning [numMels, T] (column-major for compatibility). Kept for
        /// callers outside hot path; internally uses <see cref="ComputeInto"/> to avoid code duplication.
        /// </summary>
        /// <param name="samples">Input audio samples.</param>
        /// <param name="config">Configuration parameters.</param>
        /// <returns>Mel spectrogram as 2D array [numMels, frameCount].</returns>
        public static float[,] Compute(float[] samples, Config config)
        {
            if (samples.Length == 0 || config.NFft == 0)
                return new float[config.NumMels, 0];

            int padding = (config.NFft - config.HopLength) / 2;
            int paddedLen = samples.Length + padding * 2;
            int T = paddedLen < config.NFft ? 0
                          : 1 + (paddedLen - config.NFft) / config.HopLength;
            if (T == 0)
                return new float[config.NumMels, 0];

            // ComputeInto writes [T, numMels]; we need [numMels, T] for legacy callers.
            var tmp = ArrayPool<float>.Shared.Rent(T * config.NumMels);
            try
            {
                var tmpSpan = tmp.AsSpan(0, T * config.NumMels);
                int frames = ComputeInto(samples, config, tmpSpan);

                var result = new float[config.NumMels, frames];
                for (int t = 0; t < frames; t++)
                    for (int m = 0; m < config.NumMels; m++)
                        result[m, t] = tmp[t * config.NumMels + m];
                return result;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(tmp);
            }
        }

        /// <summary>
        /// Returns the number of mel frames for a signal of <paramref name="sampleCount"/> samples.
        /// </summary>
        /// <param name="sampleCount">Total number of input samples.</param>
        /// <param name="config">Configuration parameters.</param>
        /// <returns>Number of mel spectrogram frames.</returns>
        public static int FrameCount(int sampleCount, Config config)
        {
            if (sampleCount == 0 || config.NFft == 0) return 0;
            int padding = (config.NFft - config.HopLength) / 2;
            int paddedLen = sampleCount + padding * 2;
            return paddedLen < config.NFft ? 0 : 1 + (paddedLen - config.NFft) / config.HopLength;
        }

        // Cached state construction ─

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
                        BuildWindow(win, nFft),
                        BuildTwiddles(nFft));
                });

        // Reflect-pad-free sample access Replaces ReflectPad allocation with an inline
        // index-mapping accessor. Called inside the STFT hot loop; AggressiveInlining keeps
        // overhead minimal.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static float ReadPadded(float[] signal, int i, int pad)
        {
            if ((uint)i < (uint)signal.Length) return signal[i];
            if (signal.Length == 1) return signal[0];
            // Reflect: mirror index back into [0, Length)
            int len = signal.Length;
            if (i < 0) return signal[-i];
            // i >= len
            int reflected = 2 * (len - 1) - i;
            if ((uint)reflected < (uint)len) return signal[reflected];
            return signal[len - 1]; // clamp for extreme over-pad
        }

        // Window construction (cached)
        private static float[] BuildWindow(int winLength, int nFft)
        {
            // Hann window of winLength, zero-padded/centered to nFft
            var win = new float[nFft];
            int left = (nFft - winLength) / 2;
            for (int i = 0; i < winLength && i < nFft; i++)
                win[left + i] = 0.5f - 0.5f * MathF.Cos(2f * MathF.PI * i / winLength);
            return win;
        }

        // Twiddle factor precomputation (cached) For each butterfly stage s, len = 2^(s+1). Stores
        // (cos, sin) pairs for j = 0 .. len/2-1.
        private static (float cos, float sin)[][] BuildTwiddles(int nFft)
        {
            int stages = (int)Math.Log2(nFft);
            var twiddles = new (float, float)[stages][];
            for (int s = 0; s < stages; s++)
            {
                int len = 2 << s;          // 2^(s+1)
                int half = len / 2;
                double angle = -2.0 * Math.PI / len;
                twiddles[s] = new (float, float)[half];
                double wr = 1, wi = 0;
                double wRe = Math.Cos(angle), wIm = Math.Sin(angle);
                for (int j = 0; j < half; j++)
                {
                    twiddles[s][j] = ((float)wr, (float)wi);
                    double newWr = wr * wRe - wi * wIm;
                    wi = wr * wIm + wi * wRe;
                    wr = newWr;
                }
            }
            return twiddles;
        }

        // In-place FFT using separate real/imag float[] ─ Eliminates Complex[] struct array —
        // float[] is cache-friendlier and amenable to SIMD. Twiddles are read from the precomputed cache.
        private static void FFT(float[] re, float[] im, int n, (float cos, float sin)[][] twiddles)
        {
            // Bit-reversal permutation
            int bits = (int)Math.Log2(n);
            for (int i = 0; i < n; i++)
            {
                int j = BitReverse(i, bits);
                if (j > i)
                {
                    (re[i], re[j]) = (re[j], re[i]);
                    (im[i], im[j]) = (im[j], im[i]);
                }
            }

            // Cooley-Tukey butterfly using precomputed twiddles
            for (int s = 0; s < twiddles.Length; s++)
            {
                int len = 2 << s;
                int half = len / 2;
                var tw = twiddles[s];

                for (int i = 0; i < n; i += len)
                {
                    for (int j = 0; j < half; j++)
                    {
                        var (wRe, wIm) = tw[j];
                        int u = i + j, v = i + j + half;

                        float uRe = re[u], uIm = im[u];
                        float vRe = re[v] * wRe - im[v] * wIm;
                        float vIm = re[v] * wIm + im[v] * wRe;

                        re[u] = uRe + vRe; im[u] = uIm + vIm;
                        re[v] = uRe - vRe; im[v] = uIm - vIm;
                    }
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int BitReverse(int n, int bits)
        {
            int r = 0;
            for (int i = 0; i < bits; i++) { r = (r << 1) | (n & 1); n >>= 1; }
            return r;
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

            // Flat [numMels * nFreqs] instead of float[,] — avoids 2D indexing overhead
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