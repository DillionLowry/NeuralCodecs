namespace NeuralCodecs.Onnx.Models.NeuCodec;

/// <summary>
/// Computes the Kaldi-style filterbank features NeuCodec's semantic encoder expects. This matches
/// SeamlessM4TFeatureExtractor as configured by facebook/w2v-bert-2.0.
/// </summary>
public sealed class NeuCodecFeatureExtractor
{
    public const int SampleRate = 16000;
    public const int FeatureSize = NumMelBins * Stride;

    /// <summary>
    /// Fewest samples <see cref="Extract"/> accepts: two 400-sample frames with a 160-sample hop.
    /// </summary>
    public const int MinSamples = FrameLength + HopLength;

    private const int FrameLength = 400;
    private const int HopLength = 160;
    private const int FftLength = 512;
    private const int NumFrequencyBins = FftLength / 2 + 1;
    private const int NumMelBins = 80;
    private const int Stride = 2;
    private const double MinFrequency = 20;
    private const double MaxFrequency = SampleRate / 2.0;
    private const double Preemphasis = 0.97;
    private const double MelFloor = 1.192092955078125e-07;
    private const float VarianceFloor = 1e-7f;
    private const float PaddingValue = 1f;
    private const float PcmScale = 32768f;

    private readonly double[] _window = new double[FrameLength];
    private readonly double[][] _melFilters;
    private readonly double[] _twiddleReal = new double[FftLength / 2];
    private readonly double[] _twiddleImag = new double[FftLength / 2];
    private readonly int[] _bitReversal = new int[FftLength];

    public NeuCodecFeatureExtractor()
    {
        for (var i = 0; i < FrameLength; i++)
            _window[i] = Math.Pow(0.5 - 0.5 * Math.Cos(2 * Math.PI * i / (FrameLength - 1)), 0.85);

        _melFilters = CreateMelFilters();

        for (var i = 0; i < FftLength / 2; i++)
        {
            var angle = -2 * Math.PI * i / FftLength;
            _twiddleReal[i] = Math.Cos(angle);
            _twiddleImag[i] = Math.Sin(angle);
        }

        var bits = System.Numerics.BitOperations.Log2((uint)FftLength);
        for (var i = 0; i < FftLength; i++)
        {
            var reversed = 0;
            for (var bit = 0; bit < bits; bit++)
                reversed |= ((i >> bit) & 1) << (bits - 1 - bit);
            _bitReversal[i] = reversed;
        }
    }

    /// <summary>
    /// Extracts features from mono 16 kHz audio.
    /// </summary>
    /// <returns>Row-major features with shape [frames, 160].</returns>
    public (float[] Features, int Frames) Extract(ReadOnlySpan<float> audio)
    {
        var rawFrames = audio.Length < FrameLength ? 0 : 1 + (audio.Length - FrameLength) / HopLength;
        if (rawFrames < 2)
            throw new ArgumentException(
                $"Audio must contain at least {MinSamples} samples at {SampleRate} Hz.", nameof(audio));

        var mel = new float[rawFrames * NumMelBins];
        var real = new double[FftLength];
        var imag = new double[FftLength];
        var power = new double[NumFrequencyBins];

        for (var frame = 0; frame < rawFrames; frame++)
        {
            ComputePowerSpectrum(audio.Slice(frame * HopLength, FrameLength), real, imag, power);

            for (var m = 0; m < NumMelBins; m++)
            {
                var filter = _melFilters[m];
                var energy = 0.0;
                for (var bin = 0; bin < NumFrequencyBins; bin++)
                    energy += filter[bin] * power[bin];
                mel[frame * NumMelBins + m] = (float)Math.Log(Math.Max(MelFloor, energy));
            }
        }

        NormalizePerMelBin(mel, rawFrames);

        // The reference pads to an even frame count before stacking adjacent frames.
        var paddedFrames = rawFrames + rawFrames % Stride;
        var stacked = new float[paddedFrames * NumMelBins];
        mel.CopyTo(stacked, 0);
        stacked.AsSpan(mel.Length).Fill(PaddingValue);
        return (stacked, paddedFrames / Stride);
    }

    private void ComputePowerSpectrum(ReadOnlySpan<float> frame, double[] real, double[] imag, double[] power)
    {
        Span<double> buffer = stackalloc double[FrameLength];
        var mean = 0.0;
        for (var i = 0; i < FrameLength; i++)
        {
            buffer[i] = frame[i] * PcmScale;
            mean += buffer[i];
        }

        mean /= FrameLength;
        for (var i = 0; i < FrameLength; i++)
            buffer[i] -= mean;

        for (var i = FrameLength - 1; i > 0; i--)
            buffer[i] -= Preemphasis * buffer[i - 1];
        buffer[0] *= 1 - Preemphasis;

        Array.Clear(real);
        Array.Clear(imag);
        for (var i = 0; i < FrameLength; i++)
            real[_bitReversal[i]] = buffer[i] * _window[i];

        Transform(real, imag);

        for (var bin = 0; bin < NumFrequencyBins; bin++)
        {
            // The reference stores FFT output as complex64 before taking the magnitude.
            double re = (float)real[bin], im = (float)imag[bin];
            power[bin] = re * re + im * im;
        }
    }

    private void Transform(double[] real, double[] imag)
    {
        for (var size = 2; size <= FftLength; size *= 2)
        {
            var half = size / 2;
            var step = FftLength / size;
            for (var start = 0; start < FftLength; start += size)
            {
                for (var k = 0; k < half; k++)
                {
                    var wr = _twiddleReal[k * step];
                    var wi = _twiddleImag[k * step];
                    var j = start + k + half;
                    var tr = real[j] * wr - imag[j] * wi;
                    var ti = real[j] * wi + imag[j] * wr;
                    real[j] = real[start + k] - tr;
                    imag[j] = imag[start + k] - ti;
                    real[start + k] += tr;
                    imag[start + k] += ti;
                }
            }
        }
    }

    private static void NormalizePerMelBin(float[] mel, int frames)
    {
        for (var m = 0; m < NumMelBins; m++)
        {
            var mean = 0.0;
            for (var frame = 0; frame < frames; frame++)
                mean += mel[frame * NumMelBins + m];
            mean /= frames;

            var variance = 0.0;
            for (var frame = 0; frame < frames; frame++)
            {
                var delta = mel[frame * NumMelBins + m] - mean;
                variance += delta * delta;
            }

            variance /= frames - 1;
            var scale = Math.Sqrt(variance + VarianceFloor);
            for (var frame = 0; frame < frames; frame++)
                mel[frame * NumMelBins + m] = (float)((mel[frame * NumMelBins + m] - mean) / scale);
        }
    }

    private static double HertzToMel(double hertz) => 1127.0 * Math.Log(1.0 + hertz / 700.0);

    private static double[][] CreateMelFilters()
    {
        var minMel = HertzToMel(MinFrequency);
        var maxMel = HertzToMel(MaxFrequency);
        var edges = new double[NumMelBins + 2];
        for (var i = 0; i < edges.Length; i++)
            edges[i] = minMel + (maxMel - minMel) * i / (edges.Length - 1);

        var binWidth = (double)SampleRate / FftLength;
        var filters = new double[NumMelBins][];
        for (var m = 0; m < NumMelBins; m++)
        {
            filters[m] = new double[NumFrequencyBins];
            for (var bin = 0; bin < NumFrequencyBins; bin++)
            {
                var mel = HertzToMel(binWidth * bin);
                var rising = (mel - edges[m]) / (edges[m + 1] - edges[m]);
                var falling = (edges[m + 2] - mel) / (edges[m + 2] - edges[m + 1]);
                filters[m][bin] = Math.Max(0, Math.Min(rising, falling));
            }
        }

        return filters;
    }
}