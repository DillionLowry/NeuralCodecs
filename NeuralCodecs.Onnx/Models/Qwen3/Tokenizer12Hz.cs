using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Codec tokenizer for encoding and decoding audio at 12 Hz. It handles resampling,
    /// padding, and codec operations.
    /// </summary>
    internal class Tokenizer12Hz : IQwen3Codec
    {
        private readonly OrtSession _encode;
        private readonly CpuFallbackSession _decode;
        private readonly RunOptions _runOpts = new RunOptions();
        private readonly int _inputSr;
        private readonly int _outputSr;

        /// <inheritdoc/>
        public int OutputSampleRate => _outputSr;

        private readonly int _encodeDownsampleRate;
        private readonly int _decodeUpsampleRate;
        private readonly float _paddingValue;
        private readonly bool _padLeft;

        private readonly Dictionary<string, OrtValue> _encodeFeeds = new(2);
        private readonly Dictionary<string, OrtValue> _decodeFeeds = new(1);

        public int DecodeUpsampleRate => _decodeUpsampleRate;

        // Context decoded ahead of each window after the first, and the crossfade between windows.
        private const int WindowWarmupFrames = 72;
        private const int WindowFadeSamples = 480;

        // Frames that fit the decoder's output buffer, learned from the first run.
        private int _capacityFrames = int.MaxValue;

        /// <summary>
        /// Initializes tokenizer with configurable sample rates and quantizers.
        /// </summary>
        /// <param name="onnxDir">Directory containing tokenizer ONNX models.</param>
        /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
        /// <param name="inputSr">Input audio sample rate. Default: 24000.</param>
        /// <param name="outputSr">Output audio sample rate. Default: 24000.</param>
        /// <param name="encodeDownsampleRate">Downsampling rate for encoding. Default: 1920.</param>
        /// <param name="decodeUpsampleRate">Upsampling rate for decoding. Default: 1920.</param>
        /// <param name="paddingValue">Padding value for audio. Default: 0.</param>
        /// <param name="paddingSide">Padding direction: "left" or "right". Default: "right".</param>
        public Tokenizer12Hz(
            string onnxDir,
            OnnxRuntimeOptions? runtimeOptions,
            int inputSr = 24000,
            int outputSr = 24000,
            int encodeDownsampleRate = 1920,
            int decodeUpsampleRate = 1920,
            float paddingValue = 0f,
            string paddingSide = "right")
        {
            _inputSr = inputSr;
            _outputSr = outputSr;
            _encodeDownsampleRate = encodeDownsampleRate;
            _decodeUpsampleRate = decodeUpsampleRate;
            _paddingValue = paddingValue;
            _padLeft = string.Equals(paddingSide, "left", StringComparison.OrdinalIgnoreCase);
            var options = Qwen3Runtime.Resolve(runtimeOptions);
            try
            {
                _encode = new OrtSession($"{onnxDir}/tokenizer12hz_encode.onnx", options);
                _decode = new CpuFallbackSession($"{onnxDir}/tokenizer12hz_decode.onnx", options, "Qwen3 decoder");
            }
            catch
            {
                // Dispose tolerates the fields that were never assigned.
                Dispose();
                throw;
            }
        }

        /// <summary>
        /// Encodes audio waveforms into codec codes. Handles batch processing with automatic
        /// padding and resampling.
        /// </summary>
        /// <param name="wavs">List of audio waveforms (mono float PCM).</param>
        /// <param name="sampleRates">Sample rates for each waveform.</param>
        /// <returns>List of codec codes tuples (codes array, frame count, group count).</returns>
        public List<(long[] Codes, int Frames, int Groups)> Encode(
            List<float[]> wavs, List<int> sampleRates)
        {
            wavs = Resample(wavs, sampleRates);
            int B = wavs.Count;

            int maxL = 0;
            var realLengths = new int[B];
            for (int i = 0; i < B; i++)
            {
                realLengths[i] = wavs[i].Length;
                if (wavs[i].Length > maxL) maxL = wavs[i].Length;
            }

            var inputOrt = OrtTensor.AllocFloat([B, maxL]);
            var maskOrt = OrtTensor.AllocLong([B, maxL]);

            var inputSpan = inputOrt.GetTensorMutableDataAsSpan<float>();
            var maskSpan = maskOrt.GetTensorMutableDataAsSpan<long>();

            for (int i = 0; i < B; i++)
            {
                var wav = wavs[i];
                int len = wav.Length;
                int start = _padLeft ? maxL - len : 0;

                wav.AsSpan().CopyTo(inputSpan.Slice(i * maxL + start, len));
                maskSpan.Slice(i * maxL + start, len).Fill(1L);

                if (_paddingValue != 0f)
                {
                    if (_padLeft)
                        inputSpan.Slice(i * maxL, maxL - len).Fill(_paddingValue);
                    else
                        inputSpan.Slice(i * maxL + len, maxL - len).Fill(_paddingValue);
                }
            }

            _encodeFeeds["input_values"] = inputOrt;
            _encodeFeeds["padding_mask"] = maskOrt;

            using var results = _encode.Run(_runOpts, _encodeFeeds);
            inputOrt.Dispose();
            maskOrt.Dispose();

            var codesInfo = results[0].GetTensorTypeAndShape();
            int T_out = (int)codesInfo.Shape[1];
            int Q = (int)codesInfo.Shape[2];

            var codesSpan = results[0].GetTensorDataAsSpan<long>();
            var outList = new List<(long[], int, int)>(B);

            for (int i = 0; i < B; i++)
            {
                int effLen = (int)Math.Ceiling(realLengths[i] / (double)_encodeDownsampleRate);
                if (effLen > T_out) effLen = T_out;

                var codes = new long[effLen * Q];
                codesSpan.Slice(i * T_out * Q, effLen * Q).CopyTo(codes);
                outList.Add((codes, effLen, Q));
            }

            return outList;
        }

        /// <summary>
        /// Decodes codec codes back into audio waveforms. The exported graph writes a fixed-length
        /// buffer (about 1023 frames), so longer sequences are decoded in overlapping windows.
        /// </summary>
        /// <param name="audioCodesList">List of codec codes to decode.</param>
        /// <returns>Decoded audio waveforms and sample rate. No frames give no samples.</returns>
        public (List<float[]> Wavs, int SampleRate) Decode(
            List<(long[] Codes, int Frames, int Groups)> audioCodesList)
        {
            var wavs = new float[audioCodesList.Count][];
            var together = new List<int>(audioCodesList.Count);
            for (int i = 0; i < wavs.Length; i++)
            {
                var frames = audioCodesList[i].Frames;
                if (frames == 0)
                    wavs[i] = [];
                else if (frames <= _capacityFrames)
                    together.Add(i);
            }

            if (together.Count > 0)
            {
                var decoded = DecodeBatch([.. together.Select(i => audioCodesList[i])]);
                for (int k = 0; k < together.Count; k++)
                    wavs[together[k]] = decoded[k]!;
            }

            // Left for windows: sequences longer than the buffer, including any the run above cut off.
            for (int i = 0; i < wavs.Length; i++)
                wavs[i] ??= DecodeLong(audioCodesList[i]);

            return ([.. wavs], _outputSr);
        }

        /// <summary>
        /// Decodes sequences in one run. An entry is null when it did not fit the output buffer.
        /// </summary>
        private float[]?[] DecodeBatch(List<(long[] Codes, int Frames, int Groups)> sequences)
        {
            int B = sequences.Count;
            int maxLen = sequences.Max(sequence => sequence.Frames);
            int Q = sequences[0].Groups;

            using var codesOrt = OrtTensor.AllocLong([B, maxLen, Q]);
            var codesSpan = codesOrt.GetTensorMutableDataAsSpan<long>();
            codesSpan.Clear();

            for (int i = 0; i < B; i++)
            {
                var (codes, frames, _) = sequences[i];
                codes.AsSpan(0, frames * Q).CopyTo(codesSpan.Slice(i * maxLen * Q, frames * Q));
            }

            _decodeFeeds["audio_codes"] = codesOrt;
            using var results = RunDecode();

            int L = (int)results[0].GetTensorTypeAndShape().Shape[1];
            _capacityFrames = L / _decodeUpsampleRate;

            ReadOnlySpan<long> outLengths = default;
            bool hasOutLengths = false;
            if (results.Count > 1)
            {
                try
                {
                    outLengths = results[1].GetTensorDataAsSpan<long>();
                    hasOutLengths = true;
                }
                catch { }
            }

            var avSpan = results[0].GetTensorDataAsSpan<float>();
            var wavs = new float[]?[B];

            for (int i = 0; i < B; i++)
            {
                var frames = sequences[i].Frames;
                if (frames > _capacityFrames)
                    continue;

                int length = frames * _decodeUpsampleRate;
                if (hasOutLengths && i < outLengths.Length && outLengths[i] > 0)
                    length = Math.Min(length, (int)outLengths[i]);

                var wav = new float[length];
                avSpan.Slice(i * L, length).CopyTo(wav);
                wavs[i] = wav;
            }

            return wavs;
        }

        private float[] DecodeLong((long[] Codes, int Frames, int Groups) codes)
        {
            var window = _capacityFrames;
            var warmup = Math.Min(WindowWarmupFrames, window / 2);
            return CodecWindows.Decode(
                codes, window, warmup, Math.Min(WindowFadeSamples, warmup * _decodeUpsampleRate), _decodeUpsampleRate,
                part => DecodeBatch([(part, window, codes.Groups)])[0]!);
        }

        /// <summary>
        /// Runs the decoder, retrying on CPU if the GPU cannot fit it. The exported graph always
        /// synthesizes its full fixed-length buffer, so GPU memory use does not shrink with short audio.
        /// </summary>
        private IDisposableReadOnlyCollection<OrtValue> RunDecode() => _decode.Run(_runOpts, _decodeFeeds);

        private List<float[]> Resample(List<float[]> wavs, List<int> sampleRates)
        {
            var result = new List<float[]>(wavs.Count);
            for (int i = 0; i < wavs.Count; i++)
                result.Add(sampleRates[i] != _inputSr
                    ? AudioResampler.ResampleLinear(wavs[i], sampleRates[i], _inputSr)
                    : wavs[i]);
            return result;
        }

        public void Dispose()
        {
            _encode?.Dispose();
            _decode?.Dispose();
            _runOpts?.Dispose();
        }
    }
}