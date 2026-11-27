using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Codec tokenizer for encoding and decoding audio at 12 Hz. It handles resampling,
    /// padding, and codec operations.
    /// </summary>
    public class Tokenizer12Hz : IQwen3Codec
    {
        private readonly OrtSession _encode;
        private readonly OrtSession _decode;
        private readonly string _decodePath;
        private readonly bool _decodeOnGpu;
        private OrtSession? _cpuDecode;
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

        private readonly OnnxRuntimeOptions _runtimeOptions;

        /// <summary>
        /// Initializes tokenizer with configurable sample rates and quantizers.
        /// </summary>
        /// <param name="onnxDir">Directory containing tokenizer ONNX models.</param>
        /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
        /// <param name="inputSr">Input audio sample rate. Default: 24000.</param>
        /// <param name="outputSr">Output audio sample rate. Default: 24000.</param>
        /// <param name="encodeDownsampleRate">Downsampling rate for encoding. Default: 1920.</param>
        /// <param name="decodeUpsampleRate">Upsampling rate for decoding. Default: 1920.</param>
        /// <param name="numQuantizers">Number of quantizers in codec. Default: 16.</param>
        /// <param name="paddingValue">Padding value for audio. Default: 0.</param>
        /// <param name="paddingSide">Padding direction: "left" or "right". Default: "right".</param>
        public Tokenizer12Hz(
            string onnxDir,
            OnnxRuntimeOptions? runtimeOptions,
            int inputSr = 24000,
            int outputSr = 24000,
            int encodeDownsampleRate = 1920,
            int decodeUpsampleRate = 1920,
            int numQuantizers = 16,
            float paddingValue = 0f,
            string paddingSide = "right")
        {
            _inputSr = inputSr;
            _outputSr = outputSr;
            _encodeDownsampleRate = encodeDownsampleRate;
            _decodeUpsampleRate = decodeUpsampleRate;
            _paddingValue = paddingValue;
            _padLeft = string.Equals(paddingSide, "left", StringComparison.OrdinalIgnoreCase);
            _runtimeOptions = Qwen3Runtime.Resolve(runtimeOptions);
            _decodePath = $"{onnxDir}/tokenizer12hz_decode.onnx";
            _decodeOnGpu = Qwen3Runtime.UsesCuda(_runtimeOptions);
            try
            {
                _encode = new OrtSession($"{onnxDir}/tokenizer12hz_encode.onnx", _runtimeOptions);
                _decode = new OrtSession(_decodePath, _runtimeOptions);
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
        /// Decodes codec codes back into audio waveforms.
        /// </summary>
        /// <param name="audioCodesList">List of codec codes to decode.</param>
        /// <returns>Decoded audio waveforms and sample rate.</returns>
        public (List<float[]> Wavs, int SampleRate) Decode(
            List<(long[] Codes, int Frames, int Groups)> audioCodesList)
        {
            int B = audioCodesList.Count;

            int maxLen = 0;
            for (int i = 0; i < B; i++)
                if (audioCodesList[i].Frames > maxLen) maxLen = audioCodesList[i].Frames;

            int Q = audioCodesList[0].Groups;

            using var codesOrt = OrtTensor.AllocLong([B, maxLen, Q]);
            var codesSpan = codesOrt.GetTensorMutableDataAsSpan<long>();

            for (int i = 0; i < B; i++)
            {
                var (codes, frames, _) = audioCodesList[i];
                codes.AsSpan().CopyTo(codesSpan.Slice(i * maxLen * Q, frames * Q));
            }

            _decodeFeeds["audio_codes"] = codesOrt;
            using var results = RunDecode();

            var avInfo = results[0].GetTensorTypeAndShape();
            int L = (int)avInfo.Shape[1];
            int resultCount = results.Count;

            ReadOnlySpan<long> outLengths = default;
            bool hasOutLengths = false;
            if (resultCount > 1)
            {
                try
                {
                    outLengths = results[1].GetTensorDataAsSpan<long>();
                    hasOutLengths = true;
                }
                catch { }
            }

            var avSpan = results[0].GetTensorDataAsSpan<float>();
            var wavs = new List<float[]>(B);

            for (int i = 0; i < B; i++)
            {
                var (_, frames, _) = audioCodesList[i];
                int length = Math.Min(frames * _decodeUpsampleRate, L);
                if (hasOutLengths && i < outLengths.Length && outLengths[i] > 0)
                    length = Math.Min(length, (int)outLengths[i]);

                var wav = new float[length];
                avSpan.Slice(i * L, length).CopyTo(wav);
                wavs.Add(wav);
            }

            return (wavs, _outputSr);
        }

        /// <summary>
        /// Runs the decoder, retrying on CPU if the GPU cannot fit it. The exported graph always
        /// synthesizes its full fixed-length buffer, so GPU memory use does not shrink with short audio.
        /// </summary>
        private IDisposableReadOnlyCollection<OrtValue> RunDecode()
        {
            if (_cpuDecode is not null)
                return _cpuDecode.Run(_runOpts, _decodeFeeds);

            try
            {
                return _decode.Run(_runOpts, _decodeFeeds);
            }
            catch (OnnxRuntimeException ex) when (
                _decodeOnGpu && (ex.Message.Contains("BFCArena::AllocateRawInternal", StringComparison.Ordinal)
                    || ex.Message.Contains("out of memory", StringComparison.OrdinalIgnoreCase)))
            {
                Trace.TraceWarning("Qwen3 decoder ran out of GPU memory. Decoding on CPU for this model instance.");
                _cpuDecode = new OrtSession(_decodePath, Qwen3Runtime.ForCpu(_runtimeOptions));
                return _cpuDecode.Run(_runOpts, _decodeFeeds);
            }
        }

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
            _cpuDecode?.Dispose();
            _runOpts?.Dispose();
        }
    }
}