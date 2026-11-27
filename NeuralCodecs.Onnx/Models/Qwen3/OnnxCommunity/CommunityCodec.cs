using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Models.Qwen3.OnnxCommunity;

/// <summary>
/// Qwen3 12 Hz codec. Uses the variable-length export when available, and otherwise stitches the
/// stock fixed-size encoder (1 s) and decoder (25 frames) with overlapping windows.
/// </summary>
internal sealed class CommunityCodec : IQwen3Codec
{
    /// <summary>
    /// Folder name of the variable-length codec export.
    /// </summary>
    public const string VariableCodecFolder = "codec-variable";

    private const int SampleRate = 24000;

    /// <inheritdoc/>
    public int OutputSampleRate => SampleRate;

    private const int FrameSamples = 1920;
    private const int FixedDecoderFrames = 25;
    private const int FixedEncoderSamples = 24000;
    private const int FixedEncoderValidFrames = 12;
    private const int EncoderWarmupFrames = 8;
    private const int EncoderKeepFrames = 4;
    private const int DecoderWarmupFrames = 12;
    private const int DecoderFadeSamples = 480;

    private readonly OrtSession _encoder;
    private readonly OrtSession _decoder;
    private readonly string _decoderPath;
    private readonly bool _decoderOnGpu;
    private readonly bool _variableEncoder;
    private readonly bool _variableDecoder;
    private readonly RunOptions _runOptions = new();
    private OrtSession? _cpuDecoder;

    private readonly OnnxRuntimeOptions _runtimeOptions;

    public CommunityCodec(CommunityManifest manifest, string? codecDirectory, OnnxRuntimeOptions runtimeOptions)
    {
        _runtimeOptions = runtimeOptions;
        var variable = FindVariableCodec(manifest.Directory, codecDirectory);
        _decoderPath = variable is not null
            ? Path.Combine(variable, "tok_decoder.onnx")
            : Path.Combine(manifest.Directory, "tok_decoder.onnx");
        try
        {
            if (variable is not null)
            {
                _encoder = CommunityManifest.OpenFile(Path.Combine(variable, "tok_encoder.onnx"), runtimeOptions);
                _decoder = CommunityManifest.OpenFile(_decoderPath, runtimeOptions);
            }
            else
            {
                _encoder = manifest.Open("tok_encoder", runtimeOptions);
                _decoder = manifest.Open("tok_decoder", runtimeOptions);
            }

            _variableEncoder = _encoder.InputMetadata["audio"].Dimensions[2] <= 0;
            _variableDecoder = _decoder.InputMetadata["audio_codes"].Dimensions[1] <= 0;
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned.
            Dispose();
            throw;
        }
        _decoderOnGpu = Qwen3Runtime.UsesCuda(runtimeOptions);
    }

    /// <summary>
    /// Gets whether decoding is exact rather than stitched from fixed windows.
    /// </summary>
    public bool UsesVariableLengthDecoder => _variableDecoder;

    /// <inheritdoc/>
    public int DecodeUpsampleRate => FrameSamples;

    /// <summary>
    /// Finds a variable-length codec in the given folder, the export, or its two parents.
    /// </summary>
    internal static string? FindVariableCodec(string exportDirectory, string? codecDirectory)
    {
        if (codecDirectory == Qwen3TTS.StockCodec)
            return null;

        if (codecDirectory is not null)
        {
            if (!HasCodec(codecDirectory))
                throw new DirectoryNotFoundException(
                    $"{codecDirectory} must contain tok_encoder.onnx and tok_decoder.onnx.");
            return codecDirectory;
        }

        var current = new DirectoryInfo(exportDirectory);
        for (var depth = 0; depth < 3 && current is not null; depth++, current = current.Parent)
        {
            var candidate = Path.Combine(current.FullName, VariableCodecFolder);
            if (HasCodec(candidate))
                return candidate;
        }
        return null;
    }

    private static bool HasCodec(string directory) =>
        File.Exists(Path.Combine(directory, "tok_encoder.onnx")) &&
        File.Exists(Path.Combine(directory, "tok_decoder.onnx"));

    /// <inheritdoc/>
    public List<(long[] Codes, int Frames, int Groups)> Encode(List<float[]> wavs, List<int> sampleRates)
    {
        var encoded = new List<(long[], int, int)>(wavs.Count);
        for (var i = 0; i < wavs.Count; i++)
        {
            var wav = sampleRates[i] == SampleRate
                ? wavs[i]
                : AudioResampler.ResampleLinear(wavs[i], sampleRates[i], SampleRate);
            if (wav.Length == 0)
                throw new ArgumentException("Audio to encode must not be empty.", nameof(wavs));
            encoded.Add(_variableEncoder ? EncodeWhole(wav) : EncodeWindowed(wav));
        }
        return encoded;
    }

    /// <inheritdoc/>
    public (List<float[]> Wavs, int SampleRate) Decode(List<(long[] Codes, int Frames, int Groups)> audioCodesList)
    {
        var wavs = new List<float[]>(audioCodesList.Count);
        foreach (var codes in audioCodesList)
        {
            if (codes.Frames == 0)
                wavs.Add([]);
            else
                wavs.Add(_variableDecoder ? DecodeWhole(codes) : DecodeWindowed(codes));
        }
        return (wavs, SampleRate);
    }

    private (long[], int, int) EncodeWhole(float[] wav)
    {
        using var audio = OrtTensor.FromFloat(wav, [1, 1, wav.Length]);
        return RunEncoder(audio);
    }

    private (long[], int, int) RunEncoder(OrtValue audio)
    {
        var feeds = new Dictionary<string, OrtValue>(1) { ["audio"] = audio };
        using var results = _encoder.Run(_runOptions, feeds);
        var shape = results[0].GetTensorTypeAndShape().Shape;
        return (results[0].GetTensorDataAsSpan<long>().ToArray(), (int)shape[1], (int)shape[2]);
    }

    /// <summary>
    /// Encodes through the 1 s encoder. Each window after the first starts early so its kept frames
    /// have warmed-up context.
    /// </summary>
    private (long[], int, int) EncodeWindowed(float[] wav)
    {
        var totalFrames = (int)Math.Ceiling(wav.Length / (double)FrameSamples);
        long[]? output = null;
        var groups = 0;
        var frame = 0;
        var window = new float[FixedEncoderSamples];
        while (frame < totalFrames)
        {
            var start = Math.Max(frame - EncoderWarmupFrames, 0);
            var startSample = start * FrameSamples;
            Array.Clear(window);
            Array.Copy(wav, startSample, window, 0, Math.Min(FixedEncoderSamples, wav.Length - startSample));

            using var audio = OrtTensor.FromFloat(window, [1, 1, FixedEncoderSamples]);
            var (codes, _, codeGroups) = RunEncoder(audio);
            groups = codeGroups;
            output ??= new long[totalFrames * groups];

            var skip = frame - start;
            var take = Math.Min(Math.Min(EncoderKeepFrames, totalFrames - frame), FixedEncoderValidFrames - skip);
            Array.Copy(codes, skip * groups, output, frame * groups, take * groups);
            frame += take;
        }
        return (output!, totalFrames, groups);
    }

    private float[] DecodeWhole((long[] Codes, int Frames, int Groups) codes)
    {
        using var input = OrtTensor.FromLong(codes.Codes, [1, codes.Frames, codes.Groups]);
        using var results = RunDecoder(input);
        var wav = new float[codes.Frames * FrameSamples];
        results[0].GetTensorDataAsSpan<float>()[..wav.Length].CopyTo(wav);
        return wav;
    }

    /// <summary>
    /// Decodes through the 25-frame decoder. Each window restarts the decoder's state, so it starts
    /// early and joins the previous window with a short crossfade.
    /// </summary>
    private float[] DecodeWindowed((long[] Codes, int Frames, int Groups) codes)
    {
        var frames = codes.Frames;
        var groups = codes.Groups;
        var output = new float[frames * FrameSamples];
        var windowCodes = new long[FixedDecoderFrames * groups];

        if (frames < FixedDecoderFrames)
        {
            for (var i = 0; i < FixedDecoderFrames; i++)
                Array.Copy(codes.Codes, i % frames * groups, windowCodes, i * groups, groups);
            using var input = OrtTensor.FromLong(windowCodes, [1, FixedDecoderFrames, groups]);
            using var results = RunDecoder(input);
            results[0].GetTensorDataAsSpan<float>()[..output.Length].CopyTo(output);
            return output;
        }

        var start = 0;
        var writtenFrames = 0;
        while (writtenFrames < frames)
        {
            Array.Copy(codes.Codes, start * groups, windowCodes, 0, windowCodes.Length);
            using var input = OrtTensor.FromLong(windowCodes, [1, FixedDecoderFrames, groups]);
            using var results = RunDecoder(input);
            var window = results[0].GetTensorDataAsSpan<float>();

            var joinSample = writtenFrames * FrameSamples;
            var windowOrigin = start * FrameSamples;
            if (writtenFrames > 0)
            {
                for (var i = 0; i < DecoderFadeSamples; i++)
                {
                    var sample = joinSample - DecoderFadeSamples + i;
                    var amount = (i + 0.5f) / DecoderFadeSamples;
                    output[sample] = output[sample] * (1f - amount) + window[sample - windowOrigin] * amount;
                }
            }

            var endFrame = start + FixedDecoderFrames;
            window[(joinSample - windowOrigin)..(endFrame * FrameSamples - windowOrigin)]
                .CopyTo(output.AsSpan(joinSample));
            writtenFrames = endFrame;
            start = Math.Min(start + FixedDecoderFrames - DecoderWarmupFrames, frames - FixedDecoderFrames);
        }
        return output;
    }

    /// <summary>
    /// Runs the decoder, moving it to CPU for this instance if the GPU is out of memory.
    /// </summary>
    private IDisposableReadOnlyCollection<OrtValue> RunDecoder(OrtValue codes)
    {
        var feeds = new Dictionary<string, OrtValue>(1) { ["audio_codes"] = codes };
        if (_cpuDecoder is not null)
            return _cpuDecoder.Run(_runOptions, feeds);

        try
        {
            return _decoder.Run(_runOptions, feeds);
        }
        catch (OnnxRuntimeException ex) when (
            _decoderOnGpu && (ex.Message.Contains("BFCArena::AllocateRawInternal", StringComparison.Ordinal)
                || ex.Message.Contains("out of memory", StringComparison.OrdinalIgnoreCase)))
        {
            Trace.TraceWarning("Qwen3 decoder ran out of GPU memory. Decoding on CPU for this model instance.");
            _cpuDecoder = CommunityManifest.OpenFile(_decoderPath, Qwen3Runtime.ForCpu(_runtimeOptions));
            return _cpuDecoder.Run(_runOptions, feeds);
        }
    }

    public void Dispose()
    {
        _encoder?.Dispose();
        _decoder?.Dispose();
        _cpuDecoder?.Dispose();
        _runOptions.Dispose();
    }
}