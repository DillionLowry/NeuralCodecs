using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Qwen3 12 Hz codec. Uses the variable-length export when available, and otherwise stitches the
/// stock fixed-size encoder (1 s) and decoder (25 frames) with overlapping windows.
/// </summary>
internal sealed class CommunityCodec : IQwen3Codec
{
    /// <summary>
    /// Folder name of the variable-length codec next to onnx-community exports, with
    /// tok_encoder.onnx and tok_decoder.onnx.
    /// </summary>
    public const string VariableCodecFolder = "codec-variable";

    /// <summary>
    /// Folder name of the variable-length codec next to NeuralCodecs exports, with
    /// codec_encoder.onnx and vocoder.onnx.
    /// </summary>
    public const string NativeCodecFolder = "codec";

    private static readonly (string Folder, string Encoder, string Decoder)[] Layouts =
    [
        (NativeCodecFolder, "codec_encoder.onnx", "vocoder.onnx"),
        (VariableCodecFolder, "tok_encoder.onnx", "tok_decoder.onnx")
    ];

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
    private readonly CpuFallbackSession _decoder;
    private readonly bool _variableEncoder;
    private readonly bool _variableDecoder;
    private readonly RunOptions _runOptions = new();

    public CommunityCodec(Qwen3ExportManifest manifest, string? codecDirectory, OnnxRuntimeOptions runtimeOptions)
    {
        var variable = FindVariableCodec(manifest.Directory, codecDirectory);
        if (variable is null && manifest.IsNative)
            throw new LoadException(
                $"No variable-length codec was found for {manifest.Directory}. Put a {NativeCodecFolder} folder with " +
                "codec_encoder.onnx and vocoder.onnx in the export or one of its two parents, or pass its directory.",
                "Qwen3TTS", manifest.Directory);
        try
        {
            if (variable is { } files)
            {
                _encoder = Qwen3ExportManifest.OpenFile(files.Encoder, runtimeOptions);
                _decoder = new CpuFallbackSession(files.Decoder, runtimeOptions, "Qwen3 decoder");
            }
            else
            {
                _encoder = manifest.Open("tok_encoder", runtimeOptions);
                _decoder = new CpuFallbackSession(manifest.PathOf("tok_decoder"), runtimeOptions, "Qwen3 decoder");
            }

            _variableEncoder = _encoder.InputMetadata["audio"].Dimensions[2] <= 0;
            _variableDecoder = _decoder.InputMetadata["audio_codes"].Dimensions[1] <= 0;

            // A caller who passed a codec directory or StockCodec chose the codec.
            if (codecDirectory is null && !_variableDecoder)
                Trace.TraceWarning(
                    $"No {NativeCodecFolder} or {VariableCodecFolder} folder was found for {manifest.Directory}. Qwen3 audio is stitched " +
                    $"from fixed decoder windows. Pass {nameof(Qwen3TTS)}.{nameof(Qwen3TTS.StockCodec)} to choose this codec without a warning.");
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned.
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Gets whether decoding is exact rather than stitched from fixed windows.
    /// </summary>
    public bool UsesVariableLengthDecoder => _variableDecoder;

    /// <inheritdoc/>
    public int DecodeUpsampleRate => FrameSamples;

    /// <summary>
    /// Finds the encoder and decoder of a variable-length codec in the given folder, or in a
    /// <see cref="NativeCodecFolder"/> or <see cref="VariableCodecFolder"/> folder in the export
    /// or its two parents.
    /// </summary>
    internal static (string Encoder, string Decoder)? FindVariableCodec(string exportDirectory, string? codecDirectory)
    {
        if (codecDirectory == Qwen3TTS.StockCodec)
            return null;

        if (codecDirectory is not null)
        {
            return CodecFiles(codecDirectory) ?? throw new DirectoryNotFoundException(
                $"{codecDirectory} must contain codec_encoder.onnx and vocoder.onnx, or tok_encoder.onnx and tok_decoder.onnx.");
        }

        var current = new DirectoryInfo(exportDirectory);
        for (var depth = 0; depth < 3 && current is not null; depth++, current = current.Parent)
        {
            foreach (var layout in Layouts)
            {
                if (CodecFiles(Path.Combine(current.FullName, layout.Folder)) is { } files)
                    return files;
            }
        }
        return null;
    }

    /// <summary>Returns the codec files in <paramref name="directory"/> under either naming.</summary>
    private static (string Encoder, string Decoder)? CodecFiles(string directory)
    {
        foreach (var layout in Layouts)
        {
            var encoder = Path.Combine(directory, layout.Encoder);
            var decoder = Path.Combine(directory, layout.Decoder);
            if (File.Exists(encoder) && File.Exists(decoder))
                return (encoder, decoder);
        }
        return null;
    }

    /// <inheritdoc/>
    public List<(long[] Codes, int Frames, int Groups)> Encode(List<float[]> wavs, List<int> sampleRates)
    {
        var encoded = new List<(long[], int, int)>(wavs.Count);
        for (var i = 0; i < wavs.Count; i++)
        {
            var wav = sampleRates[i] == SampleRate
                ? wavs[i]
                : AudioResampler.Resample(wavs[i], sampleRates[i], SampleRate);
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
    /// Decodes through the 25-frame decoder. Shorter input is repeated to fill it and longer input
    /// is decoded in windows.
    /// </summary>
    private float[] DecodeWindowed((long[] Codes, int Frames, int Groups) codes)
    {
        var frames = codes.Frames;
        var groups = codes.Groups;

        if (frames < FixedDecoderFrames)
        {
            var output = new float[frames * FrameSamples];
            var windowCodes = new long[FixedDecoderFrames * groups];
            for (var i = 0; i < FixedDecoderFrames; i++)
                Array.Copy(codes.Codes, i % frames * groups, windowCodes, i * groups, groups);
            using var input = OrtTensor.FromLong(windowCodes, [1, FixedDecoderFrames, groups]);
            using var results = RunDecoder(input);
            results[0].GetTensorDataAsSpan<float>()[..output.Length].CopyTo(output);
            return output;
        }

        return CodecWindows.Decode(
            codes, FixedDecoderFrames, DecoderWarmupFrames, DecoderFadeSamples, FrameSamples, window =>
            {
                using var input = OrtTensor.FromLong(window, [1, FixedDecoderFrames, groups]);
                using var results = RunDecoder(input);
                return results[0].GetTensorDataAsSpan<float>()[..(FixedDecoderFrames * FrameSamples)].ToArray();
            });
    }

    /// <summary>
    /// Runs the decoder, moving it to CPU for this instance if the GPU is out of memory.
    /// </summary>
    private IDisposableReadOnlyCollection<OrtValue> RunDecoder(OrtValue codes) =>
        _decoder.Run(_runOptions, new Dictionary<string, OrtValue>(1) { ["audio_codes"] = codes });

    public void Dispose()
    {
        _encoder?.Dispose();
        _decoder?.Dispose();
        _runOptions.Dispose();
    }
}