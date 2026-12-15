using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Audio;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>Qwen3 12.5 Hz codec: codec_encoder.onnx and vocoder.onnx from OnnxTools/Qwen3
/// (export_encoder.py and export_decoder.py), which process a whole sequence in one run. Each frame
/// is 1920 samples at 24 kHz (80 ms, 12.5 Hz).</summary>
internal sealed class Qwen3Codec : IDisposable
{
    /// <summary>Folder name of the codec, which every model size and type shares.</summary>
    public const string FolderName = "codec";

    private const string EncoderFile = "codec_encoder.onnx";
    private const string DecoderFile = "vocoder.onnx";
    private const int SampleRate = 24000;
    private const int FrameSamples = 1920;

    private readonly OrtSession _encoder;
    private readonly CpuFallbackSession _decoder;
    private readonly RunOptions _runOptions = new();
    private readonly CudaGraphCaptureLock _captureLock;

    /// <summary>Locates the codec and creates its sessions.</summary>
    /// <param name="onnxDirectory">Folder of the talker graphs, used to search for the codec</param>
    /// <param name="codecDirectory">Codec folder, or null to search for a <see cref="FolderName"/>
    /// folder in <paramref name="onnxDirectory"/> and its two parents</param>
    /// <param name="runtimeOptions">Resolved runtime options</param>
    /// <param name="captureLock">Lock of the talker's CUDA graphs, entered shared around every codec run</param>
    /// <exception cref="LoadException">No codec was found</exception>
    /// <exception cref="DirectoryNotFoundException"><paramref name="codecDirectory"/> lacks the
    /// codec files</exception>
    public Qwen3Codec(string onnxDirectory, string? codecDirectory, OnnxRuntimeOptions runtimeOptions, CudaGraphCaptureLock captureLock)
    {
        _captureLock = captureLock;
        var files = FindCodec(onnxDirectory, codecDirectory) ?? throw new LoadException(
            $"No codec was found for {onnxDirectory}. Put a {FolderName} folder with {EncoderFile} and {DecoderFile} " +
            "in that folder or one of its two parents, or pass its directory.",
            "Qwen3TTS", onnxDirectory);
        try
        {
            _encoder = new OrtSession(files.Encoder, runtimeOptions);
            _decoder = new CpuFallbackSession(files.Decoder, runtimeOptions, "Qwen3 decoder");
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned.
            Dispose();
            throw;
        }
    }

    /// <summary>Gets the sample rate of decoded audio.</summary>
    public int OutputSampleRate => SampleRate;

    /// <summary>Gets the number of output samples per code frame.</summary>
    public int DecodeUpsampleRate => FrameSamples;

    /// <summary>Finds the encoder and decoder in <paramref name="codecDirectory"/>, or in a <see
    /// cref="FolderName"/> folder in <paramref name="onnxDirectory"/> or its two parents.</summary>
    internal static (string Encoder, string Decoder)? FindCodec(string onnxDirectory, string? codecDirectory)
    {
        if (codecDirectory is not null)
        {
            return CodecFiles(codecDirectory)
                ?? throw new DirectoryNotFoundException($"{codecDirectory} must contain {EncoderFile} and {DecoderFile}.");
        }

        var current = new DirectoryInfo(onnxDirectory);
        for (var depth = 0; depth < 3 && current is not null; depth++, current = current.Parent)
        {
            if (CodecFiles(Path.Combine(current.FullName, FolderName)) is { } files)
                return files;
        }
        return null;
    }

    private static (string Encoder, string Decoder)? CodecFiles(string directory)
    {
        var encoder = Path.Combine(directory, EncoderFile);
        var decoder = Path.Combine(directory, DecoderFile);
        return File.Exists(encoder) && File.Exists(decoder) ? (encoder, decoder) : null;
    }

    /// <summary>Encodes waveforms to code frames.</summary>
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
            using var audio = OrtTensor.FromFloat(wav, [1, 1, wav.Length]);
            var feeds = new Dictionary<string, OrtValue>(1) { ["audio"] = audio };
            using var scope = _captureLock.EnterRun();
            using var results = _encoder.Run(_runOptions, feeds);
            var shape = results[0].GetTensorTypeAndShape().Shape;
            encoded.Add((results[0].GetTensorDataAsSpan<long>().ToArray(), (int)shape[1], (int)shape[2]));
        }
        return encoded;
    }

    /// <summary>Decodes code frames to waveforms.</summary>
    public (List<float[]> Wavs, int SampleRate) Decode(List<(long[] Codes, int Frames, int Groups)> audioCodesList)
    {
        var wavs = new List<float[]>(audioCodesList.Count);
        foreach (var (codes, frames, groups) in audioCodesList)
        {
            if (frames == 0)
            {
                wavs.Add([]);
                continue;
            }
            // The decoder moves to CPU for this instance if the GPU is out of memory.
            using var input = OrtTensor.FromLong(codes, [1, frames, groups]);
            using var scope = _captureLock.EnterRun();
            using var results = _decoder.Run(_runOptions, new Dictionary<string, OrtValue>(1) { ["audio_codes"] = input });
            wavs.Add(results[0].GetTensorDataAsSpan<float>()[..(frames * FrameSamples)].ToArray());
        }
        return (wavs, SampleRate);
    }

    public void Dispose()
    {
        _encoder?.Dispose();
        _decoder?.Dispose();
        _runOptions.Dispose();
    }
}