using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models.OmniVoice;

/// <summary>
/// Runs the four Higgs Audio V2 tokenizer graphs used by OmniVoice.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed class HiggsAudioCodec : IDisposable
{
    public const int SampleRate = 24000;
    public const int SemanticSampleRate = 16000;
    public const int HopLength = 960;
    public const int FrameRate = SampleRate / HopLength;

    private readonly InferenceSession _acoustic;
    private readonly InferenceSession _semantic;
    private readonly InferenceSession _quantizer;
    private readonly InferenceSession _decoder;
    private readonly RunOptions _runOptions = new();

    public HiggsAudioCodec(string directory, OnnxRuntimeOptions? runtimeOptions = null)
    {
        var options = OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
        {
            Device = DeviceConfiguration.CUDA(),
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
        });

        try
        {
            _acoustic = OnnxSessionFactory.Create(Path.Combine(directory, "acoustic_encoder.onnx"), options);
            _semantic = OnnxSessionFactory.Create(Path.Combine(directory, "semantic_encoder.onnx"), options);
            _quantizer = OnnxSessionFactory.Create(Path.Combine(directory, "quantizer_encoder.onnx"), options);
            _decoder = OnnxSessionFactory.Create(Path.Combine(directory, "higgs_decoder.onnx"), options);
        }
        catch
        {
            // Release whatever loaded before the failure; the fields are still null for the rest.
            _acoustic?.Dispose();
            _semantic?.Dispose();
            _quantizer?.Dispose();
            _decoder?.Dispose();
            _runOptions.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Encodes 24 kHz mono audio to codes shaped (codebooks, frames).
    /// </summary>
    public long[,] Encode(float[] waveform)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(waveform);
        if (waveform.Length == 0)
            throw new ArgumentException("Reference audio is empty.", nameof(waveform));

        var (acoustic, acousticFrames) = RunFeatures(_acoustic, "waveform_24k", "acoustic_features",
            waveform, [1, 1, waveform.Length]);
        var waveform16k = AudioResampler.Resample(waveform, SampleRate, SemanticSampleRate);
        var (semantic, semanticFrames) = RunFeatures(_semantic, "waveform_16k", "semantic_features",
            waveform16k, [1, waveform16k.Length]);

        var frames = Math.Min(acousticFrames, semanticFrames);
        const int acousticChannels = 256;
        const int semanticChannels = 768;
        using var acousticValue = OrtValue.CreateTensorValueFromMemory(
            Trim(acoustic, acousticChannels, acousticFrames, frames), [1, acousticChannels, frames]);
        using var semanticValue = OrtValue.CreateTensorValueFromMemory(
            Trim(semantic, semanticChannels, semanticFrames, frames), [1, semanticChannels, frames]);
        using var outputs = _quantizer.Run(_runOptions,
            ["acoustic_features", "semantic_features"], [acousticValue, semanticValue], ["codes"]);

        var shape = outputs[0].GetTensorTypeAndShape().Shape;
        var values = outputs[0].GetTensorDataAsSpan<long>();
        var codebooks = (int)shape[0];
        var length = (int)shape[2];
        var codes = new long[codebooks, length];
        for (var c = 0; c < codebooks; c++)
            for (var t = 0; t < length; t++)
                codes[c, t] = values[c * length + t];
        return codes;
    }

    /// <summary>
    /// Decodes codes shaped (codebooks, frames) to 24 kHz mono audio.
    /// </summary>
    public float[] Decode(long[,] codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var codebooks = codes.GetLength(0);
        var frames = codes.GetLength(1);
        var flat = new long[codebooks * frames];
        Buffer.BlockCopy(codes, 0, flat, 0, flat.Length * sizeof(long));

        using var input = OrtValue.CreateTensorValueFromMemory(flat, [codebooks, 1, frames]);
        using var outputs = _decoder.Run(_runOptions, ["codes"], [input], ["waveform_24k"]);
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }

    private bool _disposed;

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _acoustic.Dispose();
        _semantic.Dispose();
        _quantizer.Dispose();
        _decoder.Dispose();
        _runOptions.Dispose();
    }

    private (float[] Values, int Frames) RunFeatures(
        InferenceSession session, string inputName, string outputName, float[] samples, long[] shape)
    {
        using var input = OrtValue.CreateTensorValueFromMemory(samples, shape);
        using var outputs = session.Run(_runOptions, [inputName], [input], [outputName]);
        var outputShape = outputs[0].GetTensorTypeAndShape().Shape;
        return (outputs[0].GetTensorDataAsSpan<float>().ToArray(), (int)outputShape[2]);
    }

    private static float[] Trim(float[] features, int channels, int sourceFrames, int frames)
    {
        if (sourceFrames == frames)
            return features;

        var trimmed = new float[channels * frames];
        for (var channel = 0; channel < channels; channel++)
            Array.Copy(features, channel * sourceFrames, trimmed, channel * frames, frames);
        return trimmed;
    }
}