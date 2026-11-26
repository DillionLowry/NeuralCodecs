using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models.NeuCodec;

/// <summary>
/// NeuCodec ONNX encoder for converting 16 kHz audio to 50 Hz FSQ codes. Use the model produced by python_tools/conversion-scripts/neucodec/export_encoder_onnx.py.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed class NeuCodecEncoder : IDisposable
{
    public const int SampleRate = NeuCodecFeatureExtractor.SampleRate;

    private const int PadMultiple = 320;
    private static readonly string[] InputNames = ["audio", "input_features"];

    private readonly InferenceSession _session;
    private readonly OnnxSessionManager _sessionManager;
    private readonly NeuCodecFeatureExtractor _featureExtractor = new();
    private bool _disposed;

    public NeuCodecEncoder(string modelPath, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Encoder model file not found: {modelPath}");

        try
        {
            _sessionManager = new OnnxSessionManager(runtimeOptions, new OnnxRuntimeOptions
            {
                Device = DeviceConfiguration.CUDA(),
                IntraOpNumThreads = Environment.ProcessorCount,
                InterOpNumThreads = 1
            });
            _session = _sessionManager.CreateSession(modelPath);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            _sessionManager?.Dispose();
            throw new LoadException($"Failed to load NeuCodec encoder: {ex.Message}", ex, "NeuCodec-Encoder", modelPath);
        }
    }

    /// <summary>
    /// Encodes mono 16 kHz audio to FSQ codes.
    /// </summary>
    public int[] Encode(ReadOnlySpan<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        // Matches NeuCodec._prepare_audio, which always adds 1 to 320 samples of padding.
        var padded = new float[audio.Length + PadMultiple - audio.Length % PadMultiple];
        audio.CopyTo(padded);

        var (features, frames) = _featureExtractor.Extract(padded);

        try
        {
            using var audioValue = OrtValue.CreateTensorValueFromMemory(padded, [1, 1, padded.Length]);
            using var featureValue = OrtValue.CreateTensorValueFromMemory(
                features, [1, frames, NeuCodecFeatureExtractor.FeatureSize]);
            using var runOptions = new RunOptions();
            using var results = _session.Run(runOptions, InputNames, [audioValue, featureValue], [_session.OutputNames[0]]);

            var codes = results[0].GetTensorDataAsSpan<long>();
            var output = new int[codes.Length];
            for (var i = 0; i < codes.Length; i++)
                output[i] = checked((int)codes[i]);
            return output;
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Failed to encode audio: {ex.Message}", "NeuCodec", CodecOperation.Encoding, innerException: ex);
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;

        _session.Dispose();
        _sessionManager.Dispose();
        _disposed = true;
    }
}