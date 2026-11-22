using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Utils;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// NeuCodec ONNX encoder for converting 16 kHz audio to 50 Hz FSQ codes.
/// Use the model produced by python_tools/conversion-scripts/neucodec/export_encoder_onnx.py.
/// </summary>
public sealed class NeuCodecEncoder : IDisposable
{
    public const int SampleRate = NeuCodecFeatureExtractor.SampleRate;

    private const int PadMultiple = 320;

    private readonly InferenceSession _session;
    private readonly OnnxSessionManager _sessionManager;
    private readonly NeuCodecFeatureExtractor _featureExtractor = new();
    private bool _disposed;

    public NeuCodecEncoder(string modelPath, DecodingOptions? options = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Encoder model file not found: {modelPath}");

        options ??= DecodingOptions.Default;

        try
        {
            _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
            {
                Device = options.Provider == ExecutionProvider.CUDA
                    ? DeviceConfiguration.CUDA(0)
                    : DeviceConfiguration.CPU,
                OptimizationLevel = options.OptimizationLevel,
                EnableMemoryPattern = true,
                IntraOpNumThreads = options.IntraOpNumThreads,
                InterOpNumThreads = options.InterOpNumThreads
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
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("audio", new DenseTensor<float>(padded, [1, 1, padded.Length])),
                NamedOnnxValue.CreateFromTensor("input_features",
                    new DenseTensor<float>(features, [1, frames, NeuCodecFeatureExtractor.FeatureSize]))
            };

            using var results = _session.Run(inputs);
            var codes = results[0].AsTensor<long>();
            var output = new int[codes.Length];
            var index = 0;
            foreach (var code in codes)
                output[index++] = checked((int)code);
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
