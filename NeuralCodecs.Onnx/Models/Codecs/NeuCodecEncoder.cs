using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// NeuCodec ONNX encoder for converting 16 kHz audio to 50 Hz FSQ codes. Use the model produced by python_tools/conversion-scripts/neucodec/export_encoder_onnx.py.
/// </summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use. Calls share the inference sessions and
/// keep their inputs and outputs per call. <see cref="Dispose()"/> waits for running calls, and calls
/// that start afterwards throw <see cref="ObjectDisposedException"/>.
/// </remarks>
public sealed class NeuCodecEncoder : IDisposable
{
    /// <summary>
    /// Sample rate the encoder expects, in Hz.
    /// </summary>
    public const int SampleRate = NeuCodecFeatureExtractor.SampleRate;

    private const int PadMultiple = 320;

    /// <summary>
    /// Fewest samples <see cref="Encode"/> accepts (20 ms at 16 kHz). The audio is padded to the
    /// next multiple of 320 samples, and the padded audio must hold two feature frames.
    /// </summary>
    public const int MinSamples =
        (NeuCodecFeatureExtractor.MinSamples + PadMultiple - 1) / PadMultiple * PadMultiple - PadMultiple;
    private static readonly string[] InputNames = ["audio", "input_features"];

    private readonly InferenceSession _session;
    private readonly OnnxSessionManager _sessionManager;
    private readonly NeuCodecFeatureExtractor _featureExtractor = new();
    private readonly LifetimeGuard _lifetime = new(typeof(NeuCodecEncoder));

    /// <summary>
    /// Loads the NeuCodec encoder graph.
    /// </summary>
    /// <param name="modelPath">Path to the encoder ONNX file.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <exception cref="ArgumentNullException"><paramref name="modelPath"/> is null or empty.</exception>
    public NeuCodecEncoder(string modelPath, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new LoadException($"Encoder model file not found: {modelPath}", "NeuCodec-Encoder", modelPath);

        try
        {
            _sessionManager = new OnnxSessionManager(runtimeOptions, new OnnxRuntimeOptions
            {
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
    /// <exception cref="ArgumentException">
    /// <paramref name="audio"/> is shorter than <see cref="MinSamples"/>.
    /// </exception>
    /// <exception cref="CodecException">The encoder model failed.</exception>
    public int[] Encode(ReadOnlySpan<float> audio)
    {
        using var lifetime = _lifetime.Enter();
        if (audio.Length < MinSamples)
        {
            throw new ArgumentException(
                $"Audio must contain at least {MinSamples} samples ({MinSamples * 1000 / SampleRate} ms) at {SampleRate} Hz, but has {audio.Length}.",
                nameof(audio));
        }

        // Pad to a multiple of 320 samples, matching NeuCodec._prepare_audio.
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
        catch (Exception ex) when (ex is not CodecException and not ObjectDisposedException)
        {
            throw new CodecException($"Failed to encode audio: {ex.Message}", "NeuCodec", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Releases the encoder session.
    /// </summary>
    public void Dispose()
    {
        if (!_lifetime.TryDispose())
            return;

        _session.Dispose();
        _sessionManager.Dispose();
    }
}