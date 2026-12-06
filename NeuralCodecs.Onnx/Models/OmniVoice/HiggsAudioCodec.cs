using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The Higgs Audio V2 tokenizer used by OmniVoice. It encodes 24 kHz audio to 8 codebooks of
/// 25 Hz codes with three graphs (acoustic encoder, semantic encoder, quantizer) and decodes them
/// with a fourth.
/// </summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use. Calls share the inference sessions and
/// keep their inputs and outputs per call. <see cref="Dispose()"/> waits for running calls, and calls
/// that start afterwards throw <see cref="ObjectDisposedException"/>.
/// </remarks>
public sealed class HiggsAudioCodec : INeuralCodec<AudioCodes>
{
    /// <summary>
    /// Sample rate in Hz of the audio the codec takes and returns.
    /// </summary>
    public const int SampleRate = 24000;

    /// <summary>
    /// Sample rate in Hz of the semantic encoder input. The codec resamples to it internally.
    /// </summary>
    public const int SemanticSampleRate = 16000;

    /// <summary>
    /// Audio samples per code frame.
    /// </summary>
    public const int HopLength = 960;

    /// <summary>
    /// Code frames per second.
    /// </summary>
    public const int FrameRate = SampleRate / HopLength;

    /// <summary>
    /// Number of codebooks.
    /// </summary>
    public const int NumCodebooks = 8;

    private readonly InferenceSession _acoustic;
    private readonly InferenceSession _semantic;
    private readonly InferenceSession _quantizer;
    private readonly InferenceSession _decoder;
    private readonly RunOptions _runOptions = new();

    /// <summary>
    /// Loads the four tokenizer graphs from <paramref name="directory"/>: acoustic_encoder.onnx,
    /// semantic_encoder.onnx, quantizer_encoder.onnx and higgs_decoder.onnx.
    /// </summary>
    /// <param name="directory">Directory holding the graphs.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults (CPU, full graph optimization).</param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The model files are missing or cannot be loaded.</exception>
    public HiggsAudioCodec(string directory, OnnxRuntimeOptions? runtimeOptions = null)
    {
        var options = OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
        {
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
        });

        try
        {
            try
            {
                _acoustic = OnnxSessionFactory.Create(Path.Combine(directory, "acoustic_encoder.onnx"), options);
                _semantic = OnnxSessionFactory.Create(Path.Combine(directory, "semantic_encoder.onnx"), options);
                _quantizer = OnnxSessionFactory.Create(Path.Combine(directory, "quantizer_encoder.onnx"), options);
                _decoder = OnnxSessionFactory.Create(Path.Combine(directory, "higgs_decoder.onnx"), options);
            }
            catch
            {
                _acoustic?.Dispose();
                _semantic?.Dispose();
                _quantizer?.Dispose();
                _decoder?.Dispose();
                _runOptions.Dispose();
                throw;
            }
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("HiggsAudioCodec", directory, ex);
        }
    }

    /// <inheritdoc/>
    public int InputSampleRate => SampleRate;

    /// <inheritdoc/>
    public int OutputSampleRate => SampleRate;

    /// <inheritdoc/>
    public bool CanEncode => true;

    /// <summary>
    /// Encodes 24 kHz mono audio to codes shaped [codebooks, frames].
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty.</exception>
    public AudioCodes Encode(ReadOnlyMemory<float> audio) => AudioCodes.FromArray(EncodeArray(audio.ToArray()));

    /// <summary>
    /// Decodes codes shaped [codebooks, frames] to 24 kHz mono audio.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="codes"/> does not have <see cref="NumCodebooks"/> codebooks or has no frames.</exception>
    public AudioResult Decode(AudioCodes codes)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(codes);
        if (codes.Codebooks != NumCodebooks)
            throw new ArgumentException($"The Higgs codec decodes {NumCodebooks} codebooks, got {codes.Codebooks}.", nameof(codes));
        if (codes.Frames == 0)
            throw new ArgumentException("Codes must hold at least one frame.", nameof(codes));
        return new AudioResult(DecodeCore(codes.Data, codes.Codebooks, codes.Frames), SampleRate);
    }

    /// <inheritdoc/>
    /// <remarks>The result is trimmed to the length of the input.</remarks>
    public AudioResult Run(ReadOnlyMemory<float> audio)
    {
        var decoded = Decode(Encode(audio)).ToArray();
        return new AudioResult(decoded.Length > audio.Length ? decoded[..audio.Length] : decoded, SampleRate);
    }

    /// <summary>
    /// Encodes 24 kHz mono audio to codes shaped (codebooks, frames).
    /// </summary>
    internal long[,] EncodeArray(float[] waveform)
    {
        using var lifetime = _lifetime.Enter();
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
        {
            for (var t = 0; t < length; t++)
                codes[c, t] = values[c * length + t];
        }

        return codes;
    }

    /// <summary>
    /// Decodes codes shaped (codebooks, frames) to 24 kHz mono audio.
    /// </summary>
    internal float[] DecodeArray(long[,] codes)
    {
        using var lifetime = _lifetime.Enter();
        var codebooks = codes.GetLength(0);
        var frames = codes.GetLength(1);
        var flat = new long[codebooks * frames];
        Buffer.BlockCopy(codes, 0, flat, 0, flat.Length * sizeof(long));
        return DecodeCore(flat, codebooks, frames);
    }

    private float[] DecodeCore(long[] flat, int codebooks, int frames)
    {
        using var input = OrtValue.CreateTensorValueFromMemory(flat, [codebooks, 1, frames]);
        using var outputs = _decoder.Run(_runOptions, ["codes"], [input], ["waveform_24k"]);
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }
    private readonly LifetimeGuard _lifetime = new(typeof(HiggsAudioCodec));

    /// <summary>
    /// Releases the four sessions.
    /// </summary>
    public void Dispose()
    {
        if (!_lifetime.TryDispose())
            return;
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