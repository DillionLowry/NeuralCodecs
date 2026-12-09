using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The encoder and decoder sessions of an ONNX codec, created with one set of runtime options. The
/// encoder is optional, so a decoder-only codec has none.
/// </summary>
internal sealed class CodecSessions : IDisposable
{
    private readonly OnnxSessionManager _manager;
    private readonly string _codecName;

    private CodecSessions(string codecName, OnnxSessionManager manager, InferenceSession? encoder, InferenceSession decoder, OrtMemoryInfo cpuMemory)
    {
        _codecName = codecName;
        _manager = manager;
        Encoder = encoder;
        Decoder = decoder;
        CpuMemory = cpuMemory;
    }

    public InferenceSession? Encoder { get; }

    public InferenceSession Decoder { get; }

    /// <summary>
    /// CPU memory for outputs that are copied to managed arrays.
    /// </summary>
    public OrtMemoryInfo CpuMemory { get; }

    /// <summary>
    /// Creates the sessions. Pass a null <paramref name="encoderPath"/> for a decoder-only codec.
    /// </summary>
    /// <param name="codecName">Name used in exception messages, such as "DAC"</param>
    /// <param name="encoderPath">Encoder model file, or null for none</param>
    /// <param name="decoderPath">Decoder model file</param>
    /// <param name="runtimeOptions">
    /// Caller runtime options. Unset values use the session manager defaults
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="decoderPath"/> is null</exception>
    /// <exception cref="LoadException">A model file is missing or a session cannot be created</exception>
    public static CodecSessions Create(
        string codecName, string? encoderPath, string decoderPath, OnnxRuntimeOptions? runtimeOptions)
    {
        ArgumentNullException.ThrowIfNull(decoderPath);

        if (encoderPath is not null && !File.Exists(encoderPath))
            throw new LoadException($"Encoder model not found at: {encoderPath}", $"{codecName}-Encoder", encoderPath);

        if (!File.Exists(decoderPath))
            throw new LoadException($"Decoder model not found at: {decoderPath}", $"{codecName}-Decoder", decoderPath);

        // The manager tracks every session it creates and disposes them with itself.
        var manager = new OnnxSessionManager(runtimeOptions);
        OrtMemoryInfo? cpuMemory = null;
        try
        {
            var encoder = encoderPath is null ? null : manager.CreateSession(encoderPath);
            var decoder = manager.CreateSession(decoderPath);
            cpuMemory = new OrtMemoryInfo(
                OrtMemoryInfo.allocatorCPU,
                manager.Options.EnableCpuMemArena == true ? OrtAllocatorType.ArenaAllocator : OrtAllocatorType.DeviceAllocator,
                0,
                OrtMemType.Default);
            return new CodecSessions(codecName, manager, encoder, decoder, cpuMemory);
        }
        catch (Exception ex)
        {
            cpuMemory?.Dispose();
            manager.Dispose();
            throw new LoadException($"Error loading {codecName} models: {ex.Message}", ex, codecName, encoderPath ?? decoderPath);
        }
    }

    /// <summary>
    /// Gets the encoder session.
    /// </summary>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    public InferenceSession RequireEncoder() =>
        Encoder ?? throw new CodecException(
            $"{_codecName} was created without an encoder. Use the constructor that takes an encoder path.",
            _codecName,
            CodecOperation.Encoding);

    /// <summary>
    /// Gets the ONNX metadata of the loaded sessions, keyed "encoder" (when loaded) and "decoder".
    /// </summary>
    public IReadOnlyDictionary<string, OnnxSessionManager.ModelMetadataInfo> GetMetadata()
    {
        var metadata = new Dictionary<string, OnnxSessionManager.ModelMetadataInfo>(StringComparer.Ordinal);
        if (Encoder is not null)
            metadata["encoder"] = OnnxSessionManager.GetModelMetadata(Encoder);
        metadata["decoder"] = OnnxSessionManager.GetModelMetadata(Decoder);
        return metadata;
    }

    /// <summary>
    /// Reads the codebook count, dimension 1 of [batch, codebooks, frames], from the decoder input
    /// and the encoder output. Returns null when neither fixes it.
    /// </summary>
    /// <exception cref="LoadException">The encoder and decoder disagree.</exception>
    public int? ReadCodebookCount(string decoderInput, string encoderOutput, string modelPath)
    {
        static int? Count(IReadOnlyDictionary<string, NodeMetadata>? metadata, string name) =>
            metadata is not null && metadata.TryGetValue(name, out var node) &&
            node.Dimensions is { Length: 3 } dims && dims[1] > 0 ? dims[1] : null;

        var decoder = Count(Decoder.InputMetadata, decoderInput);
        var encoder = Count(Encoder?.OutputMetadata, encoderOutput);
        if (decoder is int d && encoder is int e && d != e)
        {
            throw new LoadException(
                $"The {_codecName} encoder produces {e} codebooks but the decoder expects {d}. Use an encoder and decoder from the same export.",
                _codecName, modelPath);
        }

        return decoder ?? encoder;
    }

    /// <summary>
    /// Copies host codes shaped [1, codebooks, frames] (int64 or int32) into <see cref="AudioCodes"/>.
    /// </summary>
    /// <param name="value">Codes in host memory.</param>
    /// <param name="frames">Frames to keep, or null for all of them.</param>
    public AudioCodes ReadCodes(OrtValue value, int? frames = null)
    {
        var info = value.GetTensorTypeAndShape();
        var shape = info.Shape;
        if (shape.Length != 3 || shape[0] != 1)
        {
            throw new CodecException(
                $"{_codecName} encoder returned codes shaped [{string.Join(", ", shape)}], expected [1, codebooks, frames].",
                _codecName, CodecOperation.Encoding);
        }

        var codebooks = (int)shape[1];
        var total = (int)shape[2];
        var keep = Math.Min(frames ?? total, total);
        var data = new long[codebooks * keep];
        for (var q = 0; q < codebooks; q++)
        {
            var row = data.AsSpan(q * keep, keep);
            if (info.ElementDataType == TensorElementType.Int64)
            {
                value.GetTensorDataAsSpan<long>().Slice(q * total, keep).CopyTo(row);
            }
            else if (info.ElementDataType == TensorElementType.Int32)
            {
                var source = value.GetTensorDataAsSpan<int>().Slice(q * total, keep);
                for (var t = 0; t < keep; t++)
                    row[t] = source[t];
            }
            else
            {
                throw new CodecException(
                    $"{_codecName} encoder returned {info.ElementDataType} codes, expected Int64 or Int32.",
                    _codecName, CodecOperation.Encoding);
            }
        }
        return new AudioCodes(data, codebooks, keep);
    }

    /// <summary>
    /// Wraps <paramref name="codes"/> as an int64 tensor shaped [1, codebooks, frames] without copying.
    /// </summary>
    public static OrtValue CreateCodesValue(AudioCodes codes) =>
        OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, codes.Data.AsMemory(), [1, codes.Codebooks, codes.Frames]);

    /// <summary>
    /// Checks that <paramref name="codes"/> has at least one frame and, when <paramref
    /// name="expectedCodebooks"/> is set, that many codebooks.
    /// </summary>
    public void CheckCodes(AudioCodes codes, int? expectedCodebooks, string paramName)
    {
        ArgumentNullException.ThrowIfNull(codes, paramName);
        if (expectedCodebooks is not null && codes.Codebooks != expectedCodebooks)
        {
            throw new ArgumentException(
                $"{_codecName} decodes {expectedCodebooks} codebooks, got {codes.Codebooks}.", paramName);
        }

        if (codes.Frames == 0)
            throw new ArgumentException("Codes must hold at least one frame.", paramName);
    }

    /// <summary>
    /// Wraps read-only audio as ORT input memory. ORT only reads model inputs, so the samples are
    /// not modified.
    /// </summary>
    public static Memory<float> AsInput(ReadOnlyMemory<float> audio) =>
        System.Runtime.InteropServices.MemoryMarshal.AsMemory(audio);

    public void Dispose()
    {
        _manager.Dispose();
        CpuMemory.Dispose();
    }
}