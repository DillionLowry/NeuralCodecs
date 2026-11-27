using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The encoder and decoder sessions of an ONNX codec, created with one set of runtime options.
/// The encoder is optional, so a decoder-only codec has none.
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

    /// <summary>CPU memory for outputs that are copied to managed arrays.</summary>
    public OrtMemoryInfo CpuMemory { get; }

    /// <summary>
    /// Creates the sessions. Pass a null <paramref name="encoderPath"/> for a decoder-only codec.
    /// </summary>
    /// <param name="codecName">Name used in exception messages, such as "DAC".</param>
    /// <param name="encoderPath">Encoder model file, or null for none.</param>
    /// <param name="decoderPath">Decoder model file.</param>
    /// <param name="runtimeOptions">Caller runtime options. Unset values use the session manager defaults.</param>
    /// <exception cref="ArgumentNullException"><paramref name="decoderPath"/> is null.</exception>
    /// <exception cref="LoadException">A model file is missing or a session cannot be created.</exception>
    public static CodecSessions Create(string codecName, string? encoderPath, string decoderPath, OnnxRuntimeOptions? runtimeOptions)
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

    public void Dispose()
    {
        _manager.Dispose();
        CpuMemory.Dispose();
    }
}
