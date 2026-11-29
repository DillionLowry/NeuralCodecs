using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx;

/// <summary>
/// Factory methods that create ONNX Runtime models from a model file or an export directory.
/// </summary>
/// <remarks>
/// Each factory finds the model files, then calls the model's constructor on a worker thread, because
/// creating ONNX Runtime sessions can take several seconds. The returned model owns its sessions; the
/// caller disposes it. To pass explicit file paths, call the model's constructor directly.
/// </remarks>
public static partial class NeuralCodecs
{
    private static readonly string[] EncoderFileNames = ["encoder_model.onnx", "encoder.onnx"];
    private static readonly string[] DecoderFileNames = ["decoder_model.onnx", "decoder.onnx"];
    private static readonly string[] SingleModelFileNames = ["model.onnx"];

    /// <summary>
    /// Creates a <see cref="SNAC"/> codec.
    /// </summary>
    /// <param name="path">An export directory that holds <c>encoder_model.onnx</c> and <c>decoder_model.onnx</c>
    /// (directly or in an <c>onnx</c> subfolder), or the path of a decoder <c>.onnx</c> file for a decoder-only codec.
    /// The encoder is optional in a directory.</param>
    /// <param name="config">The SNAC variant. Null picks <see cref="SNACConfig.SNAC24kHz"/> or
    /// <see cref="SNACConfig.SNAC44kHz"/> from the model's level count; pass
    /// <see cref="SNACConfig.SNAC32kHz"/> explicitly for the 32 kHz export.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created.</param>
    /// <returns>The loaded codec.</returns>
    /// <exception cref="LoadException">The decoder file was not found.</exception>
    public static Task<SNAC> CreateSNACAsync(
        string path,
        SNACConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var (encoder, decoder) = ResolveEncoderDecoder(path, "SNAC");
        return Task.Run(() => encoder is null
            ? new SNAC(decoder, config, runtimeOptions)
            : new SNAC(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>
    /// Creates a <see cref="DAC"/> codec.
    /// </summary>
    /// <param name="path">An export directory that holds <c>encoder_model.onnx</c> and <c>decoder_model.onnx</c>
    /// (directly or in an <c>onnx</c> subfolder), or the path of a decoder <c>.onnx</c> file for a decoder-only codec.
    /// The encoder is optional in a directory.</param>
    /// <param name="config">The DAC variant, such as <see cref="DACConfig.DAC16kHz"/>. Null uses the model's default.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created.</param>
    /// <returns>The loaded codec.</returns>
    /// <exception cref="LoadException">The decoder file was not found.</exception>
    public static Task<DAC> CreateDACAsync(
        string path,
        DACConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var (encoder, decoder) = ResolveEncoderDecoder(path, "DAC");
        return Task.Run(() => encoder is null
            ? new DAC(decoder, config, runtimeOptions)
            : new DAC(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>
    /// Creates a <see cref="Mimi"/> codec.
    /// </summary>
    /// <param name="path">An export directory that holds <c>encoder_model.onnx</c> and <c>decoder_model.onnx</c>
    /// (directly or in an <c>onnx</c> subfolder), or the path of a decoder <c>.onnx</c> file for a decoder-only codec.
    /// The encoder is optional in a directory.</param>
    /// <param name="config">Codec settings. Null uses the model's default.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created.</param>
    /// <returns>The loaded codec.</returns>
    /// <exception cref="LoadException">The decoder file was not found.</exception>
    public static Task<Mimi> CreateMimiAsync(
        string path,
        MimiConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var (encoder, decoder) = ResolveEncoderDecoder(path, "Mimi");
        return Task.Run(() => encoder is null
            ? new Mimi(decoder, config, runtimeOptions)
            : new Mimi(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>
    /// Creates a <see cref="NeMoNano"/> codec.
    /// </summary>
    /// <param name="path">An export directory that holds <c>encoder.onnx</c> and <c>decoder.onnx</c>
    /// (or <c>encoder_model.onnx</c> and <c>decoder_model.onnx</c>, directly or in an <c>onnx</c> subfolder),
    /// or the path of a decoder <c>.onnx</c> file for a decoder-only codec. The encoder is optional in a directory.</param>
    /// <param name="config">Codec settings. Null uses the model's default.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created.</param>
    /// <returns>The loaded codec.</returns>
    /// <exception cref="LoadException">The decoder file was not found.</exception>
    public static Task<NeMoNano> CreateNeMoNanoAsync(
        string path,
        NeMoNanoConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var (encoder, decoder) = ResolveEncoderDecoder(path, "NeMoNano");
        return Task.Run(() => encoder is null
            ? new NeMoNano(decoder, config, runtimeOptions)
            : new NeMoNano(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>
    /// Creates a <see cref="NeuCodec"/>, optionally with its encoder.
    /// </summary>
    /// <param name="decoderPath">The decoder <c>.onnx</c> file, or a directory that holds <c>model.onnx</c>
    /// (or <c>decoder_model.onnx</c>/<c>decoder.onnx</c>, directly or in an <c>onnx</c> subfolder).</param>
    /// <param name="encoderPath">The encoder <c>.onnx</c> file or directory, found the same way. Null creates a
    /// decoder-only codec, on which <see cref="NeuCodec.Encode"/> and <see cref="NeuCodec.EncodeAudio"/> are unavailable.</param>
    /// <param name="config">Codec settings. Its <see cref="NeuCodecConfig.Device"/> selects the decoder device.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created.</param>
    /// <returns>The loaded codec.</returns>
    /// <exception cref="LoadException">A model file was not found.</exception>
    public static Task<NeuCodec> CreateNeuCodecAsync(
        string decoderPath,
        string? encoderPath = null,
        NeuCodecConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var decoder = ResolveSingleModel(decoderPath, "NeuCodec-Decoder", [.. SingleModelFileNames, .. DecoderFileNames]);
        var encoder = encoderPath is null
            ? null
            : ResolveSingleModel(encoderPath, "NeuCodec-Encoder", [.. SingleModelFileNames, .. EncoderFileNames]);

        return Task.Run(() => encoder is null
            ? new NeuCodec(decoder, config, runtimeOptions)
            : new NeuCodec(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>
    /// Creates a <see cref="ParakeetCTC"/> speech recognizer.
    /// </summary>
    /// <param name="path">The <c>model.onnx</c> file, or an export directory that holds it directly or in an
    /// <c>onnx</c> subfolder. <c>tokenizer.json</c> must be next to the model file or in its parent folder.</param>
    /// <param name="config">Model configuration. Null uses <see cref="ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B"/>.</param>
    /// <param name="options">Inference options. Null uses <see cref="ParakeetConfig.InferenceOptions.Default"/>.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="cancellationToken">Cancels the wait before the session is created.</param>
    /// <returns>The loaded recognizer.</returns>
    /// <exception cref="LoadException">The model file was not found.</exception>
    public static Task<ParakeetCTC> CreateParakeetCTCAsync(
        string path,
        ParakeetConfig? config = null,
        ParakeetConfig.InferenceOptions? options = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = ResolveSingleModel(path, "ParakeetCTC", SingleModelFileNames);
        return Task.Run(() => new ParakeetCTC(model, config, options, runtimeOptions), cancellationToken);
    }

    /// <summary>
    /// Asynchronously creates the verified managed Qwen3-TTS implementation.
    /// </summary>
    /// <remarks>Model parameters are read from config.json in <paramref name="path"/>. From
    /// <paramref name="config"/>, only <see cref="Qwen3TTSConfig.Device"/> and
    /// <see cref="Qwen3TTSConfig.TtsModelSize"/> are used.</remarks>
    /// <param name="path">Directory containing config.json, vocab.json, merges.txt, and tokenizer_config.json.</param>
    /// <param name="config">Optional device and model-size selection.</param>
    /// <param name="options">Optional load options. <see cref="ModelLoadOptions.Device"/> takes precedence over the config.</param>
    /// <param name="onnxDirectory">ONNX model directory, or null to find it from the model size.</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Its <see cref="OnnxRuntimeOptions.Device"/> takes precedence over
    /// <paramref name="options"/> and <paramref name="config"/>. The factory defaults to CPU, unlike the
    /// <see cref="Models.Qwen3TTS"/> constructor, which defaults to CUDA.
    /// </param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created.</param>
    /// <returns>The loaded model.</returns>
    public static Task<Models.Qwen3TTS> CreateQwen3TTSAsync(
        string path,
        Qwen3TTSConfig? config = null,
        ModelLoadOptions? options = null,
        string? onnxDirectory = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);

        var device = runtimeOptions?.Device ?? options?.Device ?? config?.Device ?? DeviceConfiguration.CPU;
        var resolved = (runtimeOptions ?? new OnnxRuntimeOptions()) with { Device = device };

        return Task.Run(() =>
        {
            var onnxPath = onnxDirectory ?? Models.Qwen3TTS.ResolveOnnxDirectory(path, config, device.Type == DeviceType.CUDA);
            return new Models.Qwen3TTS(path, onnxPath, resolved);
        }, cancellationToken);
    }

    /// <summary>
    /// Finds the encoder and decoder of a two-graph codec. A file path is a decoder-only codec. A directory is
    /// searched, then its <c>onnx</c> subfolder. The decoder is required and the encoder is optional.
    /// </summary>
    internal static (string? Encoder, string Decoder) ResolveEncoderDecoder(string path, string modelName)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);

        if (File.Exists(path))
            return (null, path);

        if (!Directory.Exists(path))
            throw new LoadException($"{modelName} model path not found: {path}", modelName, path);

        foreach (var dir in CandidateDirectories(path))
        {
            var decoder = FirstExisting(dir, DecoderFileNames);
            if (decoder is not null)
                return (FirstExisting(dir, EncoderFileNames), decoder);
        }

        throw new LoadException(
            $"{modelName} decoder not found in {path}. Expected one of: {string.Join(", ", DecoderFileNames)} " +
            "in the directory or its onnx subfolder.",
            modelName,
            path);
    }

    /// <summary>
    /// Finds a single model file. A file path is returned as is. A directory is searched, then its <c>onnx</c>
    /// subfolder, for the first of <paramref name="fileNames"/>.
    /// </summary>
    internal static string ResolveSingleModel(string path, string modelName, IReadOnlyList<string> fileNames)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);

        if (File.Exists(path))
            return path;

        if (!Directory.Exists(path))
            throw new LoadException($"{modelName} model path not found: {path}", modelName, path);

        foreach (var dir in CandidateDirectories(path))
        {
            var file = FirstExisting(dir, fileNames);
            if (file is not null)
                return file;
        }

        throw new LoadException(
            $"{modelName} model not found in {path}. Expected one of: {string.Join(", ", fileNames)} " +
            "in the directory or its onnx subfolder.",
            modelName,
            path);
    }

    private static IEnumerable<string> CandidateDirectories(string directory)
    {
        yield return directory;
        var onnx = Path.Combine(directory, "onnx");
        if (Directory.Exists(onnx))
            yield return onnx;
    }

    private static string? FirstExisting(string directory, IReadOnlyList<string> fileNames)
    {
        foreach (var name in fileNames)
        {
            var candidate = Path.Combine(directory, name);
            if (File.Exists(candidate))
                return candidate;
        }
        return null;
    }
}
