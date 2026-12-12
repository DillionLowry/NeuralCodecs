using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx;

/// <summary>Factory methods that create ONNX Runtime models from a model file or an export directory.</summary>
/// <remarks>Factories find the files and construct the model on a worker thread, since session
/// creation is slow. The caller disposes the model. Use the constructors to pass explicit file paths.</remarks>
public static partial class OnnxModel
{
    private static readonly string[] EncoderFileNames = ["encoder_model.onnx", "encoder.onnx"];
    private static readonly string[] DecoderFileNames = ["decoder_model.onnx", "decoder.onnx"];
    private static readonly string[] SingleModelFileNames = ["model.onnx"];

    /// <summary>Creates a <see cref="Snac"/> codec.</summary>
    /// <param name="path">Export directory holding <c>encoder_model.onnx</c> and
    /// <c>decoder_model.onnx</c>, directly or in an <c>onnx</c> subfolder. Also accepts a decoder
    /// <c>.onnx</c> file for a decoder-only codec. The encoder is optional in a directory</param>
    /// <param name="config">SNAC variant. Null picks <see cref="SnacConfig.Snac24kHz"/> or <see
    /// cref="SnacConfig.Snac44kHz"/> from the level count. Pass <see cref="SnacConfig.Snac32kHz"/>
    /// explicitly for the 32 kHz export</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The decoder file was not found</exception>
    public static Task<Snac> CreateSnacAsync(
        string path,
        SnacConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var (encoder, decoder) = ResolveEncoderDecoder(path, "SNAC");
        return Task.Run(() => encoder is null
            ? new Snac(decoder, config, runtimeOptions)
            : new Snac(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>Creates a <see cref="Dac"/> codec.</summary>
    /// <param name="path">Export directory holding <c>encoder_model.onnx</c> and
    /// <c>decoder_model.onnx</c>, directly or in an <c>onnx</c> subfolder. Also accepts a decoder
    /// <c>.onnx</c> file for a decoder-only codec. The encoder is optional in a directory</param>
    /// <param name="config">DAC variant, such as <see cref="DacConfig.Dac16kHz"/>. Null uses the
    /// model's default</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The decoder file was not found</exception>
    public static Task<Dac> CreateDacAsync(
        string path,
        DacConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var (encoder, decoder) = ResolveEncoderDecoder(path, "DAC");
        return Task.Run(() => encoder is null
            ? new Dac(decoder, config, runtimeOptions)
            : new Dac(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>Creates a <see cref="Mimi"/> codec.</summary>
    /// <param name="path">Export directory holding <c>encoder_model.onnx</c> and
    /// <c>decoder_model.onnx</c>, directly or in an <c>onnx</c> subfolder. Also accepts a decoder
    /// <c>.onnx</c> file for a decoder-only codec. The encoder is optional in a directory</param>
    /// <param name="config">Codec settings. Null uses the model's default</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The decoder file was not found</exception>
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

    /// <summary>Creates a <see cref="NeMoNano"/> codec.</summary>
    /// <param name="path">Export directory holding <c>encoder.onnx</c> and <c>decoder.onnx</c>, or
    /// <c>encoder_model.onnx</c> and <c>decoder_model.onnx</c>, directly or in an <c>onnx</c>
    /// subfolder. Also accepts a decoder <c>.onnx</c> file for a decoder-only codec. The encoder is
    /// optional in a directory</param>
    /// <param name="config">Codec settings. Null uses the model's default</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The decoder file was not found</exception>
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

    /// <summary>Creates a <see cref="NeuCodec"/>, optionally with its encoder.</summary>
    /// <param name="decoderPath">Decoder <c>.onnx</c> file, or a directory holding
    /// <c>model.onnx</c>, <c>decoder_model.onnx</c> or <c>decoder.onnx</c>, directly or in an
    /// <c>onnx</c> subfolder</param>
    /// <param name="encoderPath">Encoder <c>.onnx</c> file or directory, found the same way. Null
    /// creates a decoder-only codec, where <see cref="NeuCodec.Encode"/> and <see
    /// cref="NeuCodec.EncodeAudio"/> are unavailable</param>
    /// <param name="config">Codec settings. Null uses the defaults</param>
    /// <param name="runtimeOptions">ONNX Runtime settings for the encoder, and for the decoder when
    /// <paramref name="decoderRuntimeOptions"/> is null. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="decoderRuntimeOptions">ONNX Runtime settings for the decoder only. Null uses
    /// <paramref name="runtimeOptions"/></param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">A model file was not found</exception>
    public static Task<NeuCodec> CreateNeuCodecAsync(
        string decoderPath,
        string? encoderPath = null,
        NeuCodecConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        OnnxRuntimeOptions? decoderRuntimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var decoder = ResolveSingleModel(decoderPath, "NeuCodec-Decoder", [.. SingleModelFileNames, .. DecoderFileNames]);
        var encoder = encoderPath is null
            ? null
            : ResolveSingleModel(encoderPath, "NeuCodec-Encoder", [.. SingleModelFileNames, .. EncoderFileNames]);

        return Task.Run(() => encoder is null
            ? new NeuCodec(decoder, config, decoderRuntimeOptions ?? runtimeOptions)
            : new NeuCodec(encoder, decoder, config, runtimeOptions, decoderRuntimeOptions), cancellationToken);
    }

    /// <summary>Creates a <see cref="ParakeetCtc"/> speech recognizer.</summary>
    /// <param name="path">The <c>model.onnx</c> file, or an export directory holding it directly or
    /// in an <c>onnx</c> subfolder. <c>tokenizer.json</c> must sit next to the model file or in its
    /// parent folder</param>
    /// <param name="config">Export settings. Null uses <see cref="Models.ParakeetConfig.Parakeet06B"/></param>
    /// <param name="defaultOptions">Transcription settings used when a call leaves them unset. Null
    /// keeps the model defaults</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="cancellationToken">Cancels the wait before the session is created</param>
    /// <returns>The loaded recognizer</returns>
    /// <exception cref="LoadException">The model file was not found</exception>
    public static Task<ParakeetCtc> CreateParakeetCtcAsync(
        string path,
        Models.ParakeetConfig? config = null,
        Models.ParakeetTranscriptionOptions? defaultOptions = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = ResolveSingleModel(path, "ParakeetCTC", SingleModelFileNames);
        return Task.Run(() => new ParakeetCtc(model, config, defaultOptions, runtimeOptions), cancellationToken);
    }

    /// <summary>Loads Qwen3-TTS from the ONNX graphs made by OnnxTools/Qwen3/export_qwen3.py.</summary>
    /// <remarks>Model parameters, including the model size, are read from config.json in <paramref name="path"/>.</remarks>
    /// <param name="path">Graph folder holding the ONNX graphs, their config.json and the tokenizer
    /// files. Also accepts a folder with config.json, vocab.json, merges.txt and
    /// tokenizer_config.json, such as the PyTorch checkpoint</param>
    /// <param name="onnxDirectory">Graph folder with the ONNX graphs and their config.json. Null
    /// uses <paramref name="path"/> when it has them, otherwise finds one from the model size and
    /// type with <see cref="Models.Qwen3Tts.ResolveOnnxDirectory"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Runs on CPU by default. With a CUDA
    /// device and an installed CUDA provider, the cuda_fp16 variant is preferred when <paramref
    /// name="onnxDirectory"/> is null</param>
    /// <param name="codecDirectory">Codec directory with codec_encoder.onnx and vocoder.onnx. Null
    /// searches for a "codec" folder in the graph folder and its two parents</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created</param>
    /// <returns>The loaded model</returns>
    public static Task<Models.Qwen3Tts> CreateQwen3TtsAsync(
        string path,
        string? onnxDirectory = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        string? codecDirectory = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);

        // Without a CUDA provider the sessions run on CPU, where the CPU variants are faster.
        var preferGpu = runtimeOptions?.Device?.Type == DeviceType.CUDA && Runtime.OnnxSessionFactory.IsCudaAvailable;
        return Task.Run(() =>
        {
            var onnxPath = onnxDirectory
                ?? (Models.Qwen3TtsConfig.IsModelFolder(path) ? path : Models.Qwen3Tts.ResolveOnnxDirectory(path, preferGpu: preferGpu));
            return new Models.Qwen3Tts(path, onnxPath, runtimeOptions, codecDirectory);
        }, cancellationToken);
    }

    /// <summary>Finds the encoder and decoder of a two-graph codec. A file path is a decoder-only
    /// codec. A directory is searched, then its <c>onnx</c> subfolder. The decoder is required and
    /// the encoder is optional.</summary>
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

    /// <summary>Finds a single model file. A file path is returned as is. A directory is searched,
    /// then its <c>onnx</c> subfolder, for the first of <paramref name="fileNames"/>.</summary>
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