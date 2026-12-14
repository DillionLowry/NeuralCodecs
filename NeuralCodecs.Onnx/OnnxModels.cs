using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Hub;
using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Onnx.Text;

namespace NeuralCodecs.Onnx;

/// <summary>Factory methods that create ONNX Runtime models from local files or from a download.</summary>
/// <remarks>Overloads that take a path find the files in a model file or an export directory.
/// Overloads that take a <see cref="ModelSource"/> download the files on first use and reuse the
/// cache afterward. A null source uses the model's default in <see cref="ModelSources"/>, and
/// <see cref="ModelDownloadOptions"/> sets the cache, token and progress. Factories construct the
/// model on a worker thread, since session creation is slow. The caller disposes the model. Use the
/// constructors to pass explicit file paths.</remarks>
public static class OnnxModels
{
    private static readonly string[] EncoderFileNames = ["encoder_model.onnx", "encoder.onnx"];
    private static readonly string[] DecoderFileNames = ["decoder_model.onnx", "decoder.onnx"];
    private static readonly string[] SingleModelFileNames = ["model.onnx"];
    private const string GenAiConfigFileName = "genai_config.json";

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
            ? Snac.FromDecoder(decoder, config, runtimeOptions)
            : new Snac(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>Downloads a <see cref="Snac"/> codec and creates it.</summary>
    /// <param name="source">Files to download. Null uses <see cref="ModelSources.Snac24kHz"/></param>
    /// <param name="config">SNAC variant. Null reads it from the downloaded config.json</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The download failed, or the decoder is not among the
    /// downloaded files</exception>
    public static async Task<Snac> CreateSnacAsync(
        ModelSource? source = null,
        SnacConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.Snac24kHz, downloadOptions, cancellationToken).ConfigureAwait(false);
        return await CreateSnacAsync(model.Directory, config, runtimeOptions, cancellationToken).ConfigureAwait(false);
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
            ? Dac.FromDecoder(decoder, config, runtimeOptions)
            : new Dac(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>Downloads a <see cref="Dac"/> codec and creates it.</summary>
    /// <param name="source">Files to download. Null uses <see cref="ModelSources.Dac44kHz"/></param>
    /// <param name="config">DAC variant. Null reads it from the downloaded config.json</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The download failed, or the decoder is not among the
    /// downloaded files</exception>
    public static async Task<Dac> CreateDacAsync(
        ModelSource? source = null,
        DacConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.Dac44kHz, downloadOptions, cancellationToken).ConfigureAwait(false);
        return await CreateDacAsync(model.Directory, config, runtimeOptions, cancellationToken).ConfigureAwait(false);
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
            ? Mimi.FromDecoder(decoder, config, runtimeOptions)
            : new Mimi(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>Downloads a <see cref="Mimi"/> codec and creates it.</summary>
    /// <param name="source">Files to download. Null uses <see cref="ModelSources.Mimi"/></param>
    /// <param name="config">Codec settings. Null reads them from the downloaded config.json</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The download failed, or the decoder is not among the
    /// downloaded files</exception>
    public static async Task<Mimi> CreateMimiAsync(
        ModelSource? source = null,
        MimiConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.Mimi, downloadOptions, cancellationToken).ConfigureAwait(false);
        return await CreateMimiAsync(model.Directory, config, runtimeOptions, cancellationToken).ConfigureAwait(false);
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
            ? NeMoNano.FromDecoder(decoder, config, runtimeOptions)
            : new NeMoNano(encoder, decoder, config, runtimeOptions), cancellationToken);
    }

    /// <summary>Downloads a <see cref="NeMoNano"/> codec and creates it.</summary>
    /// <param name="source">Files to download. Null uses <see cref="ModelSources.NeMoNano0_6Kbps"/></param>
    /// <param name="config">Codec settings. Null selects the variant from the export</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The download failed, or the decoder is not among the
    /// downloaded files</exception>
    public static async Task<NeMoNano> CreateNeMoNanoAsync(
        ModelSource? source = null,
        NeMoNanoConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.NeMoNano0_6Kbps, downloadOptions, cancellationToken).ConfigureAwait(false);
        return await CreateNeMoNanoAsync(model.Directory, config, runtimeOptions, cancellationToken).ConfigureAwait(false);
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
            ? NeuCodec.FromDecoder(decoder, config, decoderRuntimeOptions ?? runtimeOptions)
            : new NeuCodec(encoder, decoder, config, runtimeOptions, decoderRuntimeOptions), cancellationToken);
    }

    /// <summary>Downloads a <see cref="NeuCodec"/>, optionally with its encoder, and creates it.</summary>
    /// <param name="decoderSource">Decoder files. Null uses <see
    /// cref="ModelSources.NeuCodecDecoder"/>, which is gated: accept its terms on Hugging Face and
    /// log in with <c>hf auth login</c></param>
    /// <param name="encoderSource">Encoder files, such as <see
    /// cref="ModelSources.NeuCodecEncoder"/>. Null creates a decoder-only codec</param>
    /// <param name="config">Codec settings. Null uses the defaults</param>
    /// <param name="runtimeOptions">ONNX Runtime settings for the encoder, and for the decoder when
    /// <paramref name="decoderRuntimeOptions"/> is null. Runs on CPU by default</param>
    /// <param name="decoderRuntimeOptions">ONNX Runtime settings for the decoder only. Null uses
    /// <paramref name="runtimeOptions"/></param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The download failed, or a model file is not among the
    /// downloaded files</exception>
    public static async Task<NeuCodec> CreateNeuCodecAsync(
        ModelSource? decoderSource = null,
        ModelSource? encoderSource = null,
        NeuCodecConfig? config = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        OnnxRuntimeOptions? decoderRuntimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var decoder = await DownloadAsync(decoderSource ?? ModelSources.NeuCodecDecoder, downloadOptions, cancellationToken).ConfigureAwait(false);
        var encoder = encoderSource is null
            ? null
            : await DownloadAsync(encoderSource, downloadOptions, cancellationToken).ConfigureAwait(false);

        return await CreateNeuCodecAsync(decoder.Directory, encoder?.Directory, config, runtimeOptions, decoderRuntimeOptions, cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>Downloads the <see cref="HiggsAudioCodec"/> graphs and creates the codec.</summary>
    /// <param name="source">Files to download. Null uses <see cref="ModelSources.HiggsAudioCodec"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded codec</returns>
    /// <exception cref="LoadException">The download failed, or acoustic_encoder.onnx is not among
    /// the downloaded files</exception>
    public static async Task<HiggsAudioCodec> CreateHiggsAudioCodecAsync(
        ModelSource? source = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.HiggsAudioCodec, downloadOptions, cancellationToken).ConfigureAwait(false);
        var directory = FolderOf(model, "acoustic_encoder.onnx");
        return await Task.Run(() => new HiggsAudioCodec(directory, runtimeOptions), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Creates a <see cref="ParakeetCtc"/> speech recognizer.</summary>
    /// <param name="path">The <c>model.onnx</c> file, or an export directory holding it directly or
    /// in an <c>onnx</c> subfolder. <c>tokenizer.json</c> must sit next to the model file or in its
    /// parent folder</param>
    /// <param name="config">Export settings. Null uses <see cref="ParakeetConfig.Parakeet06B"/></param>
    /// <param name="defaultOptions">Transcription settings used when a call leaves them unset. Null
    /// keeps the model defaults</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="cancellationToken">Cancels the wait before the session is created</param>
    /// <returns>The loaded recognizer</returns>
    /// <exception cref="LoadException">The model file was not found</exception>
    public static Task<ParakeetCtc> CreateParakeetCtcAsync(
        string path,
        ParakeetConfig? config = null,
        ParakeetTranscriptionOptions? defaultOptions = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = ResolveSingleModel(path, "ParakeetCTC", SingleModelFileNames);
        return Task.Run(() => new ParakeetCtc(model, config, defaultOptions, runtimeOptions), cancellationToken);
    }

    /// <summary>Downloads a <see cref="ParakeetCtc"/> speech recognizer and creates it.</summary>
    /// <param name="source">Files to download. Null uses <see cref="ModelSources.ParakeetCtc"/></param>
    /// <param name="config">Export settings. Null uses <see cref="ParakeetConfig.Parakeet06B"/></param>
    /// <param name="defaultOptions">Transcription settings used when a call leaves them unset. Null
    /// keeps the model defaults</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the session is created</param>
    /// <returns>The loaded recognizer</returns>
    /// <exception cref="LoadException">The download failed, or the model file is not among the
    /// downloaded files</exception>
    public static async Task<ParakeetCtc> CreateParakeetCtcAsync(
        ModelSource? source = null,
        ParakeetConfig? config = null,
        ParakeetTranscriptionOptions? defaultOptions = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.ParakeetCtc, downloadOptions, cancellationToken).ConfigureAwait(false);
        return await CreateParakeetCtcAsync(model.Directory, config, defaultOptions, runtimeOptions, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads a <see cref="NemotronStreamingAsr"/> speech recognizer and creates it.</summary>
    /// <param name="source">Files to download. Null uses <see cref="ModelSources.Nemotron"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="languageIndex">Raw lang_id passed to the encoder. Null uses the runtime default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the model loads</param>
    /// <returns>The loaded recognizer</returns>
    /// <exception cref="LoadException">The download failed, or genai_config.json is not among the
    /// downloaded files</exception>
    public static async Task<NemotronStreamingAsr> CreateNemotronStreamingAsrAsync(
        ModelSource? source = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        int? languageIndex = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.Nemotron, downloadOptions, cancellationToken).ConfigureAwait(false);
        var directory = FolderOf(model, "genai_config.json");
        return await Task.Run(() => new NemotronStreamingAsr(directory, runtimeOptions, languageIndex), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads <see cref="Chatterbox"/> and creates it.</summary>
    /// <param name="source">Files to download. Null uses <see cref="ModelSources.Chatterbox"/>.
    /// Pass <see cref="ModelSources.ChatterboxTurbo"/> for Turbo</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">The download failed, or a model file is missing</exception>
    public static async Task<Chatterbox> CreateChatterboxAsync(
        ModelSource? source = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.Chatterbox, downloadOptions, cancellationToken).ConfigureAwait(false);
        return await Task.Run(() => new Chatterbox(model.Directory, runtimeOptions), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads <see cref="KittenTts"/> and creates it.</summary>
    /// <param name="espeakDataPath">Directory containing the espeak-ng library and data</param>
    /// <param name="source">Files to download. Null uses <see cref="ModelSources.KittenTtsMini"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the session is created</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">The download failed, or a model file is missing</exception>
    public static async Task<KittenTts> CreateKittenTtsAsync(
        string espeakDataPath,
        ModelSource? source = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(espeakDataPath);
        var model = await DownloadAsync(source ?? ModelSources.KittenTtsMini, downloadOptions, cancellationToken).ConfigureAwait(false);
        var directory = FolderOf(model, "kitten_config.json");
        return await Task.Run(() => new KittenTts(directory, espeakDataPath, runtimeOptions), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads <see cref="KokoroTts"/> and creates it.</summary>
    /// <param name="source">Files to download, with exactly one .onnx file and the voices folder.
    /// Null uses <see cref="ModelSources.Kokoro"/></param>
    /// <param name="espeakConfig">espeak-ng library and data paths. Null uses the defaults</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the session is created</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">The download failed, it holds more than one .onnx file, or a
    /// model file is missing</exception>
    public static async Task<KokoroTts> CreateKokoroTtsAsync(
        ModelSource? source = null,
        EspeakConfig? espeakConfig = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.Kokoro, downloadOptions, cancellationToken).ConfigureAwait(false);
        var modelPath = model.FindSingleByExtension(".onnx");
        var voices = Path.Combine(model.Directory, "voices");
        return await Task.Run(() => new KokoroTts(modelPath, voices, espeakConfig, null, runtimeOptions), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads <see cref="Maya1"/> and its SNAC decoder and creates the model.</summary>
    /// <param name="source">Language model files. Null uses <see cref="ModelSources.Maya1"/>, an
    /// fp16 export that needs CUDA to run at a usable speed</param>
    /// <param name="snacSource">SNAC 24 kHz files. Null downloads the decoder of <see cref="ModelSources.Snac24kHz"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the model loads</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">A download failed, or a model file is missing</exception>
    public static async Task<Maya1> CreateMaya1Async(
        ModelSource? source = null,
        ModelSource? snacSource = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.Maya1, downloadOptions, cancellationToken).ConfigureAwait(false);
        var snacDecoder = await DownloadSnacDecoderAsync(snacSource, downloadOptions, cancellationToken).ConfigureAwait(false);
        var directory = FolderOf(model, "genai_config.json");
        return await Task.Run(() => new Maya1(directory, snacDecoder, runtimeOptions), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads <see cref="NeuTts"/> and its NeuCodec decoder and creates the model.</summary>
    /// <param name="source">Language model files. Null uses <see cref="ModelSources.NeuTts"/>
    /// (fp32). <see cref="ModelSources.NeuTtsBf16"/> is faster on CUDA</param>
    /// <param name="codecSource">NeuCodec decoder files. Null uses <see
    /// cref="ModelSources.NeuCodecDecoder"/>, which is gated: accept its terms on Hugging Face and
    /// log in with <c>hf auth login</c></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults,
    /// which run on CPU. The codec decoder keeps its own device, CPU</param>
    /// <param name="espeakConfig">espeak-ng settings for the phonemizer. Null uses the defaults</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the model loads</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">A download failed, or a model file is missing</exception>
    public static async Task<NeuTts> CreateNeuTtsAsync(
        ModelSource? source = null,
        ModelSource? codecSource = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        EspeakConfig? espeakConfig = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.NeuTts, downloadOptions, cancellationToken).ConfigureAwait(false);
        var codec = await DownloadAsync(codecSource ?? ModelSources.NeuCodecDecoder, downloadOptions, cancellationToken).ConfigureAwait(false);
        var directory = FolderOf(model, "genai_config.json");
        var codecPath = ResolveSingleModel(codec.Directory, "NeuCodec-Decoder", [.. SingleModelFileNames, .. DecoderFileNames]);
        return await Task.Run(() => new NeuTts(directory, codecPath, runtimeOptions, espeakConfig), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads <see cref="OmniVoiceTts"/> and creates it.</summary>
    /// <param name="source">Files to download, with one omnivoice_core.onnx. Null uses <see
    /// cref="ModelSources.OmniVoice"/>. <see cref="ModelSources.OmniVoiceFp16"/> is faster on CUDA</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="transcriber">Optional speech recognizer for references with no transcript</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">The download failed, or a model file is missing</exception>
    public static async Task<OmniVoiceTts> CreateOmniVoiceTtsAsync(
        ModelSource? source = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        Func<float[], int, string>? transcriber = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.OmniVoice, downloadOptions, cancellationToken).ConfigureAwait(false);
        var directory = FolderOf(model, "tokenizer.json");
        var coreDirectory = FolderOf(model, "omnivoice_core.onnx");
        return await Task.Run(() => new OmniVoiceTts(directory, coreDirectory, runtimeOptions, transcriber), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads <see cref="Orpheus"/> and its SNAC decoder and creates the model.</summary>
    /// <param name="source">Language model files. Null uses <see cref="ModelSources.Orpheus"/>, an
    /// fp16 export that needs CUDA to run at a usable speed, with the library's GenAI config</param>
    /// <param name="snacSource">SNAC 24 kHz files. Null downloads the decoder of <see cref="ModelSources.Snac24kHz"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the model loads</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">A download failed, or a model file is missing</exception>
    public static async Task<Orpheus> CreateOrpheusAsync(
        ModelSource? source = null,
        ModelSource? snacSource = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadGenAiModelAsync(source ?? ModelSources.Orpheus, "Orpheus", downloadOptions, cancellationToken).ConfigureAwait(false);
        var snacDecoder = await DownloadSnacDecoderAsync(snacSource, downloadOptions, cancellationToken).ConfigureAwait(false);
        return await Task.Run(() => new Orpheus(model.Directory, snacDecoder, runtimeOptions), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads <see cref="OuteTts"/> and its DAC speech codec and creates the model.</summary>
    /// <param name="source">Language model files. Null uses <see cref="ModelSources.OuteTts"/> (1B,
    /// non-commercial), an fp16 export that needs CUDA to run at a usable speed, with the library's
    /// GenAI config</param>
    /// <param name="dacSource">DAC speech codec files. Null uses <see
    /// cref="ModelSources.DacSpeech"/>. Its encoder enables speaker profiles</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the model loads</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">A download failed, or a model file is missing</exception>
    public static async Task<OuteTts> CreateOuteTtsAsync(
        ModelSource? source = null,
        ModelSource? dacSource = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadGenAiModelAsync(source ?? ModelSources.OuteTts, "OuteTTS", downloadOptions, cancellationToken).ConfigureAwait(false);
        var dac = await DownloadAsync(dacSource ?? ModelSources.DacSpeech, downloadOptions, cancellationToken).ConfigureAwait(false);
        var (encoder, decoder) = ResolveEncoderDecoder(dac.Directory, "DAC");
        return await Task.Run(() => new OuteTts(model.Directory, encoder, decoder, runtimeOptions), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads a Piper voice and creates a <see cref="PiperSynthesizer"/>.</summary>
    /// <param name="espeakDataPath">espeak-ng data directory</param>
    /// <param name="source">Files to download, with exactly one .onnx file and its .onnx.json. Null
    /// uses <see cref="ModelSources.Piper"/>. <see cref="ModelSources.PiperVoice"/> selects another voice</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the session is created</param>
    /// <returns>The loaded synthesizer</returns>
    /// <exception cref="LoadException">The download failed or does not hold exactly one .onnx file</exception>
    public static async Task<PiperSynthesizer> CreatePiperSynthesizerAsync(
        string espeakDataPath,
        ModelSource? source = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(espeakDataPath);
        var model = await DownloadAsync(source ?? ModelSources.Piper, downloadOptions, cancellationToken).ConfigureAwait(false);
        var modelPath = model.FindSingleByExtension(".onnx");
        return await Task.Run(() => new PiperSynthesizer(modelPath, null, espeakDataPath, runtimeOptions), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads a PocketTTS language bundle and its predefined voices and creates <see cref="PocketTts"/>.</summary>
    /// <param name="language">Bundle to load, such as <c>english_2026-04</c> or <c>french_24l</c></param>
    /// <param name="precision">Precision of the generator and decoder graphs: <see
    /// cref="ModelPrecision.Int8"/> or <see cref="ModelPrecision.Fp32"/></param>
    /// <param name="source">Files to download, with one bundle.json. Null uses <see
    /// cref="ModelSources.PocketTts"/> for <paramref name="language"/> and <paramref name="precision"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="voicesDirectory">Directory containing predefined voice .safetensors files. Null
    /// downloads them when <paramref name="downloadVoices"/> is true</param>
    /// <param name="downloadVoices">Downloads <see cref="ModelSources.PocketTtsVoices"/> when
    /// <paramref name="voicesDirectory"/> is null. Pass false to use only voices cloned from audio</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">A download failed, or bundle.json is not among the
    /// downloaded files</exception>
    public static async Task<PocketTts> CreatePocketTtsAsync(
        string language = PocketTts.DefaultLanguage,
        ModelPrecision precision = ModelPrecision.Int8,
        ModelSource? source = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        string? voicesDirectory = null,
        bool downloadVoices = true,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.PocketTts(language, precision), downloadOptions, cancellationToken).ConfigureAwait(false);
        var bundle = FolderOf(model, "bundle.json");
        if (voicesDirectory is null && downloadVoices)
        {
            var voices = await DownloadAsync(ModelSources.PocketTtsVoices(language), downloadOptions, cancellationToken).ConfigureAwait(false);
            voicesDirectory = Path.GetDirectoryName(voices.GetPath(voices.Files[0]))!;
        }
        return await Task.Run(() => new PocketTts(bundle, language, precision, runtimeOptions, voicesDirectory), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Loads Qwen3-TTS from the ONNX graphs made by OnnxTools/Qwen3/export_qwen3.py.</summary>
    /// <remarks>Model parameters, including the model size, are read from config.json in <paramref name="path"/>.</remarks>
    /// <param name="path">Graph folder holding the ONNX graphs, their config.json and the tokenizer
    /// files. Also accepts a folder with config.json, vocab.json, merges.txt and
    /// tokenizer_config.json, such as the PyTorch checkpoint</param>
    /// <param name="onnxDirectory">Graph folder with the ONNX graphs and their config.json. Null
    /// uses <paramref name="path"/> when it has them, otherwise finds one from the model size and
    /// type with <see cref="Qwen3Tts.ResolveOnnxDirectory"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Runs on CPU by default. With a CUDA
    /// device and an installed CUDA provider, the cuda_fp16 variant is preferred when <paramref
    /// name="onnxDirectory"/> is null</param>
    /// <param name="codecDirectory">Codec directory with codec_encoder.onnx and vocoder.onnx. Null
    /// searches for a "codec" folder in the graph folder and its two parents</param>
    /// <param name="cancellationToken">Cancels the wait before the sessions are created</param>
    /// <returns>The loaded model</returns>
    public static Task<Qwen3Tts> CreateQwen3TtsAsync(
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
                ?? (Qwen3TtsConfig.IsModelFolder(path) ? path : Qwen3Tts.ResolveOnnxDirectory(path, preferGpu: preferGpu));
            return new Qwen3Tts(path, onnxPath, runtimeOptions, codecDirectory);
        }, cancellationToken);
    }

    /// <summary>Downloads a Qwen3 TTS export variant and its codec and creates the model.</summary>
    /// <param name="source">Variant files, with one config.json. Null uses <see
    /// cref="ModelSources.Qwen3Tts"/> for 0.6B Base: <c>cuda_fp16</c> when CUDA is requested and
    /// available, otherwise <c>cpu_fp32</c></param>
    /// <param name="codecSource">Codec files. Null uses <see cref="ModelSources.Qwen3TtsCodec"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Runs on CPU by default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">A download failed, or a model file is missing</exception>
    public static async Task<Qwen3Tts> CreateQwen3TtsAsync(
        ModelSource? source = null,
        ModelSource? codecSource = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var preferGpu = runtimeOptions?.Device?.Type == DeviceType.CUDA && Runtime.OnnxSessionFactory.IsCudaAvailable;
        source ??= ModelSources.Qwen3Tts(variant: preferGpu ? "cuda_fp16" : "cpu_fp32");

        var model = await DownloadAsync(source, downloadOptions, cancellationToken).ConfigureAwait(false);
        var codec = await DownloadAsync(codecSource ?? ModelSources.Qwen3TtsCodec, downloadOptions, cancellationToken).ConfigureAwait(false);
        var graphDirectory = FolderOf(model, "config.json");
        var codecDirectory = FolderOf(codec, "vocoder.onnx");
        return await Task.Run(() => new Qwen3Tts(graphDirectory, runtimeOptions, codecDirectory), cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Downloads <see cref="Supertonic"/> and creates it.</summary>
    /// <param name="source">Files to download, with one tts.json. Null uses <see cref="ModelSources.Supertonic"/></param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.
    /// Runs on CPU by default</param>
    /// <param name="downloadOptions">Cache, token and progress settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download, or the wait before the sessions are created</param>
    /// <returns>The loaded model</returns>
    /// <exception cref="LoadException">The download failed, or tts.json is not among the downloaded files</exception>
    public static async Task<Supertonic> CreateSupertonicAsync(
        ModelSource? source = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        ModelDownloadOptions? downloadOptions = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadAsync(source ?? ModelSources.Supertonic, downloadOptions, cancellationToken).ConfigureAwait(false);
        var directory = FolderOf(model, "tts.json");
        return await Task.Run(() => new Supertonic(directory, runtimeOptions), cancellationToken).ConfigureAwait(false);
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

    /// <summary>Downloads a GenAI model and adds <c>genai_config.json</c> if it has none. A Hugging
    /// Face cache snapshot without one is downloaded again, since that cache is read only.</summary>
    internal static async Task<DownloadedModel> DownloadGenAiModelAsync(
        ModelSource source,
        string configName,
        ModelDownloadOptions? options,
        CancellationToken cancellationToken)
    {
        var model = await DownloadAsync(source, options, cancellationToken).ConfigureAwait(false);
        if (model.Files.Contains(GenAiConfigFileName, StringComparer.Ordinal))
            return model;

        if (!string.Equals(model.Directory, ModelHub.GetLocalDirectory(source, options), StringComparison.OrdinalIgnoreCase))
        {
            var ownCache = (options ?? new ModelDownloadOptions()) with { UseHuggingFaceCache = false };
            model = await DownloadAsync(source, ownCache, cancellationToken).ConfigureAwait(false);
        }
        WriteGenAiConfig(model, configName, options);
        return model;
    }

    private static Task<DownloadedModel> DownloadAsync(ModelSource source, ModelDownloadOptions? options, CancellationToken cancellationToken) =>
        ModelHub.DownloadFilesAsync(source, options, cancellationToken);

    private static async Task<string> DownloadSnacDecoderAsync(ModelSource? source, ModelDownloadOptions? options, CancellationToken cancellationToken)
    {
        // The language model TTS models only decode SNAC, so they skip the encoder. Built here so a
        // bad source override cannot break the type initializer.
        source ??= ModelSources.Snac24kHz with { Files = ["config.json", "onnx/decoder_model.onnx"] };
        var snac = await DownloadAsync(source, options, cancellationToken).ConfigureAwait(false);
        return ResolveEncoderDecoder(snac.Directory, "SNAC").Decoder;
    }

    /// <summary>Writes the library's tested <c>genai_config.json</c> into a download folder. The
    /// Orpheus and OuteTTS repositories ship without one. A config the download itself holds is
    /// never replaced.</summary>
    /// <param name="model">The download</param>
    /// <param name="configName">Folder name under Documentation/GenAIConfigs</param>
    /// <param name="options">Download settings. With <see
    /// cref="ModelDownloadOptions.ForceDownload"/>, a config written earlier is replaced</param>
    internal static void WriteGenAiConfig(DownloadedModel model, string configName, ModelDownloadOptions? options)
    {
        if (model.Files.Contains(GenAiConfigFileName, StringComparer.Ordinal))
            return;
        WriteGenAiConfig(model.Directory, configName, overwrite: options?.ForceDownload == true);
    }

    /// <summary>Writes the library's tested <c>genai_config.json</c> into <paramref name="directory"/>.</summary>
    /// <param name="directory">Download folder</param>
    /// <param name="configName">Folder name under Documentation/GenAIConfigs</param>
    /// <param name="overwrite">Replaces an existing config</param>
    internal static void WriteGenAiConfig(string directory, string configName, bool overwrite)
    {
        var target = Path.Combine(directory, GenAiConfigFileName);
        if (!overwrite && File.Exists(target))
            return;

        var resourceName = $"NeuralCodecs.Onnx.GenAIConfigs.{configName}.genai_config.json";
        using var resource = typeof(OnnxModels).Assembly.GetManifestResourceStream(resourceName)
            ?? throw new InvalidOperationException($"Embedded resource '{resourceName}' is missing.");

        // A temporary name per call lets concurrent loads of the same folder write without
        // colliding. Each writes the same content, and the move replaces the target atomically.
        var temp = $"{target}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (var output = File.Create(temp))
                resource.CopyTo(output);
            File.Move(temp, target, overwrite: true);
        }
        finally
        {
            File.Delete(temp);
        }
    }

    /// <summary>Gets the folder of the one downloaded file named <paramref name="fileName"/>.</summary>
    private static string FolderOf(DownloadedModel model, string fileName) => Path.GetDirectoryName(model.FindFile(fileName))!;
}
