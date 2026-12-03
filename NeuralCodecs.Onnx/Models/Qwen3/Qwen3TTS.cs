﻿using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Qwen3 TTS implementation providing high-quality text-to-speech synthesis with voice cloning
/// support. Supports single generation, batch processing, and streaming synthesis with optional
/// reference audio. Runs NeuralCodecs exports from python_tools/Qwen3/export_qwen3.py.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread. Generating while a stream from the same instance is unfinished throws
/// <see cref="InvalidOperationException"/>. <see cref="DecodeAudio(AudioCodes)"/>,
/// <see cref="EncodeAudio"/> and <see cref="ComputeSpeakerEmbedding(float[], int)"/> may be called
/// between chunks.
/// </remarks>
public class Qwen3TTS : ITextToSpeech<Qwen3GenerationOptions>
{
    private readonly Qwen3TTSConfig _config;
    private readonly Qwen3ExportConfig _exportConfig;
    private readonly Qwen3Talker _talker;
    private readonly Qwen3Codec _codec;
    private readonly OrtSession? _speakerSession;
    private readonly BpeTokenizer _bpeTokenizer;
    private readonly RunOptions _runOpts = new RunOptions();
    private bool _disposed;
    // Set while a stream is being enumerated. Its talker state must not be overwritten.
    private bool _streamActive;

    // Speaker encoder embedding dimension (from config)
    private readonly int _speakerEmbedDim;

    // Speaker encoder pre-allocated output and IOBinding state, set when the export has a speaker
    // encoder. It runs on a mel spectrogram computed in C#.
    private OrtValue? _preSpeakerOutput;          // [1, D] - reused across calls

    private OrtIoBinding? _speakerIoBinding;
    private readonly bool _speakerGpuAvailable;
    private readonly string[] _speakerInputNames = [];
    private readonly string[] _speakerOutputNames = [];
    private readonly OrtValue[] _speakerInputArr = new OrtValue[1];
    private OrtValue[]? _speakerOutputArr;

    /// <summary>
    /// Gets the code generator.
    /// </summary>
    internal Qwen3Talker Talker => _talker;

    /// <summary>
    /// Gets the audio codec.
    /// </summary>
    internal Qwen3Codec Codec => _codec;

    /// <summary>
    /// Gets the model settings read from config.json.
    /// </summary>
    public Qwen3TTSConfig Config => _config;

    /// <summary>
    /// Gets the export settings read from qwen3_tts_config.json.
    /// </summary>
    public Qwen3ExportConfig ExportConfig => _exportConfig;

    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => _codec.OutputSampleRate;

    /// <summary>
    /// Gets the largest <see cref="BatchSize"/> the export supports. It is 1 for exports of format
    /// version 1, whose graphs have no batch dimension.
    /// </summary>
    public int MaxBatchSize => _talker.MaxBatch;

    /// <summary>Default of <see cref="BatchSize"/>.</summary>
    public const int DefaultBatchSize = 16;

    private int _batchSize;

    /// <summary>
    /// Gets or sets how many requests <see cref="GenerateBatch(IReadOnlyList{Qwen3Request}, int?, CancellationToken)"/>
    /// runs in one generation loop. Larger batches run in parts of this size. Defaults to
    /// <see cref="DefaultBatchSize"/> or <see cref="MaxBatchSize"/>, whichever is smaller.
    /// </summary>
    /// <remarks>
    /// Each row reserves KV cache for its prompt and frame limit, rounded up to 1,024 positions.
    /// With the default limit of 1,024 frames that is 2,048 positions: 235 MB per row in fp16 and
    /// 470 MB in fp32 for both model sizes.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is below 1 or above <see cref="MaxBatchSize"/>.</exception>
    public int BatchSize
    {
        get => _batchSize;
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);
            ArgumentOutOfRangeException.ThrowIfGreaterThan(value, MaxBatchSize);
            _batchSize = value;
        }
    }

    #region Construction

    /// <summary>
    /// Loads a NeuralCodecs export variant that holds its own model config and tokenizer files.
    /// </summary>
    /// <param name="exportDir">
    /// Export variant folder with qwen3_tts_config.json, the graphs, config.json, vocab.json,
    /// merges.txt and tokenizer_config.json, written by python_tools/Qwen3/export_qwen3.py.
    /// </param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.</param>
    /// <param name="codecDir">
    /// Optional codec directory with codec_encoder.onnx and vocoder.onnx. By default, a "codec"
    /// folder is searched for in the export and its two parents.
    /// </param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The model files are missing, invalid or cannot be loaded.</exception>
    public Qwen3TTS(string exportDir, OnnxRuntimeOptions? runtimeOptions = null, string? codecDir = null)
        : this(exportDir, exportDir, runtimeOptions, codecDir)
    {
    }

    /// <summary>
    /// Loads a NeuralCodecs export variant with the model config and tokenizer files of another folder.
    /// </summary>
    /// <param name="modelDir">
    /// Folder with config.json, vocab.json, merges.txt and tokenizer_config.json, such as the
    /// PyTorch checkpoint folder. Its model type and size must match the export.
    /// </param>
    /// <param name="onnxDir">
    /// Export variant folder with qwen3_tts_config.json, written by python_tools/Qwen3/export_qwen3.py.
    /// </param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.</param>
    /// <param name="codecDir">
    /// Optional codec directory with codec_encoder.onnx and vocoder.onnx. By default, a "codec"
    /// folder is searched for in the export and its two parents.
    /// </param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The model files are missing, invalid or cannot be loaded.</exception>
    public Qwen3TTS(string modelDir, string onnxDir, OnnxRuntimeOptions? runtimeOptions = null, string? codecDir = null)
    {
        // Managed state first: the config and the text tokenizer need no cleanup if they throw.
        Qwen3TTSConfig cfg;
        try
        {
            cfg = Qwen3TTSConfig.Load(modelDir);
            _bpeTokenizer = BpeTokenizer.Create(new TokenizerConfig
            {
                VocabPath = Path.Combine(modelDir, "vocab.json"),
                MergesPath = Path.Combine(modelDir, "merges.txt"),
                TokenizerConfigPath = Path.Combine(modelDir, "tokenizer_config.json")
            });
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("Qwen3TTS", modelDir, ex);
        }

        _config = cfg;
        var sessionOptions = Qwen3Runtime.Resolve(runtimeOptions);
        _speakerEmbedDim = cfg.SpeakerEncoder?.EncoderDimension ?? 0;
        _speakerGpuAvailable = Qwen3Runtime.UsesCuda(sessionOptions);

        try
        {
            var export = Qwen3Export.Load(onnxDir);
            CheckExportMatches(cfg, export.Config, modelDir, onnxDir);
            _exportConfig = export.Config;
            _talker = new Qwen3Talker(cfg.Talker, export, sessionOptions);
            _codec = new Qwen3Codec(onnxDir, codecDir, sessionOptions);
            _batchSize = Math.Min(DefaultBatchSize, _talker.MaxBatch);
            if (export.Has(Qwen3ExportConfig.SpeakerEncoder))
            {
                _speakerSession = export.Open(Qwen3ExportConfig.SpeakerEncoder, sessionOptions);
                _speakerInputNames = _speakerSession.InputNames;
                _speakerOutputNames = _speakerSession.OutputNames;
                InitSpeakerHotPath(_speakerSession);
            }
        }
        catch (Exception ex)
        {
            ReleaseNativeResources();
            if (ModelLoad.IsLoadFailure(ex))
                throw ModelLoad.Wrap("Qwen3TTS", onnxDir, ex);
            throw;
        }
    }

    /// <summary>
    /// Rejects an export made from another model type or size than config.json describes.
    /// </summary>
    /// <exception cref="LoadException">The export's source does not match config.json.</exception>
    private static void CheckExportMatches(Qwen3TTSConfig config, Qwen3ExportConfig export, string modelDir, string onnxDir)
    {
        if (export.Source is not { } source)
            return;
        if ((source.TtsModelType is { } type && type != config.TtsModelType)
            || (source.TtsModelSize is { } size && size != config.TtsModelSize))
        {
            throw new LoadException(
                $"The export in {onnxDir} was made from a {source.TtsModelSize} {source.TtsModelType} model, " +
                $"but {Path.Combine(modelDir, "config.json")} describes a {config.TtsModelSize} {config.TtsModelType} model.",
                "Qwen3TTS", onnxDir);
        }
    }

    /// <summary>
    /// Finds the NeuralCodecs export for a model. Searches <paramref name="exportRoot"/> when given,
    /// otherwise the model directory and its two parents, together with a "neuralcodecs" folder in each.
    /// </summary>
    /// <param name="modelDirectory">Directory containing config.json.</param>
    /// <param name="config">
    /// Optional config that selects the model size and type. Otherwise config.json is read.
    /// </param>
    /// <param name="preferGpu">Whether to prefer the CUDA variant over the CPU variants.</param>
    /// <param name="exportRoot">
    /// Optional folder holding the exports as Qwen3-TTS-12Hz-{size}-{type}-ONNX/{variant}.
    /// </param>
    /// <returns>The export variant directory.</returns>
    /// <exception cref="LoadException">config.json cannot be read, or no export exists.</exception>
    public static string ResolveOnnxDirectory(
        string modelDirectory,
        Qwen3TTSConfig? config = null,
        bool preferGpu = true,
        string? exportRoot = null)
    {
        if (config is null)
        {
            var configPath = Path.Combine(modelDirectory, "config.json");
            if (!File.Exists(configPath))
                throw new LoadException($"config.json not found at {configPath}", "Qwen3TTS", modelDirectory);

            try
            {
                config = Qwen3TTSConfig.Load(modelDirectory);
            }
            catch (Exception ex) when (ex is JsonException or InvalidOperationException)
            {
                throw new LoadException($"Could not read {configPath}: {ex.Message}", ex, "Qwen3TTS", modelDirectory);
            }
        }

        var folder = ExportFolderName(config)
            ?? throw new LoadException(
                $"config.json names model size '{config.TtsModelSize}' and type '{config.TtsModelType}', which no export covers.",
                "Qwen3TTS", modelDirectory);
        var variants = preferGpu ? GpuVariants : CpuVariants;
        var searched = new List<string>();
        foreach (var roots in ExportRoots(modelDirectory, exportRoot))
        {
            foreach (var variant in variants)
            {
                foreach (var root in roots)
                {
                    var candidate = Path.Combine(root, folder + "-ONNX", variant);
                    if (Qwen3Export.Exists(candidate))
                        return candidate;
                    searched.Add(candidate);
                }
            }
        }

        throw new LoadException(
            $"No NeuralCodecs Qwen3-TTS export was found. Searched: {string.Join(", ", searched)}", "Qwen3TTS", modelDirectory);
    }

    /// <summary>
    /// Returns the folders that may hold exports, grouped by search level. Every variant is tried
    /// at a level before the next level, so the nearest export wins over a preferred variant further up.
    /// </summary>
    private static IEnumerable<string[]> ExportRoots(string modelDirectory, string? exportRoot)
    {
        if (!string.IsNullOrWhiteSpace(exportRoot))
        {
            yield return [Path.GetFullPath(exportRoot)];
            yield break;
        }
        var current = new DirectoryInfo(modelDirectory);
        for (var depth = 0; depth < 3 && current is not null; depth++, current = current.Parent)
            yield return [current.FullName, Path.Combine(current.FullName, ExportRootFolder)];
    }

    /// <summary>
    /// Folder that may hold the exports, next to the model directory or one of its two parents.
    /// </summary>
    internal const string ExportRootFolder = "neuralcodecs";

    /// <summary>
    /// Variant folders of an export, in search order with and without a CUDA device.
    /// </summary>
    internal static readonly string[] GpuVariants = ["cuda_fp16", "cpu_int8", "cpu_fp32"];

    /// <inheritdoc cref="GpuVariants"/>
    internal static readonly string[] CpuVariants = ["cpu_int8", "cpu_fp32"];

    /// <summary>
    /// Returns the export folder name for the model size and type, such as
    /// Qwen3-TTS-12Hz-0.6B-Base, or null when the config names neither.
    /// </summary>
    private static string? ExportFolderName(Qwen3TTSConfig config)
    {
        var sizeName = config.TtsModelSize switch { "0b6" => "0.6B", "1b7" => "1.7B", _ => null };
        var typeName = config.TtsModelType switch
        {
            "base" => "Base",
            "custom_voice" => "CustomVoice",
            "voice_design" => "VoiceDesign",
            _ => null
        };
        return sizeName is null || typeName is null ? null : $"Qwen3-TTS-12Hz-{sizeName}-{typeName}";
    }

    #endregion Construction

    #region Public API

    /// <summary>
    /// Default generation settings of this model. Unset values in the options passed to a
    /// generation method are taken from here.
    /// </summary>
    public Qwen3GenerationOptions DefaultOptions => Qwen3GenerationOptions.ModelDefaults;

    /// <summary>
    /// Merges <paramref name="options"/> with <see cref="DefaultOptions"/> and checks the result
    /// against the loaded model.
    /// </summary>
    /// <exception cref="ArgumentException">An option needs another model type, or names an unknown speaker or language.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    private Qwen3GenerationOptions Resolve(Qwen3GenerationOptions? options)
    {
        var merged = (options ?? new()).WithDefaults(DefaultOptions);
        ValidateModelFeatures(merged);
        return merged;
    }

    /// <summary>
    /// Generates speech for <paramref name="text"/>. The voice comes from <paramref
    /// name="options"/>: a built-in <see cref="Qwen3GenerationOptions.Speaker"/> (CustomVoice), an
    /// <see cref="Qwen3GenerationOptions.Instruct"/> description (VoiceDesign), or a <see
    /// cref="Qwen3GenerationOptions.Voice"/> to clone (Base).
    /// </summary>
    /// <exception cref="ArgumentException">
    /// The text is empty, or an option needs another model type or names an unknown speaker or language.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="InvalidOperationException">A stream from this instance is unfinished.</exception>
    public AudioResult Generate(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default) =>
        GenerateDetailed(text, options, cancellationToken).Audio;

    /// <summary>
    /// Generates speech as in <see cref="Generate"/> and returns the audio with the generated codec
    /// codes, a [16, frames] grid.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// The text is empty, or an option needs another model type or names an unknown speaker or language.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="InvalidOperationException">A stream from this instance is unfinished.</exception>
    public SpeechGenerationResult GenerateDetailed(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Resolve(options);
        ThrowIfStreamActive();
        var maxNewTokens = OptionChecks.Required(merged.MaxNewTokens);
        using var request = Prepare(text, merged, maxNewTokens, streamingOutput: false);
        var codes = _talker.GenerateCodes([request.Prompt], cancellationToken).Codes[0];
        return Finish(request, codes, maxNewTokens);
    }

    /// <summary>
    /// Streams decoded audio chunks. <see cref="Qwen3GenerationOptions.Streaming"/> sets the chunk
    /// size and overlap. The voice is chosen as in <see cref="Generate"/>.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <see cref="Qwen3StreamingSettings.DecodeChunks"/> is false. This method returns audio, so
    /// use <see cref="GenerateStreaming"/> to stream only codes.
    /// </exception>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Resolve(options);
        if (OptionChecks.Required(merged.Streaming).DecodeChunks == false)
            throw new ArgumentOutOfRangeException(
                nameof(options), false,
                $"{nameof(Qwen3StreamingSettings.DecodeChunks)} is false, but {nameof(GenerateStreamAsync)} returns audio. " +
                $"Use {nameof(GenerateStreaming)} to stream only codes.");
        return TtsStreaming.FromSynchronous(
            () => StreamCodes(text, merged, cancellationToken).Select(chunk =>
                new AudioResult(chunk.Audio ?? [], SampleRate) { ReachedLengthLimit = chunk.ReachedLengthLimit }),
            cancellationToken);
    }

    /// <summary>
    /// Creates a voice to clone from a reference recording. Requires a Base model.
    /// </summary>
    /// <param name="referenceAudioPath">
    /// Recording of the voice. WAV files are read directly. Other formats need
    /// <see cref="AudioFile.Load"/> support on this platform.
    /// </param>
    /// <param name="referenceText">Transcript of the recording.</param>
    /// <param name="xVectorOnly">Clone from the speaker embedding alone, which needs no transcript.</param>
    /// <param name="referenceTextPath">
    /// Text file that holds the transcript, as an alternative to <paramref name="referenceText"/>.
    /// </param>
    /// <exception cref="ArgumentException">
    /// Both a transcript and a transcript file were given, or neither while <paramref
    /// name="xVectorOnly"/> is false.
    /// </exception>
    /// <exception cref="NotSupportedException">The model has no speaker encoder.</exception>
    public Qwen3Voice CreateVoice(
        string referenceAudioPath,
        string? referenceText = null,
        bool xVectorOnly = false,
        string? referenceTextPath = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_config.SpeakerEncoder is null || _speakerSession is null)
            throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");
        var transcript = ResolveReferenceText(referenceText, referenceTextPath);
        var (wav, sr) = LoadReferenceAudio(referenceAudioPath);
        return new Qwen3Voice(wav, sr, transcript, xVectorOnly);
    }

    private static string? ResolveReferenceText(string? referenceText, string? referenceTextPath)
    {
        if (referenceTextPath is null)
            return referenceText;
        if (referenceText is not null)
            throw new ArgumentException("Pass either referenceText or referenceTextPath, not both.", nameof(referenceTextPath));
        return File.ReadAllText(referenceTextPath).Trim();
    }

    private (float[] Samples, int SampleRate) LoadReferenceAudio(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        if (Path.GetExtension(path).Equals(".wav", StringComparison.OrdinalIgnoreCase))
            return AudioFile.ReadWavMono(path);

        // Other formats are loaded at the rate the speaker encoder takes.
        var rate = _config.SpeakerEncoder?.SampleRate ?? SampleRate;
        return (AudioFile.Load(path, rate), rate);
    }

    /// <summary>
    /// Computes the speaker embedding for the given audio waveform. Uses IOBinding on GPU or
    /// pre-allocated output Run on CPU.
    /// </summary>
    /// <param name="wav">Audio samples (mono float PCM).</param>
    /// <param name="sampleRate">Sample rate of the audio.</param>
    /// <returns>Speaker embedding vector of dimension <see cref="Qwen3TTSConfig.SpeakerEncoderConfig.EncoderDimension"/>.</returns>
    public float[] ComputeSpeakerEmbedding(float[] wav, int sampleRate)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var spkCfg = _config.SpeakerEncoder
            ?? throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");
        if (sampleRate != spkCfg.SampleRate)
            wav = AudioResampler.Resample(wav, sampleRate, spkCfg.SampleRate);

        using var melOrt = ComputeMelOrt(wav);
        return OrtTensor.CopyFloatData(RunSpeakerEncoder(melOrt));
    }

    /// <summary>
    /// Computes the speaker embedding as an OrtValue (ownership transfers to caller). The audio
    /// must already be at the speaker encoder's sample rate.
    /// </summary>
    /// <param name="wav">Audio samples (mono float PCM).</param>
    /// <returns>Speaker embedding [1, 1, D] that must be disposed by the caller.</returns>
    internal OrtValue ComputeSpeakerEmbedding(float[] wav)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var melOrt = ComputeMelOrt(wav);
        var output = RunSpeakerEncoder(melOrt);

        // Clone from the pre-allocated output into a caller-owned buffer [1, 1, D].
        return OrtTensor.CloneFloat(output, [1, 1, _speakerEmbedDim]);
    }

    /// <summary>
    /// Encodes mono audio to codec codes, stored frame by frame with <c>Groups</c> codes per frame.
    /// </summary>
    /// <param name="wav">Audio samples (mono float PCM).</param>
    /// <param name="sampleRate">Sample rate of the audio.</param>
    /// <returns>Codec codes with frame and group information.</returns>
    public (long[] Codes, int Frames, int Groups) EncodeAudio(float[] wav, int sampleRate)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _codec.Encode([wav], [sampleRate])[0];
    }

    /// <summary>
    /// Decodes codec codes from <see cref="EncodeAudio"/> or generation back to audio.
    /// </summary>
    public (float[] Audio, int SampleRate) DecodeAudio((long[] Codes, int Frames, int Groups) codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (wavs, sr) = _codec.Decode([codes]);
        return (wavs[0], sr);
    }

    /// <summary>
    /// Decodes a [codebooks, frames] grid, such as <see cref="SpeechGenerationResult.Codes"/> or
    /// <see cref="Qwen3StreamingChunk.Codes"/>, back to audio.
    /// </summary>
    public (float[] Audio, int SampleRate) DecodeAudio(AudioCodes codes)
    {
        ArgumentNullException.ThrowIfNull(codes);
        return DecodeAudio(FromAudioCodes(codes));
    }

    /// <summary>
    /// Streaming generation: yields <see cref="Qwen3StreamingChunk"/>s as codec frames are produced.
    /// Each chunk holds <see cref="Qwen3StreamingSettings.ChunkSizeFrames"/> frames, decoded to audio
    /// when <see cref="Qwen3StreamingSettings.DecodeChunks"/> is true. The voice is chosen as in
    /// <see cref="Generate"/>.
    /// <para>
    /// When <see cref="Qwen3StreamingSettings.OverlapFrames"/> is above 0, each chunk is decoded
    /// with extra context from the previous chunk and the overlapping audio is crossfaded, which
    /// removes boundary artifacts caused by the codec decoder's convolutional receptive field.
    /// </para>
    /// <para>The final chunk has <see cref="Qwen3StreamingChunk.IsLast"/> set to true.</para>
    /// </summary>
    /// <returns>
    /// The chunks. The enumerator must be fully consumed or disposed to release ONNX resources,
    /// and until then other generation calls on this instance throw.
    /// </returns>
    /// <exception cref="ArgumentException">Thrown by this call if an argument is invalid.</exception>
    public IEnumerable<Qwen3StreamingChunk> GenerateStreaming(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Resolve(options);
        return StreamCodes(text, merged, cancellationToken);
    }

    private IEnumerable<Qwen3StreamingChunk> StreamCodes(string text, Qwen3GenerationOptions opts, CancellationToken cancellationToken)
    {
        // The model may have been disposed between the call and the first chunk.
        ObjectDisposedException.ThrowIf(_disposed, this);
        ThrowIfStreamActive();
        _streamActive = true;
        try
        {
            var streaming = OptionChecks.Required(opts.Streaming);
            int overlapFrames = OptionChecks.Required(streaming.OverlapFrames);
            bool decodeChunks = OptionChecks.Required(streaming.DecodeChunks);
            int maxNewTokens = OptionChecks.Required(opts.MaxNewTokens);

            // Streaming output always uses streaming text mode so the model can start producing
            // codes before all text is consumed.
            using var request = Prepare(text, opts, maxNewTokens, streamingOutput: true);
            var (refCode, hasRef) = (request.RefCode, request.HasRef);

            int chunkIdx = 0;
            int generatedFrames = 0;
            int upsample = _codec.DecodeUpsampleRate;
            int refSamples = hasRef ? refCode.Frames * upsample : 0;

            // Overlap-and-crossfade state: keep trailing codes from the previous chunk so the decoder
            // has context across the boundary.
            (long[] Data, int Frames, int Groups) prevOverlapCodes = default;
            float[]? prevOverlapAudio = null; // decoded tail from previous decode (overlap region)
            int lastSampleRate = 0;

            foreach (var coreOutput in _talker.GenerateCodesStreaming(
                request.Prompt, OptionChecks.Required(streaming.ChunkSizeFrames), cancellationToken))
            {
                var chunk = coreOutput.Chunk;
                bool isLast = chunk.IsLast;

                // Reported before the last chunk is yielded, so a caller that stops there still gets
                // the warning. The end token is not counted in a chunk's frames.
                generatedFrames += chunk.Frames;
                bool reachedLimit = isLast && generatedFrames >= maxNewTokens;
                if (reachedLimit)
                    GenerationLimit.Warn("Qwen3-TTS", maxNewTokens);

                AudioCodes? codesOut = chunk.Frames > 0
                    ? ToAudioCodes((chunk.Codes, chunk.Frames, chunk.Groups))
                    : null;

                float[]? audio = null;
                int sampleRate = 0;

                if (decodeChunks && chunk.Frames > 0)
                {
                    int G = chunk.Groups;

                    // Build decode input: [refCodes?] + [overlapCodes?] + [chunkCodes]
                    var decodeInput = (chunk.Codes, chunk.Frames, chunk.Groups);

                    // Prepend overlap context from previous chunk (if any)
                    if (overlapFrames > 0 && prevOverlapCodes.Frames > 0)
                        decodeInput = CombineCodes(prevOverlapCodes, decodeInput);

                    // Prepend reference codes (if voice-clone mode)
                    if (hasRef)
                        decodeInput = CombineCodes(refCode, decodeInput);

                    var (wavs, sr) = _codec.Decode([decodeInput]);
                    var rawAudio = wavs[0];
                    sampleRate = sr;
                    lastSampleRate = sr;

                    // Trim reference prefix
                    if (hasRef)
                    {
                        if (refSamples < rawAudio.Length)
                            rawAudio = rawAudio.AsSpan(refSamples).ToArray();
                        else
                            rawAudio = [];
                    }

                    int overlapSamples = prevOverlapCodes.Frames * upsample;

                    if (overlapFrames > 0 && prevOverlapAudio != null && rawAudio.Length > overlapSamples)
                    {
                        // The first overlapSamples of rawAudio correspond to the overlap context
                        // region. Crossfade between previous chunk's tail (prevOverlapAudio) and this
                        // decode's rendering of the same overlap region. The previous chunk withheld
                        // that tail, so the blended region is emitted here.
                        int fadeLen = Math.Min(prevOverlapAudio.Length, overlapSamples);
                        fadeLen = Math.Min(fadeLen, rawAudio.Length);

                        for (int i = 0; i < fadeLen; i++)
                        {
                            float t = (float)i / fadeLen; // 0 → 1
                            rawAudio[i] = prevOverlapAudio[i] * (1f - t) + rawAudio[i] * t;
                        }
                    }
                    else if (overlapFrames > 0 && prevOverlapCodes.Frames > 0 && rawAudio.Length > overlapSamples)
                    {
                        // First chunk after initial: no previous audio to crossfade, just trim context
                        rawAudio = rawAudio.AsSpan(overlapSamples).ToArray();
                    }

                    // Save overlap context for next chunk: last overlapFrames of current chunk's codes
                    if (overlapFrames > 0 && chunk.Frames > 0)
                    {
                        int overlapF = Math.Min(overlapFrames, chunk.Frames);
                        int startFrame = chunk.Frames - overlapF;
                        var overlapData = new long[overlapF * G];
                        Array.Copy(chunk.Codes, startFrame * G, overlapData, 0, overlapF * G);
                        prevOverlapCodes = (overlapData, overlapF, G);

                        // Save the decoded audio for the overlap tail region so we can crossfade it
                        // with the next chunk's rendering of the same frames.
                        int tailSamples = overlapF * upsample;
                        if (rawAudio.Length >= tailSamples)
                        {
                            prevOverlapAudio = rawAudio.AsSpan(rawAudio.Length - tailSamples).ToArray();
                            // Trim the overlap tail - it will be emitted (crossfaded) with the next chunk
                            rawAudio = rawAudio.AsSpan(0, rawAudio.Length - tailSamples).ToArray();
                        }
                        else
                        {
                            prevOverlapAudio = null;
                        }
                    }

                    // On the final chunk, flush any withheld overlap audio
                    if (isLast && prevOverlapAudio != null)
                    {
                        var flushed = new float[rawAudio.Length + prevOverlapAudio.Length];
                        rawAudio.CopyTo(flushed, 0);
                        prevOverlapAudio.CopyTo(flushed, rawAudio.Length);
                        rawAudio = flushed;
                        prevOverlapAudio = null;
                    }

                    audio = rawAudio;
                }
                else if (decodeChunks && isLast && prevOverlapAudio != null)
                {
                    // EOS landed on a chunk boundary, so this empty chunk carries the withheld tail.
                    audio = prevOverlapAudio;
                    sampleRate = lastSampleRate;
                    prevOverlapAudio = null;
                }

                yield return new Qwen3StreamingChunk
                {
                    Audio = audio,
                    Codes = codesOut,
                    SampleRate = sampleRate,
                    ChunkIndex = chunkIdx++,
                    TotalFramesSoFar = chunk.TotalFramesSoFar,
                    IsLast = isLast,
                    ReachedLengthLimit = reachedLimit
                };

                // Stop before touching the sessions again if the model was disposed between chunks.
                ObjectDisposedException.ThrowIf(_disposed, this);
            }
        }
        finally
        {
            _streamActive = false;
        }
    }

    /// <summary>
    /// Generates several texts in one generation loop, in parts of at most
    /// <see cref="BatchSize"/> requests. Each request keeps its own voice, language, text mode,
    /// sampling settings, frame limit and seed, so a seeded request gives the same codes as when
    /// generated alone, except where fp16 rounding at another batch size moves a near-tie.
    /// </summary>
    /// <param name="requests">The texts and their options.</param>
    /// <param name="maxNewTokens">
    /// Frame limit for every request, in place of each request's <see
    /// cref="Qwen3GenerationOptions.MaxNewTokens"/>. Null keeps each request's own limit.
    /// </param>
    /// <param name="cancellationToken">Checked between decoding steps and items.</param>
    /// <returns>One result per request, in order.</returns>
    /// <exception cref="ArgumentException">
    /// There are no requests, a text is empty, or an option needs another model type.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">An option or <paramref name="maxNewTokens"/> is out of range.</exception>
    /// <exception cref="InvalidOperationException">A stream from this instance is unfinished.</exception>
    /// <remarks>
    /// The KV cache holds every row of the largest batch until the instance is disposed. See
    /// <see cref="BatchSize"/> for its size.
    /// </remarks>
    public IReadOnlyList<SpeechGenerationResult> GenerateBatch(
        IReadOnlyList<Qwen3Request> requests, int? maxNewTokens = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0)
            throw new ArgumentException("Batch must contain at least one item.", nameof(requests));
        if (maxNewTokens is int batchMax)
            OptionChecks.Positive(batchMax, nameof(maxNewTokens));
        cancellationToken.ThrowIfCancellationRequested();

        // Validate every item before any reference audio is encoded.
        var items = new Qwen3GenerationOptions[requests.Count];
        for (int i = 0; i < items.Length; i++)
        {
            if (requests[i] is null || string.IsNullOrWhiteSpace(requests[i].Text))
                throw new ArgumentException($"Item {i}: Text must not be empty.", nameof(requests));
            items[i] = Resolve(requests[i].Options);
        }
        ThrowIfStreamActive();

        var results = new List<SpeechGenerationResult>(items.Length);
        for (int start = 0; start < items.Length; start += _batchSize)
        {
            var count = Math.Min(_batchSize, items.Length - start);
            var prepared = new List<PreparedRequest>(count);
            try
            {
                for (int i = start; i < start + count; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var limit = maxNewTokens ?? OptionChecks.Required(items[i].MaxNewTokens);
                    prepared.Add(Prepare(requests[i].Text, items[i], limit, streamingOutput: false));
                }

                var generated = _talker.GenerateCodes([.. prepared.Select(p => p.Prompt)], cancellationToken);
                for (int i = 0; i < count; i++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    results.Add(Finish(prepared[i], generated.Codes[i], prepared[i].Prompt.MaxNewTokens));
                }
            }
            finally
            {
                foreach (var request in prepared)
                    request.Dispose();
            }
        }
        return results;
    }

    /// <summary>
    /// Generates several texts with the same options. See <see
    /// cref="GenerateBatch(IReadOnlyList{Qwen3Request}, int?, CancellationToken)"/>.
    /// </summary>
    public IReadOnlyList<SpeechGenerationResult> GenerateBatch(
        IReadOnlyList<string> texts, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        return GenerateBatch(texts.Select(text => new Qwen3Request(text, options)).ToList(), null, cancellationToken);
    }

    #endregion Public API

    #region Internal processing

    /// <summary>
    /// A request ready for the talker: its prompt tensors and the reference codes of a cloned voice.
    /// </summary>
    private sealed class PreparedRequest(TalkerInputs inputs, TalkerPrompt prompt, (long[] Data, int Frames, int Groups) refCode, bool hasRef)
        : IDisposable
    {
        public TalkerPrompt Prompt { get; } = prompt;
        public (long[] Data, int Frames, int Groups) RefCode { get; } = refCode;
        public bool HasRef { get; } = hasRef;

        public void Dispose() => inputs.Dispose();
    }

    /// <summary>
    /// Encodes the voice and builds the talker prompt of one request.
    /// </summary>
    /// <param name="text">Text to speak.</param>
    /// <param name="opts">Resolved options.</param>
    /// <param name="maxNewTokens">Frame limit.</param>
    /// <param name="streamingOutput">
    /// Whether codes are streamed, which always uses streaming text mode. Otherwise only voice
    /// clones use it, matching the official defaults. CustomVoice, VoiceDesign and plain
    /// generation then see all text during prefill.
    /// </param>
    private PreparedRequest Prepare(string text, Qwen3GenerationOptions opts, int maxNewTokens, bool streamingOutput)
    {
        OptionChecks.Positive(maxNewTokens, nameof(maxNewTokens));
        var sub = OptionChecks.Required(opts.Subtalker);
        var sampling = new TalkerSampling(
            OptionChecks.Required(opts.DoSample), OptionChecks.Required(opts.TopK), OptionChecks.Required(opts.TopP),
            OptionChecks.Required(opts.Temperature), OptionChecks.Required(opts.RepetitionPenalty),
            OptionChecks.Required(sub.DoSample), OptionChecks.Required(sub.TopK), OptionChecks.Required(sub.TopP),
            OptionChecks.Required(sub.Temperature), opts.Seed);
        var voice = opts.Voice;
        var xVectorOnly = voice?.XVectorOnly ?? false;

        (OrtValue? spkEmb, (long[] Data, int Frames, int Groups) refCode, bool hasRef) reference = default;
        if (voice is not null)
            reference = ProcessReferenceAudio(voice.Audio, voice.SampleRate, xVectorOnly);
        var (spkEmb, refCode, hasRef) = reference;

        // The inputs copy the speaker embedding, so it is released after building them.
        using var speakerEmbedding = spkEmb;
        VoiceReference? voiceReference = spkEmb is null ? null : new VoiceReference(spkEmb, hasRef ? refCode : null);

        var inputIds = _bpeTokenizer.Encode(PromptBuilder.BuildAssistantText(text));
        long[]? refIds = null;
        if (!xVectorOnly && !string.IsNullOrEmpty(voice?.Text))
            refIds = _bpeTokenizer.Encode(PromptBuilder.BuildRefText(voice.Text));

        var inputs = InputBuilder.BuildTalkerInputs(
            _config, _talker.Embeddings,
            inputIds, BuildInstructIds(opts), refIds,
            voiceReference,
            OptionChecks.Required(opts.Language),
            opts.Speaker,
            nonStreamingMode: !streamingOutput && !hasRef);

        var prompt = new TalkerPrompt(inputs.InputsEmbeds, inputs.TrailingTextHidden, inputs.TtsPadEmbed, maxNewTokens, sampling);
        return new PreparedRequest(inputs, prompt, refCode, hasRef);
    }

    /// <summary>
    /// Decodes generated codes to audio, removing the reference audio of a cloned voice.
    /// </summary>
    private SpeechGenerationResult Finish(PreparedRequest request, (long[] Codes, int Frames, int Groups) codes, int maxNewTokens)
    {
        // The end token is not part of the codes, so codes that fill the limit never reached it.
        bool reachedLimit = codes.Frames >= maxNewTokens;
        if (reachedLimit)
            GenerationLimit.Warn("Qwen3-TTS", maxNewTokens);

        var decodeInput = request.HasRef ? CombineCodes(request.RefCode, codes) : codes;
        var (wavs, sampleRate) = _codec.Decode([decodeInput]);
        var outputWav = wavs[0];
        if (request.HasRef)
        {
            int refSamples = request.RefCode.Frames * _codec.DecodeUpsampleRate;
            outputWav = refSamples >= outputWav.Length ? [] : outputWav.AsSpan(refSamples).ToArray();
        }

        return new SpeechGenerationResult(
            new AudioResult(outputWav, sampleRate) { ReachedLengthLimit = reachedLimit }, ToAudioCodes(codes));
    }

    private void ThrowIfStreamActive()
    {
        if (_streamActive)
            throw new InvalidOperationException(
                "A stream from this Qwen3TTS instance is unfinished. Consume or dispose it before generating again.");
    }

    internal (OrtValue spkEmb, (long[] Data, int Frames, int Groups) refCode, bool hasRef)
        ProcessReferenceAudio(float[] wav, int sampleRate, bool xVectorOnly)
    {
        var spkCfg = _config.SpeakerEncoder
            ?? throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");
        var spkWav = sampleRate != spkCfg.SampleRate
            ? AudioResampler.Resample(wav, sampleRate, spkCfg.SampleRate)
            : wav;

        // Ownership transfers to the caller.
        var spkEmb = ComputeSpeakerEmbedding(spkWav);
        if (xVectorOnly)
            return (spkEmb, default, false);

        try
        {
            var refCode = _codec.Encode([wav], [sampleRate])[0];
            return (spkEmb, refCode, true);
        }
        catch
        {
            spkEmb.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Rejects options the loaded model type cannot honor, instead of silently ignoring them.
    /// </summary>
    private void ValidateModelFeatures(Qwen3GenerationOptions opts)
    {
        opts.Validate();

        var type = _config.TtsModelType;
        if (!string.IsNullOrEmpty(opts.Speaker))
        {
            if (type != "custom_voice")
                throw new ArgumentException($"Speaker requires a CustomVoice model, but this model is '{type}'.", nameof(opts));
            if (_config.Talker.SpkId?.ContainsKey(opts.Speaker.ToLowerInvariant()) != true)
                throw new ArgumentException(
                    $"Unknown speaker '{opts.Speaker}'. Available: {string.Join(", ", _config.Talker.SpkId?.Keys.ToArray() ?? [])}.",
                    nameof(opts));
        }

        if (!string.IsNullOrEmpty(opts.Instruct) && type is not ("voice_design" or "custom_voice"))
            throw new ArgumentException($"Instruct requires a VoiceDesign or CustomVoice model, but this model is '{type}'.", nameof(opts));

        if (opts.Voice is not null && type != "base")
            throw new ArgumentException($"Voice cloning requires a Base model, but this model is '{type}'.", nameof(opts));

        var languages = _config.Talker.CodecLanguageId;
        if (!string.IsNullOrEmpty(opts.Language)
            && !string.Equals(opts.Language, "auto", StringComparison.OrdinalIgnoreCase)
            && languages?.ContainsKey(opts.Language.ToLowerInvariant()) != true)
        {
            throw new ArgumentException(
                $"Unknown language '{opts.Language}'. Use auto or one of: {string.Join(", ", languages?.Keys.ToArray() ?? [])}.",
                nameof(opts));
        }
    }

    private long[]? BuildInstructIds(Qwen3GenerationOptions opts) =>
        string.IsNullOrEmpty(opts.Instruct)
            ? null
            : _bpeTokenizer.Encode(PromptBuilder.BuildInstructText(opts.Instruct));

    private OrtValue ComputeMelOrt(float[] wav)
    {
        var spkCfg = _config.SpeakerEncoder
            ?? throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");
        var melCfg = new MelSpectrogram.Config
        {
            SampleRate = spkCfg.SampleRate,
            NFft = spkCfg.NFft,
            HopLength = spkCfg.HopSize,
            WinLength = spkCfg.WinSize,
            NumMels = spkCfg.NumMels,
            Fmin = spkCfg.FMin,
            Fmax = spkCfg.FMax
        };

        int T = MelSpectrogram.FrameCount(wav.Length, melCfg);
        var ortVal = OrtTensor.AllocFloat([1, T, spkCfg.NumMels]);
        MelSpectrogram.ComputeInto(wav, melCfg, ortVal.GetTensorMutableDataAsSpan<float>());
        return ortVal;
    }

    #endregion Internal processing

    #region Speaker encoder hot path

    /// <summary>
    /// Initializes pre-allocated output buffer and optional IOBinding for the speaker encoder. On
    /// GPU: creates IOBinding for zero-copy input binding. On CPU: uses pre-allocated output arrays
    /// for <c>RunPreAllocated</c>.
    /// </summary>
    private void InitSpeakerHotPath(OrtSession speakerSession)
    {
        // Pre-allocated output buffer - speaker encoder output is [1, D], we reshape to [1, 1, D]
        // The mel input has dynamic T dimension, so we can't pre-allocate it, but the output is fixed.
        _preSpeakerOutput = OrtTensor.AllocFloat([1, _speakerEmbedDim]);
        _speakerOutputArr = [_preSpeakerOutput];

        if (_speakerGpuAvailable)
        {
            try
            {
                _speakerIoBinding = speakerSession.CreateIoBinding();
            }
            catch
            {
                _speakerIoBinding?.Dispose(); _speakerIoBinding = null;
            }
        }
    }

    /// <summary>
    /// Runs speaker encoder inference into the pre-allocated output buffer. Uses IOBinding on GPU,
    /// pre-allocated output <c>Run</c> on CPU.
    /// </summary>
    /// <returns>The shared [1, D] output buffer. The caller must not dispose it.</returns>
    private OrtValue RunSpeakerEncoder(OrtValue melOrt)
    {
        if (_speakerSession is null || _preSpeakerOutput is null || _speakerOutputArr is null)
            throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");

        if (_speakerIoBinding != null)
        {
            _speakerIoBinding.ClearBoundInputs();
            _speakerIoBinding.ClearBoundOutputs();
            _speakerIoBinding.BindInput(_speakerInputNames[0], melOrt);
            _speakerIoBinding.BindOutput(_speakerOutputNames[0], _preSpeakerOutput);
            _speakerIoBinding.SynchronizeBoundInputs();
            _speakerSession.RunWithBinding(_runOpts, _speakerIoBinding);
            _speakerIoBinding.SynchronizeBoundOutputs();
        }
        else
        {
            _speakerInputArr[0] = melOrt;
            _speakerSession.RunPreAllocated(_runOpts,
                _speakerInputNames, _speakerInputArr,
                _speakerOutputNames, _speakerOutputArr);
        }
        return _preSpeakerOutput;
    }

    private void CleanupSpeakerHotPath()
    {
        _speakerIoBinding?.Dispose(); _speakerIoBinding = null;
        _preSpeakerOutput?.Dispose(); _preSpeakerOutput = null;
        _speakerOutputArr = null;
    }

    #endregion Speaker encoder hot path

    #region Utilities

    /// <summary>Converts frame-major codes (frame * groups + group) to a [groups, frames] grid.</summary>
    private static AudioCodes ToAudioCodes((long[] Data, int Frames, int Groups) codes)
    {
        var (data, frames, groups) = codes;
        if (groups == 0)
            return new AudioCodes([], 1, 0);
        var grid = new long[groups * frames];
        for (int f = 0; f < frames; f++)
            for (int g = 0; g < groups; g++)
                grid[g * frames + f] = data[f * groups + g];
        return new AudioCodes(grid, groups, frames);
    }

    /// <summary>Converts a [groups, frames] grid to frame-major codes.</summary>
    private static (long[] Codes, int Frames, int Groups) FromAudioCodes(AudioCodes codes)
    {
        int frames = codes.Frames, groups = codes.Codebooks;
        var data = new long[frames * groups];
        var grid = codes.Data;
        for (int g = 0; g < groups; g++)
            for (int f = 0; f < frames; f++)
                data[f * groups + g] = grid[g * frames + f];
        return (data, frames, groups);
    }

    private static (long[] Codes, int Frames, int Groups) CombineCodes(
        (long[] Data, int Frames, int Groups) a,
        (long[] Data, int Frames, int Groups) b)
    {
        int totalFrames = a.Frames + b.Frames;
        int G = a.Groups;
        var combined = new long[totalFrames * G];
        Array.Copy(a.Data, combined, a.Frames * G);
        Array.Copy(b.Data, 0, combined, a.Frames * G, b.Frames * G);
        return (combined, totalFrames, G);
    }

    #endregion Utilities

    #region IDisposable

    /// <summary>
    /// Releases the talker, the codec and the speaker encoder sessions.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Releases the managed resources when <paramref name="disposing"/> is true.
    /// </summary>
    /// <param name="disposing">True when called from <see cref="Dispose()"/>.</param>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing)
            ReleaseNativeResources();
        _disposed = true;
    }

    private void ReleaseNativeResources()
    {
        _talker?.Dispose();
        _codec?.Dispose();
        CleanupSpeakerHotPath();
        _speakerSession?.Dispose();
        _runOpts?.Dispose();
    }

    #endregion IDisposable
}
