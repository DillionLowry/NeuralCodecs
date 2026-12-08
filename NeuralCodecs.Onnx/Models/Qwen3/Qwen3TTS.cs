using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Core.Audio;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Collections.Concurrent;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Qwen3-TTS text-to-speech with voice cloning, built-in speakers or voices described by an
/// instruction, depending on the model type. Supports single, batched and streaming generation.
/// Runs the ONNX graphs written by python_tools/Qwen3/export_qwen3.py: a talker with a
/// fixed-capacity KV cache, a code predictor that samples inside the graph, embedding lookups, an
/// optional speaker encoder, and the 12.5 Hz codec.
/// </summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use. Every generation call, including streams,
/// queues its sequences for one generation worker, which runs the queued sequences together in
/// batches of up to <see cref="BatchSize"/>. Encoding, decoding and speaker embeddings run on the
/// calling thread. Disposing the instance fails queued and running generations with
/// <see cref="ObjectDisposedException"/>, waits for running calls, and releases the sessions once
/// every open stream has ended.
/// </remarks>
public class Qwen3TTS : ITextToSpeech<Qwen3GenerationOptions>
{
    private readonly Qwen3TTSConfig _config;
    private readonly Qwen3Talker _talker;
    private readonly Qwen3Codec _codec;
    private readonly OrtSession? _speakerSession;
    private readonly BpeTokenizer _bpeTokenizer;
    private readonly RunOptions _runOpts = new RunOptions();
    private readonly LifetimeGuard _lifetime = new(typeof(Qwen3TTS));
    private readonly Qwen3GenerationScheduler _scheduler;

    // Speaker encoder embedding dimension (from config)
    private readonly int _speakerEmbedDim;

    // The speaker encoder runs on a mel spectrogram computed in C#, through an I/O binding on CUDA.
    private readonly bool _speakerOnCuda;
    private readonly string[] _speakerInputNames = [];
    private readonly string[] _speakerOutputNames = [];

    /// <summary>Gets whether the instance has been disposed.</summary>
    protected bool IsDisposed => _lifetime.IsDisposed;

    /// <summary>
    /// Gets the code generator.
    /// </summary>
    internal Qwen3Talker Talker => _talker;

    /// <summary>
    /// Gets the audio codec.
    /// </summary>
    internal Qwen3Codec Codec => _codec;

    /// <summary>
    /// Gets the model settings.
    /// </summary>
    public Qwen3TTSConfig Config => _config;

    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => _codec.OutputSampleRate;

    /// <summary>
    /// Gets the largest <see cref="BatchSize"/> the graphs support. It is 1 for graphs of format
    /// version 1, which have no batch dimension.
    /// </summary>
    public int MaxBatchSize => _talker.MaxBatch;

    /// <summary>Default of <see cref="BatchSize"/>.</summary>
    public const int DefaultBatchSize = 16;

    // Session settings that apply where the caller's runtime options leave them unset.
    private static readonly OnnxRuntimeOptions SessionDefaults = new()
    {
        OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
        EnableMemoryPattern = true,
        EnableCpuMemArena = true,
        LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR
    };

    private int _batchSize;

    /// <summary>
    /// Gets or sets how many requests <see cref="GenerateBatch(IReadOnlyList{Qwen3Request}, int?, CancellationToken)"/>
    /// runs in one generation loop. Larger batches run in parts of this size. Defaults to
    /// <see cref="DefaultBatchSize"/> or <see cref="MaxBatchSize"/>, whichever is smaller.
    /// The limit applies to every generation loop, so concurrent calls and streams share it.
    /// </summary>
    /// <remarks>
    /// Each row reserves KV cache for its prompt and frame limit, rounded up to 1,024 positions.
    /// With the default limit of 1,024 frames that is 2,048 positions: 235 MB per row in fp16 and
    /// 470 MB in fp32 for both model sizes.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is below 1 or above <see cref="MaxBatchSize"/>.</exception>
    public int BatchSize
    {
        get => Volatile.Read(ref _batchSize);
        set
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value);
            ArgumentOutOfRangeException.ThrowIfGreaterThan(value, MaxBatchSize);
            Volatile.Write(ref _batchSize, value);
        }
    }

    #region Construction

    /// <summary>
    /// Loads a graph folder that holds the ONNX graphs, their config.json and the tokenizer files,
    /// as written by python_tools/Qwen3/export_qwen3.py.
    /// </summary>
    /// <param name="onnxDir">
    /// Folder with config.json, the graphs, vocab.json, merges.txt and tokenizer_config.json.
    /// </param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.</param>
    /// <param name="codecDir">
    /// Optional codec directory with codec_encoder.onnx and vocoder.onnx. By default, a "codec"
    /// folder is searched for in <paramref name="onnxDir"/> and its two parents.
    /// </param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The model files are missing, invalid or cannot be loaded.</exception>
    public Qwen3TTS(string onnxDir, OnnxRuntimeOptions? runtimeOptions = null, string? codecDir = null)
        : this(onnxDir, onnxDir, runtimeOptions, codecDir)
    {
    }

    /// <summary>
    /// Loads the ONNX graphs of one folder with the model settings and tokenizer files of another.
    /// </summary>
    /// <param name="modelDir">
    /// Folder with config.json, vocab.json, merges.txt and tokenizer_config.json, such as the
    /// PyTorch checkpoint folder. Its model type and size must match the graphs.
    /// </param>
    /// <param name="onnxDir">
    /// Graph folder with config.json and the graphs, written by
    /// python_tools/Qwen3/export_qwen3.py.
    /// </param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.</param>
    /// <param name="codecDir">
    /// Optional codec directory with codec_encoder.onnx and vocoder.onnx. By default, a "codec"
    /// folder is searched for in <paramref name="onnxDir"/> and its two parents.
    /// </param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The model files are missing, invalid or cannot be loaded.</exception>
    public Qwen3TTS(string modelDir, string onnxDir, OnnxRuntimeOptions? runtimeOptions = null, string? codecDir = null)
    {
        // Managed state first: the config and the text tokenizer need no cleanup if they throw.
        Qwen3TTSConfig cfg;
        try
        {
            cfg = Qwen3TTSConfig.Load(modelDir, onnxDir);
            _bpeTokenizer = BpeTokenizer.Create(new TokenizerConfig
            {
                VocabPath = Path.Combine(modelDir, "vocab.json"),
                MergesPath = Path.Combine(modelDir, "merges.txt"),
                TokenizerConfigPath = Path.Combine(modelDir, "tokenizer_config.json")
            });
            CheckChatTemplateTokens(_bpeTokenizer, cfg);
        }
        catch (ConfigurationException ex)
        {
            throw new LoadException(ex.Message, ex, "Qwen3TTS", onnxDir);
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("Qwen3TTS", modelDir, ex);
        }

        _config = cfg;
        // A CUDA request without a usable CUDA provider falls back to CPU per session, and each
        // component reads the device of its own session.
        var sessionOptions = OnnxRuntimeOptions.Resolve(runtimeOptions, SessionDefaults);
        _speakerEmbedDim = cfg.SpeakerEncoder?.EncoderDimension ?? 0;

        try
        {
            _talker = new Qwen3Talker(cfg, sessionOptions);
            _codec = new Qwen3Codec(onnxDir, codecDir, sessionOptions, _talker.CaptureGate);
            _batchSize = Math.Min(DefaultBatchSize, _talker.MaxBatch);
            _scheduler = new Qwen3GenerationScheduler(_talker, () => BatchSize);
            if (cfg.GetModelPath(Qwen3TTSConfig.SpeakerEncoderFile) is { } speakerEncoder)
            {
                _speakerSession = new OrtSession(speakerEncoder, sessionOptions);
                _speakerInputNames = _speakerSession.InputNames;
                _speakerOutputNames = _speakerSession.OutputNames;
                _speakerOnCuda = OnnxSessionFactory.RunsOnCuda(_speakerSession.Session);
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
    /// Checks that the tokenizer encodes the chat markers as the single tokens the prompt layout
    /// expects. <see cref="InputBuilder"/> takes the role from the first 3 ids of the text prompt,
    /// drops the last 5 ids of the text prompt and the last 2 ids of the reference prompt.
    /// </summary>
    /// <exception cref="ConfigurationException">The tokenizer splits the markers differently.</exception>
    internal static void CheckChatTemplateTokens(BpeTokenizer tokenizer, Qwen3TTSConfig config)
    {
        long imStart = config.ImStartTokenId, imEnd = config.ImEndTokenId, assistant = config.AssistantTokenId;
        var text = tokenizer.Encode(PromptBuilder.BuildAssistantText("a"));
        var reference = tokenizer.Encode(PromptBuilder.BuildRefText("a"));
        var textMatches = text.Length >= 9
            && text[0] == imStart && text[1] == assistant
            && text[^5] == imEnd && text[^4] == text[2]
            && text[^3] == imStart && text[^2] == assistant && text[^1] == text[2];
        var referenceMatches = reference.Length >= 6
            && reference[0] == imStart && reference[1] == assistant && reference[2] == text[2]
            && reference[^2] == imEnd && reference[^1] == text[2];
        if (!textMatches || !referenceMatches)
        {
            throw new ConfigurationException(
                $"The tokenizer encodes '{PromptBuilder.BuildAssistantText("a").ReplaceLineEndings("\\n")}' as " +
                $"[{string.Join(", ", text)}]. The prompt needs <|im_start|> ({imStart}), assistant ({assistant}), " +
                $"<|im_end|> ({imEnd}) and the newline as single tokens. Use the tokenizer files of the model.");
        }
    }

    /// <summary>
    /// Finds the ONNX graph folder for a model from its size and type. The folders are named like
    /// python_tools/Qwen3/export_qwen3.py names them, Qwen3-TTS-12Hz-{size}-{type}-ONNX/{variant}.
    /// Searches <paramref name="exportRoot"/> when given, otherwise the model directory and its two
    /// parents, together with a "neuralcodecs" folder in each.
    /// </summary>
    /// <param name="modelDirectory">Directory containing config.json.</param>
    /// <param name="config">
    /// Optional config that selects the model size and type. Otherwise config.json is read.
    /// </param>
    /// <param name="preferGpu">Whether to prefer the CUDA variant over the CPU variants.</param>
    /// <param name="exportRoot">
    /// Optional folder holding the graph folders as Qwen3-TTS-12Hz-{size}-{type}-ONNX/{variant}.
    /// </param>
    /// <returns>The variant folder, which holds the talker graph.</returns>
    /// <exception cref="LoadException">config.json cannot be read, or no graph folder exists.</exception>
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
                // The model directory may be a checkpoint without ONNX models.
                config = Qwen3TTSConfig.ReadModelSettings(modelDirectory);
            }
            catch (Exception ex) when (ex is JsonException or InvalidOperationException)
            {
                throw new LoadException($"Could not read {configPath}: {ex.Message}", ex, "Qwen3TTS", modelDirectory);
            }
        }

        var folder = GraphFolderName(config)
            ?? throw new LoadException(
                $"config.json names model size '{config.TtsModelSize}' and type '{config.TtsModelType}', which have no ONNX graphs.",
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
                    if (Qwen3TTSConfig.IsModelFolder(candidate))
                        return candidate;
                    searched.Add(candidate);
                }
            }
        }

        throw new LoadException(
            $"No Qwen3-TTS ONNX graph folder with a {Qwen3TTSConfig.TalkerFile} was found. " +
            $"Searched: {string.Join(", ", searched)}", "Qwen3TTS", modelDirectory);
    }

    /// <summary>
    /// Returns the folders that may hold graph folders, grouped by search level. Every variant is
    /// tried at a level before the next level, so the nearest folder wins over a preferred variant
    /// further up.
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
    /// Folder that may hold the graph folders, next to the model directory or one of its two parents.
    /// </summary>
    internal const string ExportRootFolder = "neuralcodecs";

    /// <summary>
    /// Variant folders of a model's graphs, in search order with and without a CUDA device.
    /// </summary>
    internal static readonly string[] GpuVariants = ["cuda_fp16", "cpu_int8", "cpu_fp32"];

    /// <inheritdoc cref="GpuVariants"/>
    internal static readonly string[] CpuVariants = ["cpu_int8", "cpu_fp32"];

    /// <summary>
    /// Returns the graph folder name for the model size and type, without the -ONNX suffix, such as
    /// Qwen3-TTS-12Hz-0.6B-Base, or null when the config names neither.
    /// </summary>
    private static string? GraphFolderName(Qwen3TTSConfig config)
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
    public AudioResult Generate(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default) =>
        GenerateDetailed(text, options, cancellationToken).Audio;

    /// <summary>
    /// Generates speech as in <see cref="Generate"/> and returns the audio with the generated codec
    /// codes, a [code groups, frames] grid with <see cref="Qwen3TTSConfig.TalkerConfig.NumCodeGroups"/> groups.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// The text is empty, or an option needs another model type or names an unknown speaker or language.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    public SpeechGenerationResult GenerateDetailed(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Resolve(options);
        var maxNewTokens = OptionChecks.Required(merged.MaxNewTokens);
        using var request = Prepare(text, merged, maxNewTokens, streamingOutput: false);
        var job = new TalkerJob(request.Prompt, 0, null, cancellationToken);
        _scheduler.Submit([job]);
        // The job has completed when Wait returns or throws, so the prompt can be released.
        var codes = job.Wait();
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
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Resolve(options);
        if (OptionChecks.Required(merged.Streaming).DecodeChunks == false)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options), false,
                $"{nameof(Qwen3StreamingSettings.DecodeChunks)} is false, but {nameof(GenerateStreamAsync)} returns audio. " +
                $"Use {nameof(GenerateStreaming)} to stream only codes.");
        }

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
    /// name="xVectorOnly"/> is false, or the recording is too short for the speaker encoder
    /// (under about 53 ms).
    /// </exception>
    /// <exception cref="NotSupportedException">The model has no speaker encoder.</exception>
    public Qwen3Voice CreateVoice(
        string referenceAudioPath,
        string? referenceText = null,
        bool xVectorOnly = false,
        string? referenceTextPath = null)
    {
        using var lifetime = _lifetime.Enter();
        if (_config.SpeakerEncoder is null || _speakerSession is null)
            throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");
        var transcript = ResolveReferenceText(referenceText, referenceTextPath);
        var (wav, sr) = LoadReferenceAudio(referenceAudioPath);
        // The length after resampling to the speaker encoder's rate, as AudioResampler computes it.
        var encoderRate = _config.SpeakerEncoder.SampleRate;
        CheckSpeakerAudioLength((long)Math.Ceiling((double)wav.Length * encoderRate / sr), nameof(referenceAudioPath));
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
    /// Computes the speaker embedding for the given audio waveform.
    /// </summary>
    /// <param name="wav">Audio samples (mono float PCM).</param>
    /// <param name="sampleRate">Sample rate of the audio.</param>
    /// <returns>Speaker embedding vector of dimension <see cref="Qwen3TTSConfig.SpeakerEncoderConfig.EncoderDimension"/>.</returns>
    /// <exception cref="ArgumentException">The audio is too short for the speaker encoder (under about 53 ms).</exception>
    /// <exception cref="NotSupportedException">The model has no speaker encoder.</exception>
    public float[] ComputeSpeakerEmbedding(float[] wav, int sampleRate)
    {
        using var lifetime = _lifetime.Enter();
        var spkCfg = _config.SpeakerEncoder
            ?? throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");
        if (sampleRate != spkCfg.SampleRate)
            wav = AudioResampler.Resample(wav, sampleRate, spkCfg.SampleRate);

        using var melOrt = ComputeMelOrt(wav);
        using var output = RunSpeakerEncoder(melOrt);
        return OrtTensor.CopyFloatData(output);
    }

    /// <summary>
    /// Computes the speaker embedding as an OrtValue (ownership transfers to caller). The audio
    /// must already be at the speaker encoder's sample rate.
    /// </summary>
    /// <param name="wav">Audio samples (mono float PCM).</param>
    /// <returns>Speaker embedding [1, 1, D] that must be disposed by the caller.</returns>
    internal OrtValue ComputeSpeakerEmbedding(float[] wav)
    {
        using var lifetime = _lifetime.Enter();
        using var melOrt = ComputeMelOrt(wav);
        using var output = RunSpeakerEncoder(melOrt);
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
        using var lifetime = _lifetime.Enter();
        return _codec.Encode([wav], [sampleRate])[0];
    }

    /// <summary>
    /// Decodes codec codes from <see cref="EncodeAudio"/> or generation back to audio.
    /// </summary>
    public (float[] Audio, int SampleRate) DecodeAudio((long[] Codes, int Frames, int Groups) codes)
    {
        using var lifetime = _lifetime.Enter();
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
    /// The chunks. The enumerator must be fully consumed or disposed to end the sequence and release
    /// its ONNX resources. Other calls may run while it is open, and their sequences share the
    /// generation loop with it.
    /// </returns>
    /// <exception cref="ArgumentException">Thrown by this call if an argument is invalid.</exception>
    public IEnumerable<Qwen3StreamingChunk> GenerateStreaming(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Resolve(options);
        return StreamCodes(text, merged, cancellationToken);
    }

    private IEnumerable<Qwen3StreamingChunk> StreamCodes(string text, Qwen3GenerationOptions opts, CancellationToken cancellationToken)
    {
        // Keeps the sessions alive while the caller holds the stream between chunks. Acquiring it
        // throws if the model was disposed between the call and the first chunk.
        using var lease = _lifetime.AcquireLease();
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

        foreach (var chunk in GenerateChunks(
            request.Prompt, OptionChecks.Required(streaming.ChunkSizeFrames), cancellationToken))
        {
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
            _lifetime.ThrowIfDisposed();
        }
    }

    /// <summary>
    /// Queues one streaming sequence and yields its code chunks as the generation worker produces
    /// them. Ending the enumeration early cancels the sequence.
    /// </summary>
    /// <exception cref="OperationCanceledException">The token was canceled.</exception>
    /// <exception cref="ObjectDisposedException">The model was disposed during generation.</exception>
    private IEnumerable<CodeChunk> GenerateChunks(TalkerPrompt prompt, int chunkSizeFrames, CancellationToken cancellationToken)
    {
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        using var chunks = new BlockingCollection<CodeChunk>();
        var job = new TalkerJob(prompt, chunkSizeFrames, chunks.Add, stop.Token);
        // The worker adds every chunk before it completes the job, so this ends the enumeration
        // after the last one.
        var closed = job.Completion.ContinueWith(
            _ => chunks.CompleteAdding(), CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        _scheduler.Submit([job]);
        try
        {
            // The token cancels the job, which then ends the enumeration, so the wait itself needs none.
            foreach (var chunk in chunks.GetConsumingEnumerable(CancellationToken.None))
                yield return chunk;
            // Throws the error or cancellation that ended the sequence.
            job.Wait();
        }
        finally
        {
            // The prompt and the collection must outlive the sequence.
            stop.Cancel();
            job.WaitQuietly();
            closed.Wait(CancellationToken.None);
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
    /// <remarks>
    /// Every request is prepared and queued before generation starts, and each is decoded as soon
    /// as its codes are ready while later parts generate. The KV cache holds every row of the
    /// largest batch until the instance is disposed. See <see cref="BatchSize"/> for its size.
    /// </remarks>
    public IReadOnlyList<SpeechGenerationResult> GenerateBatch(
        IReadOnlyList<Qwen3Request> requests, int? maxNewTokens = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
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
        var results = new List<SpeechGenerationResult>(items.Length);
        var prepared = new List<PreparedRequest>(items.Length);
        var jobs = new List<TalkerJob>(items.Length);
        // Stops the remaining sequences when one fails or decoding throws.
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        try
        {
            for (int i = 0; i < items.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var limit = maxNewTokens ?? OptionChecks.Required(items[i].MaxNewTokens);
                prepared.Add(Prepare(requests[i].Text, items[i], limit, streamingOutput: false));
            }

            foreach (var request in prepared)
                jobs.Add(new TalkerJob(request.Prompt, 0, null, stop.Token));
            _scheduler.Submit(jobs);
            for (int i = 0; i < prepared.Count; i++)
            {
                var codes = jobs[i].Wait();
                cancellationToken.ThrowIfCancellationRequested();
                results.Add(Finish(prepared[i], codes, prepared[i].Prompt.MaxNewTokens));
            }
        }
        catch
        {
            stop.Cancel();
            throw;
        }
        finally
        {
            // A queued or running sequence reads its prompt until its job completes.
            foreach (var job in jobs)
                job.WaitQuietly();
            foreach (var request in prepared)
                request.Dispose();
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
            {
                throw new ArgumentException(
                    $"Unknown speaker '{opts.Speaker}'. Available: {string.Join(", ", _config.Talker.SpkId?.Keys.ToArray() ?? [])}.",
                    nameof(opts));
            }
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

    /// <summary>
    /// Throws when audio is too short for the speaker encoder. Its dilated convolutions reflect pad
    /// up to 4 frames on each side, so the mel spectrogram needs at least 5 frames.
    /// </summary>
    /// <param name="samples">Length of the audio at the speaker encoder's sample rate.</param>
    /// <param name="paramName">Name of the argument that holds the audio.</param>
    private void CheckSpeakerAudioLength(long samples, string paramName)
    {
        const int minFrames = 5;
        var melCfg = SpeakerMelConfig();
        if (MelSpectrogram.FrameCount((int)Math.Min(samples, int.MaxValue), melCfg) >= minFrames)
            return;

        // The mel spectrogram pads (NFft - HopLength) / 2 samples on each side.
        var minSamples = melCfg.NFft + (minFrames - 1) * melCfg.HopLength - 2 * ((melCfg.NFft - melCfg.HopLength) / 2);
        throw new ArgumentException(
            $"The reference audio is too short for the speaker encoder. It needs at least {minSamples} samples " +
            $"({1000.0 * minSamples / melCfg.SampleRate:0} ms) at {melCfg.SampleRate} Hz, but has {samples}.",
            paramName);
    }

    private MelSpectrogram.Config SpeakerMelConfig()
    {
        var spkCfg = _config.SpeakerEncoder
            ?? throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");
        return new MelSpectrogram.Config
        {
            SampleRate = spkCfg.SampleRate,
            NFft = spkCfg.NFft,
            HopLength = spkCfg.HopSize,
            WinLength = spkCfg.WinSize,
            NumMels = spkCfg.NumMels,
            Fmin = spkCfg.FMin,
            Fmax = spkCfg.FMax
        };
    }

    private OrtValue ComputeMelOrt(float[] wav)
    {
        CheckSpeakerAudioLength(wav.Length, nameof(wav));
        var melCfg = SpeakerMelConfig();
        int T = MelSpectrogram.FrameCount(wav.Length, melCfg);
        var ortVal = OrtTensor.AllocFloat([1, T, melCfg.NumMels]);
        MelSpectrogram.ComputeInto(wav, melCfg, ortVal.GetTensorMutableDataAsSpan<float>());
        return ortVal;
    }

    #endregion Internal processing

    #region Speaker encoder

    /// <summary>
    /// Runs the speaker encoder on a mel spectrogram [1, T, mels]. On CUDA the input is bound
    /// through an I/O binding. Each call uses its own binding and output, so calls may overlap.
    /// </summary>
    /// <returns>The embedding [1, D]. The caller disposes it.</returns>
    private OrtValue RunSpeakerEncoder(OrtValue melOrt)
    {
        if (_speakerSession is null)
            throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");

        var output = OrtTensor.AllocFloat([1, _speakerEmbedDim]);
        try
        {
            using var gate = _talker.CaptureGate.EnterRun();
            if (_speakerOnCuda)
            {
                using var binding = _speakerSession.CreateIoBinding();
                binding.BindInput(_speakerInputNames[0], melOrt);
                binding.BindOutput(_speakerOutputNames[0], output);
                binding.SynchronizeBoundInputs();
                _speakerSession.RunWithBinding(_runOpts, binding);
                binding.SynchronizeBoundOutputs();
            }
            else
            {
                _speakerSession.RunPreAllocated(_runOpts, _speakerInputNames, [melOrt], _speakerOutputNames, [output]);
            }
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }

    #endregion Speaker encoder

    #region Utilities

    /// <summary>Converts frame-major codes (frame * groups + group) to a [groups, frames] grid.</summary>
    private static AudioCodes ToAudioCodes((long[] Data, int Frames, int Groups) codes)
    {
        var (data, frames, groups) = codes;
        if (groups == 0)
            return new AudioCodes([], 1, 0);
        var grid = new long[groups * frames];
        for (int f = 0; f < frames; f++)
        {
            for (int g = 0; g < groups; g++)
                grid[g * frames + f] = data[f * groups + g];
        }

        return new AudioCodes(grid, groups, frames);
    }

    /// <summary>Converts a [groups, frames] grid to frame-major codes.</summary>
    private static (long[] Codes, int Frames, int Groups) FromAudioCodes(AudioCodes codes)
    {
        int frames = codes.Frames, groups = codes.Codebooks;
        var data = new long[frames * groups];
        var grid = codes.Data;
        for (int g = 0; g < groups; g++)
        {
            for (int f = 0; f < frames; f++)
                data[f * groups + g] = grid[g * frames + f];
        }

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
    /// <remarks>
    /// Fails queued and running generations with <see cref="ObjectDisposedException"/>, waits for
    /// the other running calls, and releases the sessions when the last open stream ends.
    /// </remarks>
    protected virtual void Dispose(bool disposing)
    {
        if (!disposing)
            return;
        _scheduler.Shutdown();
        _lifetime.TryDispose(ReleaseNativeResources);
    }

    private void ReleaseNativeResources()
    {
        _scheduler?.Dispose();
        _talker?.Dispose();
        _codec?.Dispose();
        _speakerSession?.Dispose();
        _runOpts?.Dispose();
    }

    #endregion IDisposable
}
