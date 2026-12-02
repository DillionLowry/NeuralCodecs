using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Diagnostics;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Qwen3 TTS implementation providing high-quality text-to-speech synthesis with voice cloning
/// support. Supports single generation, batch processing, and streaming synthesis with optional
/// reference audio.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread. With the original export, generating while a stream from the same instance
/// is unfinished throws <see cref="InvalidOperationException"/>. <see cref="DecodeAudio"/> may be
/// called between chunks.
/// </remarks>
public partial class Qwen3TTS : IQwenTTS, ITextToSpeech<Qwen3GenerationOptions>
{
    /// <summary>
    /// Pass as the codec directory to use an onnx-community export's stock fixed-size codec, even
    /// when a variable-length codec is available.
    /// </summary>
    public const string StockCodec = "stock";

    private readonly Qwen3TTSConfig _config;
    private readonly IQwen3Talker _talker;
    private readonly IQwen3Codec _tokenizer;
    private readonly OrtSession? _speakerSession;
    private readonly bool _usesCommunityExport;
    // True for onnx-community exports, whose speaker encoder computes the mel spectrogram itself.
    private readonly bool _speakerTakesAudio;
    private readonly BpeTokenizer _bpeTokenizer;
    private readonly RunOptions _runOpts = new RunOptions();
    private bool _disposed;

    // Cached suppress-token array - depends only on vocabSize and eosId (both fixed from config)
    private readonly int[] _suppressTokens;

    // Speaker encoder embedding dimension (from config)
    private readonly int _speakerEmbedDim;

    // Speaker encoder pre-allocated output and IOBinding state Set only for the original export,
    // which runs the speaker encoder on a precomputed mel spectrogram.
    private OrtValue? _preSpeakerOutput;          // [1, D] - reused across calls

    private OrtIoBinding? _speakerIoBinding;
    private OrtMemoryInfo? _speakerCpuMem;
    private readonly bool _speakerGpuAvailable;
    private readonly string[] _speakerInputNames = [];
    private readonly string[] _speakerOutputNames = [];
    private readonly OrtValue[] _speakerInputArr = new OrtValue[1];
    private OrtValue[]? _speakerOutputArr;

    /// <summary>
    /// Gets the Talker of the original ONNX export.
    /// </summary>
    /// <exception cref="NotSupportedException">
    /// The model uses an onnx-community export. Use <see cref="TalkerBackend"/>.
    /// </exception>
    internal Talker Talker => _talker as Talker
        ?? throw new NotSupportedException("onnx-community exports have no Talker instance. Use TalkerBackend.");

    /// <summary>
    /// Gets the audio tokenizer of the original ONNX export.
    /// </summary>
    /// <exception cref="NotSupportedException">
    /// The model uses an onnx-community export. Use <see cref="Codec"/>.
    /// </exception>
    internal Tokenizer12Hz Tokenizer => _tokenizer as Tokenizer12Hz
        ?? throw new NotSupportedException("onnx-community exports have no Tokenizer12Hz instance. Use Codec.");

    /// <summary>
    /// Gets the code generator for the loaded export.
    /// </summary>
    internal IQwen3Talker TalkerBackend => _talker;

    /// <summary>
    /// Gets the audio codec for the loaded export.
    /// </summary>
    internal IQwen3Codec Codec => _tokenizer;

    public Qwen3TTSConfig Config => _config;

    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => _tokenizer.OutputSampleRate;

    /// <summary>
    /// Gets whether the codec decodes a whole sequence in one run with the variable-length decoder
    /// of an onnx-community export. False means long audio is stitched from decoder windows, as
    /// with the stock onnx-community codec and the original export.
    /// </summary>
    public bool UsesVariableLengthDecoder => _tokenizer is CommunityCodec { UsesVariableLengthDecoder: true };

    #region Construction

    /// <summary>
    /// Initializes a new Qwen3TTS instance with the specified model and ONNX directories. Loads
    /// configuration, initializes all sub-models, and prepares cached resources for efficient generation.
    /// </summary>
    /// <param name="modelDir">
    /// Path to the model configuration directory (containing vocab.json, merges.txt).
    /// </param>
    /// <param name="onnxDir">
    /// Path to the ONNX models directory. A directory with manifest.json is loaded as an
    /// onnx-community export.
    /// </param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.</param>
    /// <param name="codecDir">
    /// Optional variable-length codec directory for onnx-community exports. By default, a
    /// "codec-variable" folder is searched for in the export and its two parents. If none exists,
    /// the stock fixed-size codec is stitched from overlapping windows and a trace warning is
    /// logged. <see cref="UsesVariableLengthDecoder"/> reports which one is in use.
    /// </param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The model files are missing or cannot be loaded.</exception>
    public Qwen3TTS(string modelDir, string onnxDir, OnnxRuntimeOptions? runtimeOptions = null, string? codecDir = null)
    {
        Qwen3TTSConfig cfg;
        try
        {
            cfg = Qwen3TTSConfig.Load(modelDir);
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("Qwen3TTS", modelDir, ex);
        }
        cfg.OnnxDir = onnxDir;

        _config = cfg;
        _usesCommunityExport = Qwen3ExportManifest.Exists(onnxDir);
        var sessionOptions = _usesCommunityExport
            ? Qwen3Runtime.ResolveCommunity(runtimeOptions)
            : Qwen3Runtime.Resolve(runtimeOptions);
        // Managed state first: the text tokenizer and cached tables need no cleanup if they throw.
        try
        {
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

        // Cache suppress tokens - depends only on config, never changes
        _suppressTokens = BuildSuppressTokens(cfg.Talker.VocabSize, cfg.Talker.CodecEosTokenId);

        // Speaker encoder dimensions and pre-allocated output
        _speakerEmbedDim = cfg.SpeakerEncoder?.EncoderDimension ?? 0;
        _speakerGpuAvailable = Qwen3Runtime.UsesCuda(sessionOptions);

        try
        {
            if (_usesCommunityExport)
            {
                var manifest = Qwen3ExportManifest.Load(onnxDir);
                _talker = new CommunityTalker(cfg.Talker, cfg.TtsModelType, manifest, sessionOptions);
                _tokenizer = new CommunityCodec(manifest, codecDir, sessionOptions);
                _speakerSession = manifest.Has("speaker_encoder") ? manifest.Open("speaker_encoder", sessionOptions) : null;
                // The onnx-community speaker encoder takes audio. A NeuralCodecs export's takes a
                // mel spectrogram, like the original export's.
                _speakerTakesAudio = !manifest.IsNative;
                if (_speakerSession is not null && manifest.IsNative)
                {
                    _speakerInputNames = _speakerSession.InputNames;
                    _speakerOutputNames = _speakerSession.OutputNames;
                    InitSpeakerHotPath(_speakerSession);
                }
            }
            else
            {
                _talker = new Talker(cfg.Talker, onnxDir, sessionOptions);
                _tokenizer = new Tokenizer12Hz(onnxDir, sessionOptions);
                _speakerSession = new OrtSession(Path.Combine(onnxDir, "speaker_encoder.onnx"), sessionOptions);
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
    /// Finds the ONNX directory for a model, searching the model directory and its two parents.
    /// </summary>
    /// <param name="modelDirectory">Directory containing config.json.</param>
    /// <param name="config">
    /// Optional config that selects the model size. Otherwise config.json is read.
    /// </param>
    /// <param name="preferGpu">Whether to prefer a CUDA variant over a CPU variant.</param>
    /// <returns>
    /// The ONNX directory. A NeuralCodecs export takes precedence over an onnx-community export,
    /// which takes precedence over the original export. Selecting an onnx-community int4 export,
    /// which is untested, logs a trace warning.
    /// </returns>
    /// <exception cref="LoadException">No matching directory exists.</exception>
    public static string ResolveOnnxDirectory(
        string modelDirectory,
        Qwen3TTSConfig? config = null,
        bool preferGpu = true)
    {
        var found = FindNativeExport(modelDirectory, preferGpu) ?? FindCommunityExport(modelDirectory, preferGpu);
        if (found is not null)
            return found;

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

        var searched = new List<string>(3);
        var current = new DirectoryInfo(modelDirectory);
        for (var depth = 0; depth < 3 && current is not null; depth++, current = current.Parent)
        {
            var candidate = Path.Combine(current.FullName, config.OnnxDirSuffix);
            if (Directory.Exists(candidate))
                return candidate;
            searched.Add(candidate);
        }

        throw new LoadException(
            $"ONNX directory not found. Searched: {string.Join(", ", searched)}", "Qwen3TTS", modelDirectory);
    }

    /// <summary>
    /// Returns the export folder name for config.json's model size and type, such as
    /// Qwen3-TTS-12Hz-0.6B-Base, or null when config.json is missing or names neither.
    /// </summary>
    private static string? ExportFolderName(string modelDirectory)
    {
        var configPath = Path.Combine(modelDirectory, "config.json");
        if (!File.Exists(configPath))
            return null;

        using var json = JsonDocument.Parse(File.ReadAllText(configPath));
        var root = json.RootElement;
        var size = root.TryGetProperty("tts_model_size", out var sizeValue) ? sizeValue.GetString() : null;
        var type = root.TryGetProperty("tts_model_type", out var typeValue) ? typeValue.GetString() : null;
        var sizeName = size switch { "0b6" => "0.6B", "1b7" => "1.7B", _ => null };
        var typeName = type switch
        {
            "base" => "Base",
            "custom_voice" => "CustomVoice",
            "voice_design" => "VoiceDesign",
            _ => null
        };
        return sizeName is null || typeName is null ? null : $"Qwen3-TTS-12Hz-{sizeName}-{typeName}";
    }

    /// <summary>
    /// Variant folders of a NeuralCodecs export, in search order with and without a CUDA device.
    /// </summary>
    internal static readonly string[] NativeGpuVariants = ["cuda_fp16", "cpu_int8", "cpu_fp32"];

    /// <inheritdoc cref="NativeGpuVariants"/>
    internal static readonly string[] NativeCpuVariants = ["cpu_int8", "cpu_fp32"];

    /// <summary>
    /// Finds the NeuralCodecs export matching config.json's model size and type:
    /// {folder}-ONNX/{variant} or neuralcodecs/{folder}-ONNX/{variant} in the model directory or
    /// its two parents.
    /// </summary>
    private static string? FindNativeExport(string modelDirectory, bool preferGpu)
    {
        if (ExportFolderName(modelDirectory) is not { } folder)
            return null;

        var variants = preferGpu ? NativeGpuVariants : NativeCpuVariants;
        var current = new DirectoryInfo(modelDirectory);
        for (var depth = 0; depth < 3 && current is not null; depth++, current = current.Parent)
        {
            foreach (var variant in variants)
            {
                foreach (var root in new[] { current.FullName, Path.Combine(current.FullName, "neuralcodecs") })
                {
                    var candidate = Path.Combine(root, folder + "-ONNX", variant);
                    if (File.Exists(Path.Combine(candidate, Qwen3ExportManifest.NativeFileName)))
                        return candidate;
                }
            }
        }
        return null;
    }

    /// <summary>
    /// Finds the onnx-community export matching config.json's model size and type. Only variants
    /// whose talker has been downloaded are considered.
    /// </summary>
    private static string? FindCommunityExport(string modelDirectory, bool preferGpu)
    {
        if (ExportFolderName(modelDirectory) is not { } folder)
            return null;

        // fp16 is excluded: the onnx-community fp16 talkers overflow in RMSNorm and never reach
        // EOS. Mixed-precision fp16 exports live outside this layout and are passed explicitly.
        string[] variants = preferGpu
            ? ["cuda_fp32", "cuda_int4", "cpu_fp32", "cpu_int4"]
            : ["cpu_fp32", "cpu_int4"];
        var current = new DirectoryInfo(modelDirectory);
        for (var depth = 0; depth < 3 && current is not null; depth++, current = current.Parent)
        {
            foreach (var variant in variants)
            {
                var candidate = Path.Combine(current.FullName, "onnx-community", folder, variant);
                if (Qwen3ExportManifest.Exists(candidate) && Qwen3ExportManifest.Load(candidate).Has("talker_cache"))
                {
                    if (variant.EndsWith("_int4", StringComparison.Ordinal))
                        Trace.TraceWarning(
                            $"Qwen3 discovery selected the {variant} export, which has not been tested: {candidate}. " +
                            "Download an fp32 export or pass the ONNX directory explicitly.");
                    return candidate;
                }
            }
        }
        return null;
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
    /// codes, a [16, frames] grid.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// The text is empty, or an option needs another model type or names an unknown speaker or language.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    public SpeechGenerationResult GenerateDetailed(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Resolve(options);
        return GenerateCore(text, merged, OptionChecks.Required(merged.MaxNewTokens), cancellationToken);
    }

    private SpeechGenerationResult GenerateCore(string text, Qwen3GenerationOptions opts, int maxNewTokens, CancellationToken cancellationToken)
    {
        OptionChecks.Positive(maxNewTokens, nameof(maxNewTokens));
        var voice = opts.Voice;
        var xVectorOnly = voice?.XVectorOnly ?? false;

        (OrtValue? spkEmb, (long[] Data, int Frames, int Groups) refCode, bool hasRef) refResult = default;

        if (voice is not null)
            refResult = ProcessReferenceAudio(voice.Audio, voice.SampleRate, xVectorOnly);

        var (spkEmb, refCode, hasRef) = refResult;

        // Wrap single-item data in fixed-size lists to avoid repeated List<T> boxing overhead for
        // the common single-sample case. InputBuilder receives IReadOnlyList so no API change needed.
        using var voiceClone = new Qwen3VoiceClonePrompt
        {
            RefCode = [hasRef ? refCode : default],
            RefSpkEmbedding = [spkEmb],
            XVectorOnlyMode = [xVectorOnly],
            IclMode = [!xVectorOnly && hasRef]
        };

        var inputText = PromptBuilder.BuildAssistantText(text);
        var inputIdsFlat = new List<long[]>(1) { _bpeTokenizer.Encode(inputText) };

        List<long[]?>? refIds = null;
        if (!xVectorOnly && !string.IsNullOrEmpty(voice?.Text))
        {
            var refPrompt = PromptBuilder.BuildRefText(voice.Text);
            refIds = [_bpeTokenizer.Encode(refPrompt)];
        }

        // Match the official defaults: every voice clone, including x-vector-only, uses streaming
        // text mode. CustomVoice, VoiceDesign, and plain generation see all text during prefill.
        bool useNonStreamingMode = !hasRef;

        using var inputs = InputBuilder.BuildTalkerInputsNp(
            _config, _talker.Embeddings,
            inputIdsFlat, BuildInstructIds(opts), refIds,
            voiceClone,
            [OptionChecks.Required(opts.Language)],
            [opts.Speaker],
            nonStreamingMode: useNonStreamingMode);

        int eosId = _config.Talker.CodecEosTokenId;
        var sub = OptionChecks.Required(opts.Subtalker);

        var genResult = _talker.GenerateCodes(
            inputs.InputsEmbeds, inputs.AttentionMask,
            inputs.TrailingTextHidden, inputs.TtsPadEmbed,
            maxNewTokens,
            OptionChecks.Required(opts.DoSample), OptionChecks.Required(opts.TopK), OptionChecks.Required(opts.TopP), OptionChecks.Required(opts.Temperature),
            OptionChecks.Required(opts.RepetitionPenalty),
            eosId, _suppressTokens,
            OptionChecks.Required(sub.DoSample), OptionChecks.Required(sub.TopK), OptionChecks.Required(sub.TopP), OptionChecks.Required(sub.Temperature),
            opts.Seed, cancellationToken);

        // Dispose voiceClone - OrtValues inside are no longer needed after GenerateCodes
        voiceClone.Dispose();

        // The end token is not part of the codes, so codes that fill the limit never reached it.
        bool reachedLimit = genResult.Codes[0].Frames >= maxNewTokens;
        if (reachedLimit)
            GenerationLimit.Warn("Qwen3-TTS", maxNewTokens);

        // Decode codes -> audio
        var decodeList = new List<(long[], int, int)>(genResult.Codes.Count);
        (long[] Codes, int Frames, int Groups) generatedCode = ([], 0, 0);

        foreach (var sample in genResult.Codes)
        {
            generatedCode = sample;
            decodeList.Add(hasRef ? CombineCodes(refCode, sample) : sample);
        }

        var (wavs, srOut) = _tokenizer.Decode(decodeList);
        var outputWav = wavs[0];

        if (hasRef)
        {
            int refSamples = refCode.Frames * _tokenizer.DecodeUpsampleRate;
            outputWav = refSamples >= outputWav.Length
                ? []
                : outputWav.AsSpan(refSamples).ToArray();
        }

        return new SpeechGenerationResult(
            new AudioResult(outputWav, srOut) { ReachedLengthLimit = reachedLimit }, ToAudioCodes(generatedCode));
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
        if (_config.SpeakerEncoder is null)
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

        if (_speakerTakesAudio)
        {
            using var embedding = ComputeCommunitySpeakerEmbedding(wav);
            return OrtTensor.CopyFloatData(embedding);
        }

        using var melOrt = ComputeMelOrt(wav);
        return OrtTensor.CopyFloatData(RunSpeakerEncoder(melOrt));
    }

    /// <summary>
    /// Computes the speaker embedding as an OrtValue (ownership transfers to caller). The audio
    /// must already be at the speaker encoder's sample rate.
    /// </summary>
    /// <param name="wav">Audio samples (mono float PCM).</param>
    /// <returns>Speaker embedding OrtValue that must be disposed by the caller.</returns>
    internal OrtValue ComputeSpeakerEmbedding(float[] wav)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_speakerTakesAudio)
            return ComputeCommunitySpeakerEmbedding(wav);

        using var melOrt = ComputeMelOrt(wav);
        var output = RunSpeakerEncoder(melOrt);

        // Clone from pre-allocated output into caller-owned ORT buffer [1, 1, D]. Ownership
        // transfers to the caller (stored in Qwen3VoiceClonePrompt, disposed after GenerateCodes).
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
        return _tokenizer.Encode([wav], [sampleRate])[0];
    }

    /// <summary>
    /// Decodes codec codes from <see cref="EncodeAudio"/> or generation back to audio.
    /// </summary>
    public (float[] Audio, int SampleRate) DecodeAudio((long[] Codes, int Frames, int Groups) codes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (wavs, sr) = _tokenizer.Decode([codes]);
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
    /// The chunks. The enumerator must be fully consumed or disposed to release ONNX resources.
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

        var streaming = OptionChecks.Required(opts.Streaming);
        int overlapFrames = OptionChecks.Required(streaming.OverlapFrames);
        bool decodeChunks = OptionChecks.Required(streaming.DecodeChunks);
        var voice = opts.Voice;
        var xVectorOnly = voice?.XVectorOnly ?? false;

        (OrtValue? spkEmb, (long[] Data, int Frames, int Groups) refCode, bool hasRef) refResult = default;

        if (voice is not null)
            refResult = ProcessReferenceAudio(voice.Audio, voice.SampleRate, xVectorOnly);

        var (spkEmb, refCode, hasRef) = refResult;

        using var voiceClone = new Qwen3VoiceClonePrompt
        {
            RefCode = [hasRef ? refCode : default],
            RefSpkEmbedding = [spkEmb],
            XVectorOnlyMode = [xVectorOnly],
            IclMode = [!xVectorOnly && hasRef]
        };

        var inputText = PromptBuilder.BuildAssistantText(text);
        var inputIdsFlat = new List<long[]>(1) { _bpeTokenizer.Encode(inputText) };

        List<long[]?>? refIds = null;
        if (!xVectorOnly && !string.IsNullOrEmpty(voice?.Text))
        {
            var refPrompt = PromptBuilder.BuildRefText(voice.Text);
            refIds = [_bpeTokenizer.Encode(refPrompt)];
        }

        // Streaming output always uses streaming text mode (nonStreamingMode: false) so the model
        // can start producing codes before all text is consumed.
        using var inputs = InputBuilder.BuildTalkerInputsNp(
            _config, _talker.Embeddings,
            inputIdsFlat, BuildInstructIds(opts), refIds,
            voiceClone,
            [OptionChecks.Required(opts.Language)],
            [opts.Speaker],
            nonStreamingMode: false);

        int eosId = _config.Talker.CodecEosTokenId;
        var sub = OptionChecks.Required(opts.Subtalker);

        int chunkIdx = 0;
        int maxNewTokens = OptionChecks.Required(opts.MaxNewTokens);
        int generatedFrames = 0;
        int refSamples = hasRef ? refCode.Frames * _tokenizer.DecodeUpsampleRate : 0;
        int upsample = _tokenizer.DecodeUpsampleRate;

        // Overlap-and-crossfade state: keep trailing codes from the previous chunk so the decoder
        // has context across the boundary.
        (long[] Data, int Frames, int Groups) prevOverlapCodes = default;
        float[]? prevOverlapAudio = null; // decoded tail from previous decode (overlap region)
        int lastSampleRate = 0;

        foreach (var coreOutput in _talker.GenerateCodesStreaming(
            inputs.InputsEmbeds, inputs.AttentionMask,
            inputs.TrailingTextHidden, inputs.TtsPadEmbed,
            maxNewTokens,
            OptionChecks.Required(opts.DoSample), OptionChecks.Required(opts.TopK), OptionChecks.Required(opts.TopP), OptionChecks.Required(opts.Temperature),
            OptionChecks.Required(opts.RepetitionPenalty),
            eosId, _suppressTokens,
            OptionChecks.Required(sub.DoSample), OptionChecks.Required(sub.TopK), OptionChecks.Required(sub.TopP), OptionChecks.Required(sub.Temperature),
            OptionChecks.Required(streaming.ChunkSizeFrames),
            opts.Seed, cancellationToken))
        {
            // Take batch element 0 (single-text streaming)
            var chunk = coreOutput.Chunks[0];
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

                var (wavs, sr) = _tokenizer.Decode([decodeInput]);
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
                    // decode's rendering of the same overlap region to produce a smooth transition.
                    int fadeLen = Math.Min(prevOverlapAudio.Length, overlapSamples);
                    fadeLen = Math.Min(fadeLen, rawAudio.Length);

                    for (int i = 0; i < fadeLen; i++)
                    {
                        float t = (float)i / fadeLen; // 0 → 1
                        rawAudio[i] = prevOverlapAudio[i] * (1f - t) + rawAudio[i] * t;
                    }

                    // Emit from start (crossfaded overlap is now blended in) but trim the overlap
                    // prefix that was only there for context - actually we keep it because we
                    // withheld it from the previous chunk.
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

    /// <summary>
    /// Generates several texts. The original export runs them in one generation loop, and the
    /// onnx-community export runs them one after another. Each request keeps its own voice,
    /// language, sampling settings and seed.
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
        int B = requests.Count;
        var items = new Qwen3GenerationOptions[B];
        for (int i = 0; i < B; i++)
        {
            if (requests[i] is null || string.IsNullOrWhiteSpace(requests[i].Text))
                throw new ArgumentException($"Item {i}: Text must not be empty.", nameof(requests));
            items[i] = Resolve(requests[i].Options);
        }

        if (!_talker.SupportsBatch)
        {
            // The KV-cache talker has a fixed batch of 1.
            var sequential = new List<SpeechGenerationResult>(B);
            for (int i = 0; i < B; i++)
                sequential.Add(GenerateCore(requests[i].Text, items[i], maxNewTokens ?? OptionChecks.Required(items[i].MaxNewTokens), cancellationToken));
            return sequential;
        }

        // Process reference audio for each item
        var spkEmbs = new List<OrtValue?>(B);
        var refCodes = new List<(long[] Data, int Frames, int Groups)>(B);
        var xVectorModes = new List<bool>(B);
        var iclModes = new List<bool>(B);
        var hasRefs = new bool[B];

        try
        {
            for (int i = 0; i < B; i++)
            {
                if (items[i].Voice is { } voice)
                {
                    var (spkEmb, refCode, hasRef) = ProcessReferenceAudio(voice.Audio, voice.SampleRate, voice.XVectorOnly);
                    spkEmbs.Add(spkEmb);
                    refCodes.Add(hasRef ? refCode : default);
                    xVectorModes.Add(voice.XVectorOnly);
                    iclModes.Add(!voice.XVectorOnly && hasRef);
                    hasRefs[i] = hasRef;
                }
                else
                {
                    spkEmbs.Add(null);
                    refCodes.Add(default);
                    xVectorModes.Add(false);
                    iclModes.Add(false);
                }
            }
        }
        catch
        {
            // The Qwen3VoiceClonePrompt that would own these does not exist yet.
            foreach (var embedding in spkEmbs)
                embedding?.Dispose();
            throw;
        }

        using var voiceClone = new Qwen3VoiceClonePrompt
        {
            RefCode = refCodes,
            RefSpkEmbedding = spkEmbs,
            XVectorOnlyMode = xVectorModes,
            IclMode = iclModes
        };

        // Tokenize all texts
        var inputIdsFlat = new List<long[]>(B);
        var languages = new List<string>(B);
        var speakers = new List<string?>(B);
        var instructIds = new List<long[]?>(B);
        List<long[]?>? refIds = null;

        for (int i = 0; i < B; i++)
        {
            var opts = items[i];
            var inputText = PromptBuilder.BuildAssistantText(requests[i].Text);
            inputIdsFlat.Add(_bpeTokenizer.Encode(inputText));
            languages.Add(OptionChecks.Required(opts.Language));
            speakers.Add(opts.Speaker);
            instructIds.Add(BuildInstructIds(opts)?[0]);

            if (opts.Voice is { XVectorOnly: false, Text: { Length: > 0 } transcript })
            {
                refIds ??= new List<long[]?>(Enumerable.Repeat<long[]?>(null, B));
                var refPrompt = PromptBuilder.BuildRefText(transcript);
                refIds[i] = _bpeTokenizer.Encode(refPrompt);
            }
        }

        // Match the official defaults: voice clones use streaming text mode. The batch shares one
        // generation loop, so streaming mode applies if any item has a reference voice.
        bool batchNonStreaming = !hasRefs.Any(hasReference => hasReference);

        using var inputs = InputBuilder.BuildTalkerInputsNp(
            _config, _talker.Embeddings,
            inputIdsFlat, instructIds, refIds,
            voiceClone,
            languages, speakers,
            nonStreamingMode: batchNonStreaming);

        // The loop runs to the longest limit, and each item's codes are cut to its own below.
        var first = items[0];
        var firstSub = OptionChecks.Required(first.Subtalker);
        int eosId = _config.Talker.CodecEosTokenId;
        int maxTokens = maxNewTokens ?? items.Max(o => OptionChecks.Required(o.MaxNewTokens));
        var rowSampling = items.Select(item =>
        {
            var sub = OptionChecks.Required(item.Subtalker);
            return new TalkerSampling(
                OptionChecks.Required(item.DoSample), OptionChecks.Required(item.TopK), OptionChecks.Required(item.TopP), OptionChecks.Required(item.Temperature), OptionChecks.Required(item.RepetitionPenalty),
                OptionChecks.Required(sub.DoSample), OptionChecks.Required(sub.TopK), OptionChecks.Required(sub.TopP), OptionChecks.Required(sub.Temperature),
                item.Seed);
        }).ToArray();

        var genResult = _talker.GenerateCodes(
            inputs.InputsEmbeds, inputs.AttentionMask,
            inputs.TrailingTextHidden, inputs.TtsPadEmbed,
            maxTokens,
            OptionChecks.Required(first.DoSample), OptionChecks.Required(first.TopK), OptionChecks.Required(first.TopP), OptionChecks.Required(first.Temperature),
            OptionChecks.Required(first.RepetitionPenalty),
            eosId, _suppressTokens,
            OptionChecks.Required(firstSub.DoSample), OptionChecks.Required(firstSub.TopK), OptionChecks.Required(firstSub.TopP), OptionChecks.Required(firstSub.Temperature),
            seed: null, cancellationToken, rowSampling);

        voiceClone.Dispose();

        // Decode each batch element's codes to audio
        var results = new List<SpeechGenerationResult>(B);
        for (int i = 0; i < B; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var (codes, frames, groups) = genResult.Codes[i];
            var itemMax = OptionChecks.Required(items[i].MaxNewTokens);
            var frameLimit = maxNewTokens ?? itemMax;
            bool reachedLimit = frames >= frameLimit;
            if (reachedLimit)
                GenerationLimit.Warn("Qwen3-TTS", frameLimit);
            if (maxNewTokens is null && frames > itemMax)
            {
                frames = itemMax;
                codes = codes[..(frames * groups)];
            }

            var decodeInput = hasRefs[i]
                ? CombineCodes(refCodes[i], (codes, frames, groups))
                : (codes, frames, groups);

            var (wavs, srOut) = _tokenizer.Decode([decodeInput]);
            var outputWav = wavs[0];

            if (hasRefs[i])
            {
                int refSamples = refCodes[i].Frames * _tokenizer.DecodeUpsampleRate;
                outputWav = refSamples >= outputWav.Length
                    ? []
                    : outputWav.AsSpan(refSamples).ToArray();
            }

            results.Add(new SpeechGenerationResult(
                new AudioResult(outputWav, srOut) { ReachedLengthLimit = reachedLimit }, ToAudioCodes((codes, frames, groups))));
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

    internal (OrtValue spkEmb, (long[] Data, int Frames, int Groups) refCode, bool hasRef)
        ProcessReferenceAudio(float[] wav, int sampleRate, bool xVectorOnly)
    {
        var spkCfg = _config.SpeakerEncoder
            ?? throw new NotSupportedException("This model has no speaker encoder. Voice cloning requires a Base model.");
        var spkWav = sampleRate != spkCfg.SampleRate
            ? AudioResampler.Resample(wav, sampleRate, spkCfg.SampleRate)
            : wav;

        // Ownership transfers to the caller (stored in Qwen3VoiceClonePrompt, disposed after GenerateCodes).
        OrtValue spkEmb;
        if (_speakerTakesAudio)
        {
            spkEmb = ComputeCommunitySpeakerEmbedding(spkWav);
        }
        else
        {
            using var melOrt = ComputeMelOrt(spkWav);
            var output = RunSpeakerEncoder(melOrt);
            spkEmb = OrtTensor.CloneFloat(output, [1, 1, _speakerEmbedDim]);
        }

        if (xVectorOnly)
            return (spkEmb, default, false);

        try
        {
            var refCode = _tokenizer.Encode([wav], [sampleRate])[0];
            return (spkEmb, refCode, true);
        }
        catch
        {
            spkEmb.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Runs the onnx-community speaker encoder, which computes its mel spectrogram in the graph.
    /// </summary>
    /// <returns>A caller-owned [1, 1, D] speaker embedding.</returns>
    private OrtValue ComputeCommunitySpeakerEmbedding(float[] wav)
    {
        if (_speakerSession is null)
            throw new NotSupportedException(
                "This export has no speaker encoder. Voice cloning requires a Base model.");

        using var audio = OrtTensor.FromFloat(wav, [1, wav.Length]);
        var feeds = new Dictionary<string, OrtValue>(1) { ["audio"] = audio };
        using var results = _speakerSession.Run(_runOpts, feeds);
        var dimension = results[0].GetTensorDataAsSpan<float>().Length;
        return CommunityTensors.ToFloat(results[0], [1, 1, dimension]);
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

        if (_usesCommunityExport && opts.Voice is not null && type != "base")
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

    private List<long[]>? BuildInstructIds(Qwen3GenerationOptions opts) =>
        string.IsNullOrEmpty(opts.Instruct)
            ? null
            : [_bpeTokenizer.Encode(PromptBuilder.BuildInstructText(opts.Instruct))];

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
                _speakerCpuMem = new OrtMemoryInfo("Cpu", OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);
            }
            catch
            {
                _speakerIoBinding?.Dispose(); _speakerIoBinding = null;
                _speakerCpuMem?.Dispose(); _speakerCpuMem = null;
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
        _speakerCpuMem?.Dispose(); _speakerCpuMem = null;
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

    /// <summary>
    /// Builds the suppress-token array: [vocabSize-1024, vocabSize) minus eosId. Shared between
    /// Generate, GenerateStreaming, and GenerateBatch.
    /// </summary>
    private static int[] BuildSuppressTokens(int vocabSize, int eosId)
    {
        int rangeStart = vocabSize - 1024;
        var suppressToks = new int[1023];
        int count = 0;
        for (int i = rangeStart; i < vocabSize; i++)
            if (i != eosId) suppressToks[count++] = i;
        if (count < suppressToks.Length)
            suppressToks = suppressToks[..count];
        return suppressToks;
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
        _tokenizer?.Dispose();
        CleanupSpeakerHotPath();
        _speakerSession?.Dispose();
        _runOpts?.Dispose();
    }

    #endregion IDisposable
}