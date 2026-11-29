using NeuralCodecs.Core.Exceptions;
using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs OmniVoice text-to-speech through ONNX Runtime with voice cloning, voice design, automatic
/// voice selection, batching, and long-text chunking.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed class OmniVoiceTts : ITextToSpeech<OmniVoiceOptions>
{
    /// <summary>
    /// Sample rate of the generated audio, in Hz.
    /// </summary>
    public const int OutputSampleRate = HiggsAudioCodec.SampleRate;
    /// <summary>
    /// File name of the main model graph in the model directory.
    /// </summary>
    public const string CoreFileName = "omnivoice_core.onnx";

    private const int NumCodebooks = 8;
    private const int AudioVocabSize = 1025;
    private const int AudioMaskId = 1024;
    private const double TopKRatio = 0.1;
    private const float RmsTarget = 0.1f;
    private const string DefaultRefText = "Nice to meet you.";
    private const int DefaultRefTokens = 25;

    private static readonly string[] CoreInputs = ["input_ids", "audio_mask", "attention_mask"];
    private static readonly string[] CoreOutputs = ["logits"];

    private readonly InferenceSession _core;
    private readonly RunOptions _runOptions = new();
    private readonly HiggsAudioCodec _codec;
    private readonly OmniVoiceTextTokenizer _tokenizer;
    private readonly OmniVoiceLanguageMap _languages = OmniVoiceLanguageMap.LoadEmbedded();
    private readonly VoiceDesignResolver _voiceDesign = new();
    private readonly RuleDurationEstimator _durationEstimator = new();
    private readonly Func<float[], int, string>? _transcriber;
    private bool _disposed;

    /// <param name="modelDirectory">Export directory containing tokenizer.json and audio_tokenizer.</param>
    /// <param name="coreDirectory">Directory containing the bidirectional core. Defaults to "{modelDirectory}-Bidirectional".</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="transcriber">Optional speech recognizer for references with no transcript.</param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The model files are missing or cannot be loaded.</exception>
    public OmniVoiceTts(
        string modelDirectory,
        string? coreDirectory = null,
        OnnxRuntimeOptions? runtimeOptions = null,
        Func<float[], int, string>? transcriber = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelDirectory);
        var normalized = Path.TrimEndingDirectorySeparator(modelDirectory);
        var corePath = Path.Combine(coreDirectory ?? normalized + "-Bidirectional", CoreFileName);
        if (!File.Exists(corePath))
            throw new LoadException(
                "The OmniVoice bidirectional core is missing. Create it with " +
                "python_tools/conversion-scripts/export_omnivoice_core.py.", "OmniVoice", corePath);

        try
        {
            var options = OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
            {
                Device = DeviceConfiguration.CUDA(),
                OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
            });

            _core = OnnxSessionFactory.Create(corePath, options);
            try
            {
                ValidateCore(_core, corePath);
                _tokenizer = new OmniVoiceTextTokenizer(Path.Combine(normalized, "tokenizer.json"));
                _codec = new HiggsAudioCodec(Path.Combine(normalized, "audio_tokenizer"), options);
            }
            catch
            {
                _core.Dispose();
                _runOptions.Dispose();
                throw;
            }
            _transcriber = transcriber;
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("OmniVoice", modelDirectory, ex);
        }
    }

    /// <inheritdoc/>
    public int SampleRate => OutputSampleRate;
    /// <summary>
    /// Language ids that <see cref="OmniVoiceOptions.Language"/> accepts.
    /// </summary>
    public IReadOnlySet<string> SupportedLanguageIds => _languages.LanguageIds;
    /// <summary>
    /// Language names that <see cref="OmniVoiceOptions.Language"/> accepts.
    /// </summary>
    public IReadOnlyCollection<string> SupportedLanguageNames => _languages.LanguageNames;

    /// <summary>
    /// Synthesizes one utterance. Long text is split and cross-faded internally.
    /// </summary>
    public AudioResult Synthesize(string text, OmniVoiceOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        return new(GenerateRequest(SingleRequest(text, options), options, cancellationToken)[0], SampleRate);
    }

    /// <summary>
    /// Streams one result per sentence group. OmniVoice decodes whole utterances iteratively, so
    /// each group is generated separately with the same voice settings. As in the long-text path
    /// of <see cref="Generate"/>, <see cref="OmniVoiceOptions.Duration"/> sets one speech rate for
    /// the whole text, so the groups together last about that long. Without a
    /// <see cref="OmniVoiceOptions.VoiceClonePrompt"/>, the first group's speech is the voice
    /// reference for the later groups, so the voice stays the same.
    /// </summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, OmniVoiceOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        // Each group checks the options again. This reports them at the call.
        options?.Validate();
        var config = options ?? new OmniVoiceOptions();
        var chunks = TextChunker.ChunkText(text, StreamChunkCharacters);
        // One group keeps the exact duration. Several share the speech rate that gives it.
        var stream = new StreamVoice
        {
            Random = config.Seed is { } seed ? new Random(seed) : Random.Shared,
            Duration = chunks.Length == 1 ? options?.Duration : null,
            Speed = chunks.Length > 1 && options?.Duration is { } duration
                ? SpeedForDuration(text, options.VoiceClonePrompt, duration)
                : options?.Speed,
        };
        return TtsStreaming.PerChunk(
            chunks,
            (chunk, token) => GenerateStreamChunk(chunk, options, config, stream, token),
            SampleRate,
            cancellationToken);
    }

    // This size covers about one or two sentences and keeps the first chunk's latency low.
    private const int StreamChunkCharacters = 300;

    /// <summary>
    /// State shared by the groups of one stream. The groups run one after another.
    /// </summary>
    private sealed class StreamVoice
    {
        public required Random Random { get; init; }
        public double? Duration { get; init; }
        public double? Speed { get; init; }
        public (long[,] Codes, string Text)? Reference { get; set; }
    }

    /// <summary>
    /// The speech rate that makes <paramref name="text"/> last <paramref name="seconds"/>, computed
    /// as <see cref="Preprocess"/> does for a fixed duration.
    /// </summary>
    private double SpeedForDuration(string text, VoiceClonePrompt? prompt, double seconds)
    {
        var estimate = EstimateTargetTokens(text, prompt?.RefText, prompt?.RefAudioTokens.GetLength(1), 1.0);
        var target = Math.Max(1, (int)(seconds * HiggsAudioCodec.FrameRate));
        return estimate / (double)target;
    }

    private float[] GenerateStreamChunk(string chunk, OmniVoiceOptions? options, OmniVoiceGenerationConfig config, StreamVoice stream, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        config.Validate();
        var request = new OmniVoiceRequest
        {
            Texts = [chunk],
            Languages = [options?.Language],
            Instructs = [options?.Instruct],
            VoiceClonePrompts = options?.VoiceClonePrompt is { } prompt ? [prompt] : null,
            Durations = stream.Duration is { } duration ? [duration] : null,
            Speeds = stream.Speed is { } speed ? [speed] : null,
        };
        var task = Preprocess(request, config.PreprocessPrompt);

        // Later groups clone the first one, with its text as the transcript, as GenerateChunked
        // does. The output keeps the peak normalization of a request without a reference. The
        // first group was generated at the stream's speed, so its rate carries over unchanged.
        if (stream.Reference is { } reference)
        {
            task.RefAudioTokens[0] = reference.Codes;
            task.RefTexts[0] = reference.Text;
            task.TargetLens[0] = EstimateTargetTokens(chunk, reference.Text, reference.Codes.GetLength(1), 1.0);
            if (task.Speed is { } speeds)
                speeds[0] = 1.0;
        }

        var (audio, voices) = GenerateTask(task, config, stream.Random, cancellationToken);
        if (options?.VoiceClonePrompt is null && stream.Reference is null)
            stream.Reference = voices[0];
        return audio[0];
    }

    private static OmniVoiceRequest SingleRequest(string text, OmniVoiceOptions? options) => new()
    {
        Texts = [text],
        Languages = [options?.Language],
        Instructs = [options?.Instruct],
        VoiceClonePrompts = options?.VoiceClonePrompt is { } prompt ? [prompt] : null,
        Durations = options?.Duration is { } duration ? [duration] : null,
        Speeds = options?.Speed is { } speed ? [speed] : null,
    };

    /// <summary>
    /// Generates a batch and returns one 24 kHz waveform per input text.
    /// </summary>
    /// <param name="request">Texts and per-item voice settings.</param>
    /// <param name="config">Decoding settings. Null uses the defaults.</param>
    /// <param name="cancellationToken">
    /// Checked between decoding steps and chunks. A cancellation during a model run stops the run.
    /// </param>
    /// <exception cref="ArgumentException">
    /// <paramref name="config"/> is an <see cref="OmniVoiceOptions"/> that sets a voice or pacing
    /// value, which belongs in <paramref name="request"/>.
    /// </exception>
    public List<float[]> Generate(OmniVoiceRequest request, OmniVoiceGenerationConfig? config = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);
        RejectVoiceSettings(config, nameof(config));
        return GenerateRequest(request, config, cancellationToken);
    }

    /// <summary>
    /// The batch and per-call methods take the voice separately, so voice settings on an
    /// <see cref="OmniVoiceOptions"/> passed as the decoding config would be ignored.
    /// </summary>
    private static void RejectVoiceSettings(OmniVoiceGenerationConfig? config, string paramName)
    {
        if (config is OmniVoiceOptions
            { Language: not null } or OmniVoiceOptions { Instruct: not null } or OmniVoiceOptions { VoiceClonePrompt: not null }
            or OmniVoiceOptions { Duration: not null } or OmniVoiceOptions { Speed: not null })
        {
            throw new ArgumentException(
                "This method does not read Language, Instruct, VoiceClonePrompt, Duration or Speed from the decoding " +
                "config. Pass them in the request or arguments, or use Synthesize.", paramName);
        }
    }

    private List<float[]> GenerateRequest(OmniVoiceRequest request, OmniVoiceGenerationConfig? config, CancellationToken cancellationToken)
    {
        config ??= new OmniVoiceGenerationConfig();
        config.Validate();

        var random = config.Seed is { } seed ? new Random(seed) : Random.Shared;
        var task = Preprocess(request, config.PreprocessPrompt);
        return GenerateTask(task, config, random, cancellationToken).Audio;
    }

    /// <summary>
    /// Generates every item of a prepared task. Also returns, for each item, the codes and text of
    /// its first generated chunk (the whole item when it was not split), which a stream uses as the
    /// voice reference for its later groups.
    /// </summary>
    private (List<float[]> Audio, List<(long[,] Codes, string Text)> Voices) GenerateTask(
        GenerationTask task, OmniVoiceGenerationConfig config, Random random, CancellationToken cancellationToken)
    {
        var (shortIndices, longIndices) = task.GetIndices(config, HiggsAudioCodec.FrameRate);
        var single = new long[task.BatchSize][,];
        var chunked = new List<long[,]>[task.BatchSize];
        var voices = new (long[,] Codes, string Text)[task.BatchSize];

        if (shortIndices.Count > 0)
        {
            var results = GenerateIterative(task.Slice(shortIndices), config, random, cancellationToken);
            for (var i = 0; i < shortIndices.Count; i++)
            {
                single[shortIndices[i]] = results[i];
                voices[shortIndices[i]] = (results[i], task.Texts[shortIndices[i]]);
            }
        }

        if (longIndices.Count > 0)
        {
            var (results, texts) = GenerateChunked(task.Slice(longIndices), config, random, cancellationToken);
            for (var i = 0; i < longIndices.Count; i++)
            {
                chunked[longIndices[i]] = results[i];
                voices[longIndices[i]] = (results[i][0], texts[i][0]);
            }
        }

        var audio = new List<float[]>(task.BatchSize);
        for (var i = 0; i < task.BatchSize; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var waveform = chunked[i] is { } chunks
                ? OmniVoiceAudio.CrossFadeChunks(chunks.Select(_codec.DecodeArray).ToList(), OutputSampleRate)
                : _codec.DecodeArray(single[i]);
            audio.Add(PostProcess(waveform, task.RefRms[i], config));
        }
        return (audio, [.. voices]);
    }

    /// <summary>
    /// Runs iterative decoding for one text and returns codes shaped (codebooks, frames).
    /// </summary>
    /// <param name="text">Text to synthesize.</param>
    /// <param name="language">Language name or id. Null lets the model infer it.</param>
    /// <param name="voicePrompt">Voice to clone. Null picks a voice automatically.</param>
    /// <param name="config">Decoding settings. Null uses the defaults.</param>
    /// <param name="cancellationToken">
    /// Checked between decoding steps. A cancellation during a model run stops the run.
    /// </param>
    public long[,] DecodeTokens(
        string text,
        string? language = null,
        VoiceClonePrompt? voicePrompt = null,
        OmniVoiceGenerationConfig? config = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        RejectVoiceSettings(config, nameof(config));
        config ??= new OmniVoiceGenerationConfig();
        config.Validate();
        var random = config.Seed is { } seed ? new Random(seed) : Random.Shared;
        var task = Preprocess(new OmniVoiceRequest
        {
            Texts = [text],
            Languages = [language],
            VoiceClonePrompts = voicePrompt is null ? null : [voicePrompt],
        }, config.PreprocessPrompt);
        return GenerateIterative(task, config, random, cancellationToken)[0];
    }

    /// <summary>
    /// Creates a reusable clone prompt from a WAV file.
    /// </summary>
    public VoiceClonePrompt CreateVoiceClonePrompt(string wavPath, string? refText = null, bool preprocessPrompt = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return CreateVoiceClonePrompt(AudioFile.ReadWavMono(wavPath, OutputSampleRate), refText, preprocessPrompt);
    }

    /// <summary>
    /// Creates a reusable clone prompt from 24 kHz mono audio.
    /// </summary>
    public VoiceClonePrompt CreateVoiceClonePrompt(float[] waveform, string? refText = null, bool preprocessPrompt = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(waveform);
        if (waveform.Length == 0)
            throw new ArgumentException("Reference audio is empty.", nameof(waveform));

        var energy = 0.0;
        foreach (var sample in waveform)
            energy += sample * (double)sample;
        var refRms = (float)Math.Sqrt(energy / waveform.Length);

        var audio = waveform;
        if (refRms is > 0 and < RmsTarget)
        {
            var gain = RmsTarget / refRms;
            audio = [.. waveform.Select(sample => sample * gain)];
        }

        if (preprocessPrompt)
        {
            if (refText is null)
                audio = OmniVoiceAudio.TrimLongAudio(audio, OutputSampleRate);
            audio = OmniVoiceAudio.RemoveSilence(audio, OutputSampleRate, midSil: 200, leadSil: 100, trailSil: 200);
            if (audio.Length == 0)
                throw new InvalidOperationException(
                    "Reference audio is empty after silence removal. Try preprocessPrompt: false.");
        }

        var seconds = audio.Length / (double)OutputSampleRate;
        if (seconds > 20)
            Trace.TraceWarning(
                $"Reference audio is {seconds:F1}s long (>20s). This may slow generation, use more memory, " +
                "and reduce cloning quality. A 3-10s reference is recommended." +
                (refText is null
                    ? ""
                    : " It was not trimmed because a transcript was given and would no longer match. Trim the audio and its transcript together."));

        if (refText is null)
        {
            if (_transcriber is null)
                throw new InvalidOperationException(
                    "A reference transcript is required because no transcriber was supplied to OmniVoiceTts.");
            refText = _transcriber(audio, OutputSampleRate).Trim();
        }

        var clip = audio.Length % HiggsAudioCodec.HopLength;
        if (clip > 0)
            audio = audio[..^clip];
        if (audio.Length == 0)
            throw new InvalidOperationException("Reference audio is shorter than one codec frame.");

        var tokens = _codec.EncodeArray(audio);
        if (preprocessPrompt)
            refText = OmniVoiceText.AddPunctuation(refText);
        return new VoiceClonePrompt { RefAudioTokens = tokens, RefText = refText, RefRms = refRms };
    }

    /// <summary>
    /// Releases the model session, the audio codec and the run options.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _core.Dispose();
        _codec.Dispose();
        _runOptions.Dispose();
    }

    /// <summary>
    /// Returns how many codebook positions are unmasked at each decoding step.
    /// </summary>
    internal static int[] BuildSchedule(int totalMask, int numStep, double tShift)
    {
        var timesteps = GetTimeSteps(numStep, tShift);
        var schedule = new int[numStep];
        var remaining = totalMask;
        for (var step = 0; step < numStep; step++)
        {
            var count = step == numStep - 1
                ? remaining
                : Math.Min((int)Math.Ceiling(totalMask * ((double)timesteps[step + 1] - timesteps[step])), remaining);
            schedule[step] = count;
            remaining -= count;
        }
        return schedule;
    }

    private static float[] GetTimeSteps(int numStep, double tShift)
    {
        var count = numStep + 1;
        var step = 1f / numStep;
        var values = new float[count];
        var halfway = count / 2;
        for (var i = 0; i < halfway; i++)
            values[i] = step * i;
        for (var i = halfway; i < count; i++)
            values[i] = 1f - step * (count - i - 1);

        var shift = (float)tShift;
        var shiftMinusOne = (float)(tShift - 1.0);
        for (var i = 0; i < count; i++)
            values[i] = shift * values[i] / (1f + shiftMinusOne * values[i]);
        return values;
    }

    private static void ValidateCore(InferenceSession session, string path)
    {
        var inputs = session.InputMetadata;
        if (!HasTensor(inputs, "input_ids", typeof(long), 3, (1, NumCodebooks))
            || !HasTensor(inputs, "audio_mask", typeof(bool), 2)
            || !HasTensor(inputs, "attention_mask", typeof(bool), 4, (1, 1))
            || !HasTensor(session.OutputMetadata, "logits", typeof(float), 4, (1, NumCodebooks), (3, AudioVocabSize)))
        {
            throw new InvalidDataException(
                $"{path} is not a bidirectional OmniVoice core. It must take input_ids (int64, [batch, {NumCodebooks}, seq]), " +
                "audio_mask (bool, [batch, seq]) and attention_mask (bool, [batch, 1, seq, seq]), " +
                $"and return logits (float, [batch, {NumCodebooks}, seq, {AudioVocabSize}]).");
        }
    }

    /// <summary>
    /// Whether <paramref name="name"/> is a tensor of this element type and rank whose listed axes
    /// have the given size or are dynamic.
    /// </summary>
    private static bool HasTensor(IReadOnlyDictionary<string, NodeMetadata> metadata, string name, Type elementType, int rank,
        params (int Axis, int Size)[] fixedAxes)
    {
        if (!metadata.TryGetValue(name, out var node) || !node.IsTensor || node.ElementType != elementType || node.Dimensions.Length != rank)
            return false;
        foreach (var (axis, size) in fixedAxes)
        {
            if (node.Dimensions[axis] >= 0 && node.Dimensions[axis] != size)
                return false;
        }
        return true;
    }

    private GenerationTask Preprocess(OmniVoiceRequest request, bool preprocessPrompt)
    {
        var texts = request.Texts?.ToList() ?? throw new ArgumentException("Texts is required.", nameof(request));
        if (texts.Count == 0 || texts.Any(string.IsNullOrWhiteSpace))
            throw new ArgumentException("Every text must contain characters.", nameof(request));

        var batch = texts.Count;
        var languages = Expand(request.Languages, batch).Select(_languages.Resolve).ToList();
        var instructs = Expand(request.Instructs, batch);
        for (var i = 0; i < batch; i++)
        {
            if (instructs[i] is not null)
                instructs[i] = _voiceDesign.Resolve(instructs[i], OmniVoiceText.ContainsChinese(texts[i]));
        }

        var prompts = ResolvePrompts(request, batch, preprocessPrompt);
        var refTexts = prompts.Select(prompt => prompt?.RefText).ToList();
        var refTokens = prompts.Select(prompt => prompt?.RefAudioTokens).ToList();
        var refRms = prompts.Select(prompt => prompt?.RefRms).ToList();

        var userSpeed = request.Speeds is null ? null : Expand(request.Speeds, batch);
        var durations = request.Durations is null ? null : Expand(request.Durations, batch);
        foreach (var speed in userSpeed ?? [])
        {
            if (speed is { } value)
                OptionChecks.Positive(value, nameof(OmniVoiceRequest.Speeds));
        }
        foreach (var duration in durations ?? [])
        {
            if (duration is { } value)
                OptionChecks.Positive(value, nameof(OmniVoiceRequest.Durations));
        }
        var targetLens = new List<int>(batch);
        for (var i = 0; i < batch; i++)
        {
            var itemSpeed = durations?[i] is not null ? 1.0 : userSpeed?[i] ?? 1.0;
            targetLens.Add(EstimateTargetTokens(texts[i], refTexts[i], refTokens[i]?.GetLength(1), itemSpeed));
        }

        List<double>? speeds = null;
        if (durations is not null)
        {
            speeds = new List<double>(batch);
            for (var i = 0; i < batch; i++)
            {
                if (durations[i] is { } seconds)
                {
                    var target = Math.Max(1, (int)(seconds * HiggsAudioCodec.FrameRate));
                    speeds.Add(targetLens[i] / (double)target);
                    targetLens[i] = target;
                }
                else
                {
                    speeds.Add(userSpeed?[i] ?? 1.0);
                }
            }
        }
        else if (userSpeed is not null)
        {
            speeds = [.. userSpeed.Select(speed => speed ?? 1.0)];
        }

        return new GenerationTask
        {
            BatchSize = batch,
            Texts = texts,
            TargetLens = targetLens,
            Langs = languages,
            Instructs = instructs,
            RefTexts = refTexts,
            RefAudioTokens = refTokens,
            RefRms = refRms,
            Speed = speeds,
        };
    }

    private List<VoiceClonePrompt?> ResolvePrompts(OmniVoiceRequest request, int batch, bool preprocessPrompt)
    {
        if (request.VoiceClonePrompts is { } prompts)
        {
            if (request.RefAudioPaths is not null)
                Trace.TraceWarning("Both VoiceClonePrompts and RefAudioPaths were provided. RefAudioPaths is ignored.");
            return Expand<VoiceClonePrompt?>(prompts, batch);
        }

        if (request.RefAudioPaths is not { } paths)
            return [.. Enumerable.Repeat<VoiceClonePrompt?>(null, batch)];

        var refTexts = request.RefTexts ?? [null];
        if (refTexts.Count != 1 && refTexts.Count != paths.Count)
            throw new ArgumentException("RefTexts must contain one value or one value per reference path.", nameof(request));

        var created = new List<VoiceClonePrompt>(paths.Count);
        for (var i = 0; i < paths.Count; i++)
            created.Add(CreateVoiceClonePrompt(paths[i], refTexts[refTexts.Count == 1 ? 0 : i], preprocessPrompt));
        return Expand<VoiceClonePrompt?>(created, batch);
    }

    private static List<T> Expand<T>(IReadOnlyList<T>? values, int batch)
    {
        if (values is null)
            return [.. Enumerable.Repeat(default(T)!, batch)];
        if (values.Count == 1)
            return [.. Enumerable.Repeat(values[0], batch)];
        if (values.Count != batch)
            throw new ArgumentException($"Expected one value or {batch} values, but got {values.Count}.");
        return [.. values];
    }

    private int EstimateTargetTokens(string text, string? refText, int? refTokens, double speed)
    {
        var effectiveText = refText;
        var effectiveTokens = refTokens ?? 0;
        if (refTokens is null || string.IsNullOrEmpty(refText))
        {
            effectiveText = DefaultRefText;
            effectiveTokens = DefaultRefTokens;
        }

        var estimate = _durationEstimator.EstimateDuration(text, effectiveText!, effectiveTokens);
        if (speed > 0 && speed != 1.0)
            estimate /= speed;
        return Math.Max(1, (int)estimate);
    }

    private (long[] InputIds, bool[] AudioMask, int Length) PrepareInputs(
        string text, int targetTokens, string? refText, long[,]? refTokens, string? language, string? instruct, bool denoise)
    {
        var style = denoise && refTokens is not null ? "<|denoise|>" : "";
        style += $"<|lang_start|>{(string.IsNullOrEmpty(language) ? "None" : language)}<|lang_end|>";
        style += $"<|instruct_start|>{(string.IsNullOrEmpty(instruct) ? "None" : instruct)}<|instruct_end|>";
        var styleIds = _tokenizer.Encode(style);

        var wrapped = $"<|text_start|>{OmniVoiceText.CombineText(text, refText)}<|text_end|>";
        var textIds = OmniVoiceText.TokenizeWithNonverbalTags(wrapped, _tokenizer);

        var refLength = refTokens?.GetLength(1) ?? 0;
        var prefix = styleIds.Length + textIds.Length;
        var length = prefix + refLength + targetTokens;
        var inputIds = new long[NumCodebooks * length];
        var audioMask = new bool[length];

        for (var c = 0; c < NumCodebooks; c++)
        {
            var row = c * length;
            Array.Copy(styleIds, 0, inputIds, row, styleIds.Length);
            Array.Copy(textIds, 0, inputIds, row + styleIds.Length, textIds.Length);
            for (var t = 0; t < refLength; t++)
                inputIds[row + prefix + t] = refTokens![c, t];
            Array.Fill(inputIds, AudioMaskId, row + prefix + refLength, targetTokens);
        }

        Array.Fill(audioMask, true, prefix, refLength + targetTokens);
        return (inputIds, audioMask, length);
    }

    private List<long[,]> GenerateIterative(GenerationTask task, OmniVoiceGenerationConfig config, Random random, CancellationToken cancellationToken)
    {
        var batch = task.BatchSize;
        var inputs = Enumerable.Range(0, batch)
            .Select(i => PrepareInputs(task.Texts[i], task.TargetLens[i], task.RefTexts[i], task.RefAudioTokens[i],
                task.Langs[i], task.Instructs[i], config.Denoise))
            .ToArray();

        var maxLength = inputs.Max(input => input.Length);
        var rows = 2 * batch;
        var batchIds = new long[rows * NumCodebooks * maxLength];
        var batchAudioMask = new bool[rows * maxLength];
        var batchAttention = new bool[rows * maxLength * maxLength];
        Array.Fill(batchIds, AudioMaskId);

        for (var i = 0; i < batch; i++)
        {
            var (ids, mask, conditionLength) = inputs[i];
            var targetLength = task.TargetLens[i];
            var offset = conditionLength - targetLength;
            var unconditional = batch + i;
            for (var c = 0; c < NumCodebooks; c++)
            {
                Array.Copy(ids, c * conditionLength, batchIds, (i * NumCodebooks + c) * maxLength, conditionLength);
                Array.Copy(ids, c * conditionLength + offset, batchIds, (unconditional * NumCodebooks + c) * maxLength, targetLength);
            }

            Array.Copy(mask, 0, batchAudioMask, i * maxLength, conditionLength);
            Array.Copy(mask, offset, batchAudioMask, unconditional * maxLength, targetLength);
            FillBlock(batchAttention, i, maxLength, conditionLength);
            FillBlock(batchAttention, unconditional, maxLength, targetLength);
            for (var d = targetLength; d < maxLength; d++)
                batchAttention[(unconditional * maxLength + d) * maxLength + d] = true;
        }

        // Scratch buffers are allocated once and reused by every step.
        var tokens = new long[batch][];
        var schedules = new int[batch][];
        var predicted = new int[batch][];
        var scores = new float[batch][];
        var chosen = new int[batch][];
        for (var i = 0; i < batch; i++)
        {
            tokens[i] = new long[NumCodebooks * task.TargetLens[i]];
            Array.Fill(tokens[i], AudioMaskId);
            schedules[i] = BuildSchedule(tokens[i].Length, config.NumStep, config.TShift);
            predicted[i] = new int[tokens[i].Length];
            scores[i] = new float[tokens[i].Length];
            chosen[i] = new int[tokens[i].Length];
        }

        var logits = new float[(long)rows * NumCodebooks * maxLength * AudioVocabSize];
        using var idsValue = OrtValue.CreateTensorValueFromMemory(batchIds, [rows, NumCodebooks, maxLength]);
        using var audioValue = OrtValue.CreateTensorValueFromMemory(batchAudioMask, [rows, maxLength]);
        using var attentionValue = OrtValue.CreateTensorValueFromMemory(batchAttention, [rows, 1, maxLength, maxLength]);
        using var logitsValue = OrtValue.CreateTensorValueFromMemory(logits, [rows, NumCodebooks, maxLength, AudioVocabSize]);
        OrtValue[] coreValues = [idsValue, audioValue, attentionValue];
        OrtValue[] coreOutputs = [logitsValue];

        var selector = new TopSelector();
        var sampling = config.ClassTemperature > 0 ? new ClassSampling() : null;
        using var threadBuffers = new ThreadLocal<PredictionBuffers>(() => new PredictionBuffers());
        var items = Enumerable.Range(0, batch)
            .Select(i => new PredictionItem(i, batch + i, inputs[i].Length - task.TargetLens[i], task.TargetLens[i]))
            .ToArray();

        // A cancellation during a run sets the terminate flag, so ORT stops between nodes.
        _runOptions.Terminate = false;
        using var registration = cancellationToken.Register(static state => ((RunOptions)state!).Terminate = true, _runOptions);

        for (var step = 0; step < config.NumStep; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            RunCore(coreValues, coreOutputs, cancellationToken);

            if (sampling is null)
                PredictGreedy(logits, [.. items.Where(item => schedules[item.Index][step] > 0)], maxLength, config.GuidanceScale,
                    threadBuffers, predicted, scores);

            for (var i = 0; i < batch; i++)
            {
                var count = schedules[i][step];
                if (count <= 0)
                    continue;

                var targetLength = task.TargetLens[i];
                var offset = items[i].Offset;
                if (sampling is not null)
                    PredictSampled(logits, items[i], maxLength, config, random, sampling, predicted[i], scores[i]);

                var itemScores = scores[i];
                for (var c = 0; c < NumCodebooks; c++)
                {
                    var penalty = c * config.LayerPenaltyFactor;
                    for (var t = 0; t < targetLength; t++)
                    {
                        var index = c * targetLength + t;
                        var score = itemScores[index] - penalty;
                        if (config.PositionTemperature > 0)
                            score = score / config.PositionTemperature + GumbelNoise(random);
                        itemScores[index] = tokens[i][index] != AudioMaskId ? float.NegativeInfinity : score;
                    }
                }

                var selected = selector.Select(itemScores, count, chosen[i]);
                for (var k = 0; k < selected; k++)
                {
                    var index = chosen[i][k];
                    var c = index / targetLength;
                    var t = index % targetLength;
                    var token = predicted[i][index];
                    tokens[i][index] = token;
                    batchIds[(i * NumCodebooks + c) * maxLength + offset + t] = token;
                    batchIds[((batch + i) * NumCodebooks + c) * maxLength + t] = token;
                }
            }
        }

        var results = new List<long[,]>(batch);
        for (var i = 0; i < batch; i++)
        {
            var targetLength = task.TargetLens[i];
            var result = new long[NumCodebooks, targetLength];
            Buffer.BlockCopy(tokens[i], 0, result, 0, tokens[i].Length * sizeof(long));
            results.Add(result);
        }
        return results;
    }

    private static void FillBlock(bool[] attention, int row, int maxLength, int blockLength)
    {
        for (var q = 0; q < blockLength; q++)
            Array.Fill(attention, true, (row * maxLength + q) * maxLength, blockLength);
    }

    private void RunCore(OrtValue[] inputs, OrtValue[] outputs, CancellationToken cancellationToken)
    {
        try
        {
            _core.Run(_runOptions, CoreInputs, inputs, CoreOutputs, outputs);
        }
        catch (OnnxRuntimeException ex) when (cancellationToken.IsCancellationRequested)
        {
            throw new OperationCanceledException("OmniVoice generation was canceled.", ex, cancellationToken);
        }
    }

    /// <summary>
    /// One batch item's rows and target span in the core's logits.
    /// </summary>
    private readonly record struct PredictionItem(int Index, int UnconditionalRow, int Offset, int TargetLength)
    {
        public int Positions => NumCodebooks * TargetLength;
    }

    /// <summary>
    /// Predicts the most likely token at every position of the active items. Greedy prediction
    /// draws no random numbers, so all positions of all items run in one parallel loop.
    /// </summary>
    private static void PredictGreedy(
        float[] logits,
        PredictionItem[] active,
        int maxLength,
        float guidanceScale,
        ThreadLocal<PredictionBuffers> threadBuffers,
        int[][] predicted,
        float[][] scores)
    {
        if (active.Length == 0)
            return;

        var starts = new int[active.Length];
        var total = 0;
        for (var j = 0; j < active.Length; j++)
        {
            starts[j] = total;
            total += active[j].Positions;
        }

        Parallel.For(0, total, flat =>
        {
            var j = Array.BinarySearch(starts, flat);
            if (j < 0)
                j = ~j - 1;
            var item = active[j];
            var index = flat - starts[j];
            var buffers = threadBuffers.Value!;
            var best = ComputeLogProbs(logits, item.Index, item.UnconditionalRow, item.Offset, item.TargetLength, maxLength,
                guidanceScale, index, buffers);
            scores[item.Index][index] = buffers.LogProbs[best];
            predicted[item.Index][index] = best;
        });
    }

    /// <summary>
    /// Samples a token at every position of one item. Class sampling draws random numbers in
    /// position order to stay reproducible, so it runs sequentially.
    /// </summary>
    private static void PredictSampled(
        float[] logits,
        PredictionItem item,
        int maxLength,
        OmniVoiceGenerationConfig config,
        Random random,
        ClassSampling sampling,
        int[] predicted,
        float[] scores)
    {
        for (var index = 0; index < item.Positions; index++)
        {
            var best = ComputeLogProbs(logits, item.Index, item.UnconditionalRow, item.Offset, item.TargetLength, maxLength,
                config.GuidanceScale, index, sampling.Buffers);
            scores[index] = sampling.Buffers.LogProbs[best];
            predicted[index] = SampleClass(sampling.Buffers.LogProbs, config.ClassTemperature, random, sampling);
        }
    }

    private static int ComputeLogProbs(
        ReadOnlySpan<float> logits,
        int conditionalRow,
        int unconditionalRow,
        int offset,
        int targetLength,
        int maxLength,
        float guidanceScale,
        int index,
        PredictionBuffers buffers)
    {
        var c = index / targetLength;
        var t = index % targetLength;
        var conditional = buffers.Conditional.AsSpan();
        var logProbs = buffers.LogProbs.AsSpan();

        var conditionalStart = (((long)conditionalRow * NumCodebooks + c) * maxLength + offset + t) * AudioVocabSize;
        LogSoftmax(logits.Slice((int)conditionalStart, AudioVocabSize), conditional);

        if (guidanceScale != 0)
        {
            var unconditional = buffers.Unconditional.AsSpan();
            var unconditionalStart = (((long)unconditionalRow * NumCodebooks + c) * maxLength + t) * AudioVocabSize;
            LogSoftmax(logits.Slice((int)unconditionalStart, AudioVocabSize), unconditional);
            for (var v = 0; v < AudioVocabSize; v++)
                logProbs[v] = conditional[v] + guidanceScale * (conditional[v] - unconditional[v]);
            LogSoftmax(logProbs, logProbs);
        }
        else
        {
            conditional.CopyTo(logProbs);
        }

        logProbs[AudioMaskId] = float.NegativeInfinity;
        return ArgMax(logProbs);
    }

    private sealed class PredictionBuffers
    {
        public readonly float[] Conditional = new float[AudioVocabSize];
        public readonly float[] Unconditional = new float[AudioVocabSize];
        public readonly float[] LogProbs = new float[AudioVocabSize];
    }

    /// <summary>
    /// Buffers for class sampling, reused across positions and steps.
    /// </summary>
    private sealed class ClassSampling
    {
        public readonly PredictionBuffers Buffers = new();
        public readonly TopSelector Selector = new();
        public readonly int[] Order = new int[ClassTopCount];
    }

    private static readonly int ClassTopCount = (int)Math.Ceiling(TopKRatio * AudioVocabSize);

    /// <summary>
    /// Adds Gumbel noise to the top 10% of tokens, in descending order of log probability with ties
    /// to the lower id, and returns the token with the highest noisy score.
    /// </summary>
    private static int SampleClass(ReadOnlySpan<float> logProbs, float temperature, Random random, ClassSampling sampling)
    {
        var order = sampling.Order;
        var count = sampling.Selector.Select(logProbs, ClassTopCount, order);

        var bestIndex = order[0];
        var bestValue = float.NegativeInfinity;
        for (var i = 0; i < count; i++)
        {
            var candidate = logProbs[order[i]] / temperature + GumbelNoise(random);
            if (candidate > bestValue)
                (bestValue, bestIndex) = (candidate, order[i]);
        }
        return bestIndex;
    }

    /// <summary>
    /// Finds the indices of the largest values with a bounded heap, in O(n log k) instead of a full
    /// sort. The result is the same as the first k of a descending sort that breaks ties by the
    /// lower index.
    /// </summary>
    private sealed class TopSelector
    {
        // Orders the worst candidate first: a lower value, or an equal value at a higher index.
        private static readonly IComparer<(float Value, int Index)> WorstFirst =
            Comparer<(float Value, int Index)>.Create(static (a, b) =>
            {
                var comparison = a.Value.CompareTo(b.Value);
                return comparison != 0 ? comparison : b.Index.CompareTo(a.Index);
            });

        private readonly PriorityQueue<int, (float Value, int Index)> _heap = new(WorstFirst);

        /// <summary>
        /// Writes the indices of the <paramref name="count"/> largest values to
        /// <paramref name="result"/>, largest first, and returns how many were written.
        /// </summary>
        public int Select(ReadOnlySpan<float> values, int count, Span<int> result)
        {
            count = Math.Min(count, values.Length);
            if (count <= 0)
                return 0;

            _heap.Clear();
            for (var i = 0; i < values.Length; i++)
            {
                var key = (values[i], i);
                if (_heap.Count < count)
                    _heap.Enqueue(i, key);
                else if (_heap.TryPeek(out _, out var worst) && WorstFirst.Compare(key, worst) > 0)
                    _heap.DequeueEnqueue(i, key);
            }

            for (var k = count - 1; k >= 0; k--)
                result[k] = _heap.Dequeue();
            return count;
        }
    }

    private static float GumbelNoise(Random random)
    {
        var uniform = random.NextSingle();
        return -MathF.Log(-MathF.Log(uniform + 1e-10f) + 1e-10f);
    }

    private static void LogSoftmax(ReadOnlySpan<float> input, Span<float> output)
    {
        var max = float.NegativeInfinity;
        foreach (var value in input)
            max = MathF.Max(max, value);

        var sum = 0f;
        foreach (var value in input)
            sum += MathF.Exp(value - max);
        var logSum = max + MathF.Log(sum);
        for (var i = 0; i < input.Length; i++)
            output[i] = input[i] - logSum;
    }

    private static int ArgMax(ReadOnlySpan<float> values)
    {
        var best = 0;
        for (var i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best])
                best = i;
        }
        return best;
    }

    /// <summary>
    /// Splits each item's text into chunks and generates them in turn. Returns the codes and the
    /// text of every chunk per item.
    /// </summary>
    private (List<List<long[,]>> Codes, List<List<string>> Texts) GenerateChunked(
        GenerationTask task, OmniVoiceGenerationConfig config, Random random, CancellationToken cancellationToken)
    {
        var batch = task.BatchSize;
        var allChunks = new List<List<string>>(batch);
        for (var i = 0; i < batch; i++)
        {
            var tokensPerCharacter = task.TargetLens[i] / (double)OmniVoiceText.CodePointLength(task.Texts[i]);
            var chunkLength = (int)(config.AudioChunkDuration * HiggsAudioCodec.FrameRate / tokensPerCharacter);
            allChunks.Add(OmniVoiceText.ChunkTextPunctuation(task.Texts[i], chunkLength, minChunkLength: 3));
        }

        var referenced = task.RefAudioTokens.Count(tokens => tokens is not null);
        if (referenced != 0 && referenced != batch)
            throw new InvalidOperationException(
                "Chunked inference requires all items to either have or not have reference audio.");

        var results = Enumerable.Range(0, batch).Select(_ => new List<long[,]>()).ToList();
        var maxChunks = allChunks.Max(chunks => chunks.Count);

        // A chunk that clones the item's own first chunk gets the speech rate from that chunk, which
        // was generated at the item's speed, so the speed is not applied again. Upstream applies it
        // again, which made Speed 1.5 about 2.25 and shortened a fixed Duration.
        void RunBatch(List<int> indices, List<string> texts, List<long[,]?> refAudio, List<string?> refTexts, bool referenceIsGenerated = false)
        {
            var targetLens = indices
                .Select((item, j) => EstimateTargetTokens(texts[j], refTexts[j], refAudio[j]?.GetLength(1),
                    referenceIsGenerated ? 1.0 : task.Speed?[item] ?? 1.0))
                .ToList();
            var subTask = new GenerationTask
            {
                BatchSize = indices.Count,
                Texts = texts,
                TargetLens = targetLens,
                Langs = [.. indices.Select(i => task.Langs[i])],
                Instructs = [.. indices.Select(i => task.Instructs[i])],
                RefTexts = refTexts,
                RefAudioTokens = refAudio,
                RefRms = [.. indices.Select(i => task.RefRms[i])],
                Speed = task.Speed is null ? null : [.. indices.Select(i => task.Speed[i])],
            };

            var generated = GenerateIterative(subTask, config, random, cancellationToken);
            for (var j = 0; j < indices.Count; j++)
                results[indices[j]].Add(generated[j]);
        }

        if (referenced == batch)
        {
            for (var chunk = 0; chunk < maxChunks; chunk++)
            {
                var indices = Enumerable.Range(0, batch).Where(i => chunk < allChunks[i].Count).ToList();
                if (indices.Count > 0)
                    RunBatch(indices, [.. indices.Select(i => allChunks[i][chunk])],
                        [.. indices.Select(i => task.RefAudioTokens[i])],
                        [.. indices.Select(i => task.RefTexts[i])]);
            }
            return (results, allChunks);
        }

        var first = Enumerable.Range(0, batch).Where(i => allChunks[i].Count > 0).ToList();
        RunBatch(first, [.. first.Select(i => allChunks[i][0])],
            [.. first.Select(_ => (long[,]?)null)],
            [.. first.Select(_ => (string?)null)]);

        for (var chunk = 1; chunk < maxChunks; chunk++)
        {
            var indices = Enumerable.Range(0, batch).Where(i => chunk < allChunks[i].Count).ToList();
            if (indices.Count > 0)
                RunBatch(indices, [.. indices.Select(i => allChunks[i][chunk])],
                    [.. indices.Select(i => (long[,]?)results[i][0])],
                    [.. indices.Select(i => (string?)allChunks[i][0])],
                    referenceIsGenerated: true);
        }
        return (results, allChunks);
    }

    private static float[] PostProcess(float[] audio, float? refRms, OmniVoiceGenerationConfig config)
    {
        if (config.PostprocessOutput)
            audio = OmniVoiceAudio.RemoveSilence(audio, OutputSampleRate, midSil: 500, leadSil: 100, trailSil: 100);

        if (refRms is { } rms)
        {
            if (rms < RmsTarget)
            {
                var gain = rms / RmsTarget;
                audio = [.. audio.Select(sample => sample * gain)];
            }
        }
        else if (audio.Length > 0)
        {
            var peak = audio.Max(MathF.Abs);
            if (peak > 1e-6f)
            {
                var gain = 0.5f / peak;
                audio = [.. audio.Select(sample => sample * gain)];
            }
        }

        return OmniVoiceAudio.FadeAndPad(audio, config.PadDuration, config.FadeDuration, OutputSampleRate);
    }
}