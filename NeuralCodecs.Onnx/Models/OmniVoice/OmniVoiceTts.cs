using NeuralCodecs.Core.Exceptions;
using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Core.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Diagnostics;
using System.Numerics.Tensors;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs OmniVoice text-to-speech through ONNX Runtime with voice cloning, voice design, automatic
/// voice selection, batching, and long-text chunking.
/// </summary>
/// <remarks>
/// Safe for concurrent use. Calls share the inference sessions but keep their own inputs, buffers,
/// run options and random number generator. <see cref="Dispose"/> waits for running calls. Calls
/// that start after it throw <see cref="ObjectDisposedException"/>.
/// </remarks>
public sealed class OmniVoiceTts : ITextToSpeech<OmniVoiceGenerationOptions>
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
    private readonly HiggsAudioCodec _codec;
    private readonly OmniVoiceTextTokenizer _tokenizer;
    private readonly OmniVoiceLanguageMap _languages = OmniVoiceLanguageMap.LoadEmbedded();
    private readonly VoiceDesignResolver _voiceDesign = new();
    private readonly RuleDurationEstimator _durationEstimator = new();
    private readonly Func<float[], int, string>? _transcriber;
    private readonly LifetimeGuard _lifetime = new(typeof(OmniVoiceTts));

    /// <summary>Loads OmniVoice from its export and core directories.</summary>
    /// <param name="modelDirectory">Export directory containing tokenizer.json and audio_tokenizer. It can also hold the bidirectional core.</param>
    /// <param name="coreDirectory">Directory containing the bidirectional core. Defaults to <paramref name="modelDirectory"/> when it
    /// contains the core, otherwise to "{modelDirectory}-Bidirectional".</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.</param>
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
        coreDirectory ??= File.Exists(Path.Combine(normalized, CoreFileName)) ? normalized : normalized + "-Bidirectional";
        var corePath = Path.Combine(coreDirectory, CoreFileName);
        if (!File.Exists(corePath))
        {
            throw new LoadException(
                "The OmniVoice bidirectional core is missing. Create it with " +
                "OmniVoice/export_omnivoice_core.py in https://github.com/DillionLowry/OnnxTools.", "OmniVoice", corePath);
        }

        try
        {
            var options = OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
            {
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
    /// Language ids that <see cref="OmniVoiceGenerationOptions.Language"/> accepts.
    /// </summary>
    public IReadOnlySet<string> SupportedLanguageIds => _languages.LanguageIds;
    /// <summary>
    /// Language names that <see cref="OmniVoiceGenerationOptions.Language"/> accepts.
    /// </summary>
    public IReadOnlyCollection<string> SupportedLanguageNames => _languages.LanguageNames;

    /// <summary>
    /// Default generation settings of this model. Unset values in the options passed to a
    /// generation method are taken from here.
    /// </summary>
    public OmniVoiceGenerationOptions DefaultOptions => OmniVoiceGenerationOptions.ModelDefaults;

    private OmniVoiceGenerationOptions Resolve(OmniVoiceGenerationOptions? options)
    {
        var merged = (options ?? new()).WithDefaults(DefaultOptions);
        merged.Validate();
        return merged;
    }

    private static Random CreateRandom(OmniVoiceGenerationOptions options) =>
        options.Seed is { } seed ? new Random(seed) : Random.Shared;

    /// <summary>
    /// Generates one utterance. Long text is split and cross-faded internally.
    /// </summary>
    /// <exception cref="ArgumentException">The text is empty, or the voice design instruction is invalid.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    public AudioResult Generate(string text, OmniVoiceGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Resolve(options);
        var task = Preprocess([new OmniVoiceRequest(text)], merged);
        return new(GenerateTask(task, merged, CreateRandom(merged), cancellationToken).Audio[0], SampleRate);
    }

    /// <summary>
    /// Streams one result per sentence group. OmniVoice decodes whole utterances iteratively, so
    /// each group is generated separately with the same voice settings. As in the long-text path of
    /// <see cref="Generate"/>, <see cref="OmniVoiceGenerationOptions.Duration"/> sets one speech rate
    /// for the whole text, so the groups together last about that long. Without a
    /// <see cref="OmniVoiceGenerationOptions.Voice"/>, the first group's speech is the voice reference
    /// for the later groups, which keeps the voice consistent.
    /// </summary>
    /// <exception cref="ArgumentException">The text is empty, or the voice design instruction is invalid.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(string text, OmniVoiceGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = Resolve(options);
        // Each group resolves the instruction for its own language. Whether it is valid does not
        // depend on the language, so this call reports an invalid one.
        _ = _voiceDesign.Resolve(merged.Instruct, OmniVoiceText.ContainsChinese(text));
        var chunks = TextChunker.ChunkText(text, StreamChunkCharacters);
        // One group keeps the exact duration. Several share the speech rate that gives it.
        var stream = new StreamVoice
        {
            Random = CreateRandom(merged),
            Duration = chunks.Length == 1 ? merged.Duration : null,
            Speed = chunks.Length > 1 && merged.Duration is { } duration
                ? SpeedForDuration(text, merged.Voice, duration)
                : merged.Speed,
        };
        return TtsStreaming.PerChunk(
            chunks,
            (chunk, token) => GenerateStreamChunk(chunk, merged, stream, token),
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
    private double SpeedForDuration(string text, OmniVoiceClonePrompt? prompt, double seconds)
    {
        var estimate = EstimateTargetTokens(text, prompt?.RefText, prompt?.RefAudioTokens.GetLength(1), 1.0);
        var target = Math.Max(1, (int)(seconds * HiggsAudioCodec.FrameRate));
        return estimate / (double)target;
    }

    private float[] GenerateStreamChunk(string chunk, OmniVoiceGenerationOptions options, StreamVoice stream, CancellationToken cancellationToken)
    {
        using var lifetime = _lifetime.Enter();
        var request = new OmniVoiceRequest(chunk) { Duration = stream.Duration, Speed = stream.Speed };
        var task = Preprocess([request], options with { Duration = null, Speed = null });

        // Later groups clone the first one, with its text as the transcript, as GenerateChunked
        // does. The output keeps the peak normalization of a request without a reference. The
        // first group already used the stream's speed, so its rate carries over unchanged.
        if (stream.Reference is { } reference)
        {
            task.RefAudioTokens[0] = reference.Codes;
            task.RefTexts[0] = reference.Text;
            task.TargetLens[0] = EstimateTargetTokens(chunk, reference.Text, reference.Codes.GetLength(1), 1.0);
            if (task.Speed is { } speeds)
                speeds[0] = 1.0;
        }

        var (audio, voices) = GenerateTask(task, options, stream.Random, cancellationToken);
        if (options.Voice is null && stream.Reference is null)
            stream.Reference = voices[0];
        return audio[0];
    }

    /// <summary>
    /// Generates a batch and returns one 24 kHz result per request. The requests share the
    /// decoding settings of <paramref name="options"/>, and each request's voice and pacing
    /// override the ones in <paramref name="options"/>.
    /// </summary>
    /// <param name="requests">Texts and per-item voice settings.</param>
    /// <param name="options">Shared settings. Null uses the defaults.</param>
    /// <param name="cancellationToken">
    /// Checked between decoding steps and chunks. A cancellation during a model run stops the run.
    /// </param>
    /// <exception cref="ArgumentException">There are no requests, a text is empty, or a voice design instruction is invalid.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option, duration or speed is out of range.</exception>
    public IReadOnlyList<AudioResult> GenerateBatch(
        IReadOnlyList<OmniVoiceRequest> requests, OmniVoiceGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(requests);
        var merged = Resolve(options);
        var task = Preprocess(requests, merged);
        return [.. GenerateTask(task, merged, CreateRandom(merged), cancellationToken).Audio
            .Select(audio => new AudioResult(audio, SampleRate))];
    }

    /// <summary>
    /// Generates every item of a prepared task. Also returns, for each item, the codes and text of
    /// its first generated chunk (the whole item when it was not split), which a stream uses as the
    /// voice reference for its later groups.
    /// </summary>
    private (List<float[]> Audio, List<(long[,] Codes, string Text)> Voices) GenerateTask(
        GenerationTask task, OmniVoiceGenerationOptions config, Random random, CancellationToken cancellationToken)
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
    /// Runs iterative decoding for one text without splitting it and returns codes shaped
    /// (codebooks, frames). The language and voice come from <paramref name="options"/>.
    /// </summary>
    /// <param name="text">Text to speak.</param>
    /// <param name="options">Settings. Null uses the defaults.</param>
    /// <param name="cancellationToken">
    /// Checked between decoding steps. A cancellation during a model run stops the run.
    /// </param>
    public long[,] DecodeTokens(
        string text,
        OmniVoiceGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var merged = Resolve(options);
        var task = Preprocess([new OmniVoiceRequest(text)], merged);
        return GenerateIterative(task, merged, CreateRandom(merged), cancellationToken)[0];
    }

    /// <summary>
    /// Creates a reusable voice from a WAV file.
    /// </summary>
    public OmniVoiceClonePrompt CreateVoice(string wavPath, string? refText = null, bool preprocessPrompt = true)
    {
        using var lifetime = _lifetime.Enter();
        return CreateVoice(AudioFile.ReadWavMono(wavPath, OutputSampleRate), refText, preprocessPrompt);
    }

    /// <summary>
    /// Creates a reusable voice from 24 kHz mono audio.
    /// </summary>
    public OmniVoiceClonePrompt CreateVoice(float[] waveform, string? refText = null, bool preprocessPrompt = true)
    {
        using var lifetime = _lifetime.Enter();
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
            {
                throw new InvalidOperationException(
                    "Reference audio is empty after silence removal. Try preprocessPrompt: false.");
            }
        }

        var seconds = audio.Length / (double)OutputSampleRate;
        if (seconds > 20)
        {
            Trace.TraceWarning(
                $"Reference audio is {seconds:F1}s long (>20s). This may slow generation, use more memory, " +
                "and reduce cloning quality. A 3-10s reference is recommended." +
                (refText is null
                    ? ""
                    : " It was not trimmed because a transcript was given and would no longer match. Trim the audio and its transcript together."));
        }

        if (refText is null)
        {
            if (_transcriber is null)
            {
                throw new InvalidOperationException(
                    "A reference transcript is required because no transcriber was supplied to OmniVoiceTts.");
            }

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
        return new OmniVoiceClonePrompt { RefAudioTokens = tokens, RefText = refText, RefRms = refRms };
    }

    /// <summary>
    /// Waits for running calls, then releases the model session and the audio codec.
    /// </summary>
    public void Dispose()
    {
        if (!_lifetime.TryDispose())
            return;
        _core.Dispose();
        _codec.Dispose();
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

    /// <summary>
    /// Resolves each request against <paramref name="options"/> (merged options) and estimates the
    /// output lengths.
    /// </summary>
    private GenerationTask Preprocess(IReadOnlyList<OmniVoiceRequest> requests, OmniVoiceGenerationOptions options)
    {
        if (requests.Count == 0 || requests.Any(request => request is null || string.IsNullOrWhiteSpace(request.Text)))
            throw new ArgumentException("Every text must contain characters.", nameof(requests));

        var batch = requests.Count;
        var texts = requests.Select(request => request.Text).ToList();
        var languages = requests.Select(request => _languages.Resolve(request.Language ?? options.Language)).ToList();
        var instructs = new List<string?>(batch);
        for (var i = 0; i < batch; i++)
        {
            var instruct = requests[i].Instruct ?? options.Instruct;
            instructs.Add(instruct is null ? null : _voiceDesign.Resolve(instruct, OmniVoiceText.ContainsChinese(texts[i])));
        }

        var prompts = ResolvePrompts(requests, options);
        var refTexts = prompts.Select(prompt => prompt?.RefText).ToList();
        var refTokens = prompts.Select(prompt => prompt?.RefAudioTokens).ToList();
        var refRms = prompts.Select(prompt => prompt?.RefRms).ToList();

        var userSpeed = requests.Select(request => request.Speed ?? options.Speed).ToList();
        var durations = requests.Select(request => request.Duration ?? options.Duration).ToList();
        foreach (var speed in userSpeed)
        {
            if (speed is { } value)
                OptionChecks.Positive(value, nameof(OmniVoiceRequest.Speed));
        }
        foreach (var duration in durations)
        {
            if (duration is { } value)
                OptionChecks.Positive(value, nameof(OmniVoiceRequest.Duration));
        }
        var targetLens = new List<int>(batch);
        for (var i = 0; i < batch; i++)
        {
            var itemSpeed = durations[i] is not null ? 1.0 : userSpeed[i] ?? 1.0;
            targetLens.Add(EstimateTargetTokens(texts[i], refTexts[i], refTokens[i]?.GetLength(1), itemSpeed));
        }

        List<double>? speeds = null;
        if (durations.Any(duration => duration is not null))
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
                    speeds.Add(userSpeed[i] ?? 1.0);
                }
            }
        }
        else if (userSpeed.Any(speed => speed is not null))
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

    /// <summary>
    /// The voice of each request: its own <see cref="OmniVoiceRequest.Voice"/>, a prompt created
    /// from its <see cref="OmniVoiceRequest.RefAudioPath"/>, or the voice of the options. A path and
    /// transcript used by several requests is encoded once.
    /// </summary>
    private List<OmniVoiceClonePrompt?> ResolvePrompts(IReadOnlyList<OmniVoiceRequest> requests, OmniVoiceGenerationOptions options)
    {
        var created = new Dictionary<(string Path, string? Text), OmniVoiceClonePrompt>();
        var prompts = new List<OmniVoiceClonePrompt?>(requests.Count);
        foreach (var request in requests)
        {
            if (request.Voice is { } voice)
            {
                if (request.RefAudioPath is not null)
                    Trace.TraceWarning("A request set both Voice and RefAudioPath. RefAudioPath is ignored.");
                prompts.Add(voice);
            }
            else if (request.RefAudioPath is { } path)
            {
                if (!created.TryGetValue((path, request.RefText), out var prompt))
                {
                    prompt = CreateVoice(path, request.RefText, OptionChecks.Required(options.PreprocessPrompt));
                    created[(path, request.RefText)] = prompt;
                }
                prompts.Add(prompt);
            }
            else
            {
                prompts.Add(options.Voice);
            }
        }
        return prompts;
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

    private List<long[,]> GenerateIterative(GenerationTask task, OmniVoiceGenerationOptions config, Random random, CancellationToken cancellationToken)
    {
        var batch = task.BatchSize;
        var inputs = Enumerable.Range(0, batch)
            .Select(i => PrepareInputs(task.Texts[i], task.TargetLens[i], task.RefTexts[i], task.RefAudioTokens[i],
                task.Langs[i], task.Instructs[i], OptionChecks.Required(config.Denoise)))
            .ToArray();

        var maxLength = inputs.Max(input => input.Length);

        // Rows batch to 2 * batch hold the unconditional inputs for classifier-free guidance. A
        // guidance scale of 0 never reads them, so they are left out.
        var guided = OptionChecks.Required(config.GuidanceScale) != 0;
        var rows = guided ? 2 * batch : batch;
        var batchIds = new long[rows * NumCodebooks * maxLength];
        var batchAudioMask = new bool[rows * maxLength];
        var batchAttention = new bool[rows * maxLength * maxLength];
        Array.Fill(batchIds, AudioMaskId);

        for (var i = 0; i < batch; i++)
        {
            var (ids, mask, conditionLength) = inputs[i];
            var targetLength = task.TargetLens[i];
            for (var c = 0; c < NumCodebooks; c++)
                Array.Copy(ids, c * conditionLength, batchIds, (i * NumCodebooks + c) * maxLength, conditionLength);
            Array.Copy(mask, 0, batchAudioMask, i * maxLength, conditionLength);
            FillBlock(batchAttention, i, maxLength, conditionLength);
            if (!guided)
                continue;

            var offset = conditionLength - targetLength;
            var unconditional = batch + i;
            for (var c = 0; c < NumCodebooks; c++)
                Array.Copy(ids, c * conditionLength + offset, batchIds, (unconditional * NumCodebooks + c) * maxLength, targetLength);
            Array.Copy(mask, offset, batchAudioMask, unconditional * maxLength, targetLength);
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
            schedules[i] = BuildSchedule(tokens[i].Length, OptionChecks.Required(config.NumStep), OptionChecks.Required(config.TShift));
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
        var sampling = OptionChecks.Required(config.ClassTemperature) > 0 ? new ClassSampling() : null;
        using var threadBuffers = new ThreadLocal<PredictionBuffers>(() => new PredictionBuffers());
        var items = Enumerable.Range(0, batch)
            .Select(i => new PredictionItem(i, guided ? batch + i : -1, inputs[i].Length - task.TargetLens[i], task.TargetLens[i]))
            .ToArray();

        // A cancellation during a run sets the terminate flag, so ORT stops between nodes. The
        // options belong to this call, so the flag does not stop concurrent calls.
        using var runOptions = new RunOptions();
        using var registration = cancellationToken.Register(static state => ((RunOptions)state!).Terminate = true, runOptions);

        for (var step = 0; step < OptionChecks.Required(config.NumStep); step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            RunCore(runOptions, coreValues, coreOutputs, cancellationToken);

            if (sampling is null)
            {
                PredictGreedy(logits, [.. items.Where(item => schedules[item.Index][step] > 0)], maxLength, OptionChecks.Required(config.GuidanceScale),
                    threadBuffers, predicted, scores);
            }

            for (var i = 0; i < batch; i++)
            {
                var count = schedules[i][step];
                if (count <= 0)
                    continue;

                var targetLength = task.TargetLens[i];
                var offset = items[i].Offset;
                if (sampling is not null)
                    PredictSampled(logits, items[i], maxLength, config, random, sampling, threadBuffers, predicted[i], scores[i]);

                var itemScores = scores[i];
                for (var c = 0; c < NumCodebooks; c++)
                {
                    var penalty = c * OptionChecks.Required(config.LayerPenaltyFactor);
                    for (var t = 0; t < targetLength; t++)
                    {
                        var index = c * targetLength + t;
                        var score = itemScores[index] - penalty;
                        if (OptionChecks.Required(config.PositionTemperature) > 0)
                            score = score / OptionChecks.Required(config.PositionTemperature) + GumbelNoise(random);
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
                    if (guided)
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

    private void RunCore(RunOptions runOptions, OrtValue[] inputs, OrtValue[] outputs, CancellationToken cancellationToken)
    {
        try
        {
            _core.Run(runOptions, CoreInputs, inputs, CoreOutputs, outputs);
        }
        catch (OnnxRuntimeException ex) when (cancellationToken.IsCancellationRequested)
        {
            throw new OperationCanceledException("OmniVoice generation was canceled.", ex, cancellationToken);
        }
    }

    /// <summary>
    /// One batch item's rows and target span in the core's logits. <c>UnconditionalRow</c> is -1
    /// when guidance is off and the unconditional rows are not run.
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
    /// Samples a token at every position of one item. The log probabilities and top classes of
    /// each position draw no random numbers, so they are computed in parallel. The noise is then
    /// drawn in position order to stay reproducible.
    /// </summary>
    private static void PredictSampled(
        float[] logits,
        PredictionItem item,
        int maxLength,
        OmniVoiceGenerationOptions config,
        Random random,
        ClassSampling sampling,
        ThreadLocal<PredictionBuffers> threadBuffers,
        int[] predicted,
        float[] scores)
    {
        var positions = item.Positions;
        var guidanceScale = OptionChecks.Required(config.GuidanceScale);
        var temperature = OptionChecks.Required(config.ClassTemperature);
        var (ids, values) = sampling.Candidates(positions);

        Parallel.For(0, positions, index =>
        {
            var buffers = threadBuffers.Value!;
            var best = ComputeLogProbs(logits, item.Index, item.UnconditionalRow, item.Offset, item.TargetLength, maxLength,
                guidanceScale, index, buffers);
            scores[index] = buffers.LogProbs[best];

            var order = ids.AsSpan(index * ClassTopCount, ClassTopCount);
            var count = buffers.Selector.Select(buffers.LogProbs, ClassTopCount, order);
            var orderValues = values.AsSpan(index * ClassTopCount, ClassTopCount);
            for (var k = 0; k < count; k++)
                orderValues[k] = buffers.LogProbs[order[k]];
        });

        for (var index = 0; index < positions; index++)
        {
            predicted[index] = SampleClass(
                ids.AsSpan(index * ClassTopCount, ClassTopCount),
                values.AsSpan(index * ClassTopCount, ClassTopCount),
                temperature, random);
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
        var scratch = buffers.Scratch.AsSpan();
        LogSoftmax(logits.Slice((int)conditionalStart, AudioVocabSize), conditional, scratch);

        if (guidanceScale != 0)
        {
            var unconditional = buffers.Unconditional.AsSpan();
            var unconditionalStart = (((long)unconditionalRow * NumCodebooks + c) * maxLength + t) * AudioVocabSize;
            LogSoftmax(logits.Slice((int)unconditionalStart, AudioVocabSize), unconditional, scratch);
            TensorPrimitives.Subtract(conditional, unconditional, logProbs);
            TensorPrimitives.MultiplyAdd(logProbs, guidanceScale, conditional, logProbs);
            LogSoftmax(logProbs, logProbs, scratch);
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
        public readonly float[] Scratch = new float[AudioVocabSize];
        private TopSelector? _selector;

        /// <summary>Selector for class sampling, created on first use.</summary>
        public TopSelector Selector => _selector ??= new TopSelector();
    }

    /// <summary>
    /// The top classes of every position of one item and their log probabilities, reused across
    /// items and steps. Position p uses entries [p * ClassTopCount, (p + 1) * ClassTopCount).
    /// </summary>
    private sealed class ClassSampling
    {
        private int[] _ids = [];
        private float[] _values = [];

        public (int[] Ids, float[] Values) Candidates(int positions)
        {
            var length = positions * ClassTopCount;
            if (_ids.Length < length)
            {
                _ids = new int[length];
                _values = new float[length];
            }
            return (_ids, _values);
        }
    }

    private static readonly int ClassTopCount = (int)Math.Ceiling(TopKRatio * AudioVocabSize);

    /// <summary>
    /// Adds Gumbel noise to the top 10% of tokens, given in descending order of log probability with ties
    /// to the lower id, and returns the token with the highest noisy score. <paramref name="logProbs"/> holds the log probability of each entry of <paramref name="order"/>.
    /// </summary>
    private static int SampleClass(ReadOnlySpan<int> order, ReadOnlySpan<float> logProbs, float temperature, Random random)
    {
        var bestIndex = order[0];
        var bestValue = float.NegativeInfinity;
        for (var i = 0; i < order.Length; i++)
        {
            var candidate = logProbs[i] / temperature + GumbelNoise(random);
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

    /// <summary>Writes the log softmax of <paramref name="input"/> to <paramref name="output"/>, which may be the same span.</summary>
    private static void LogSoftmax(ReadOnlySpan<float> input, Span<float> output, Span<float> scratch)
    {
        var max = TensorPrimitives.Max(input);
        TensorPrimitives.Subtract(input, max, scratch);
        TensorPrimitives.Exp(scratch, scratch);
        var logSum = max + MathF.Log(TensorPrimitives.Sum(scratch));
        TensorPrimitives.Subtract(input, logSum, output);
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
        GenerationTask task, OmniVoiceGenerationOptions config, Random random, CancellationToken cancellationToken)
    {
        var batch = task.BatchSize;
        var allChunks = new List<List<string>>(batch);
        for (var i = 0; i < batch; i++)
        {
            var tokensPerCharacter = task.TargetLens[i] / (double)OmniVoiceText.CodePointLength(task.Texts[i]);
            var chunkLength = (int)(OptionChecks.Required(config.AudioChunkDuration) * HiggsAudioCodec.FrameRate / tokensPerCharacter);
            allChunks.Add(OmniVoiceText.ChunkTextPunctuation(task.Texts[i], chunkLength, minChunkLength: 3));
        }

        var referenced = task.RefAudioTokens.Count(tokens => tokens is not null);
        if (referenced != 0 && referenced != batch)
        {
            throw new InvalidOperationException(
                "Chunked inference requires all items to either have or not have reference audio.");
        }

        var results = Enumerable.Range(0, batch).Select(_ => new List<long[,]>()).ToList();
        var maxChunks = allChunks.Max(chunks => chunks.Count);

        // A chunk that clones the item's first chunk takes its speech rate from that chunk, which
        // already used the item's speed, so the speed is not applied again. Upstream applies it
        // twice, making Speed 1.5 about 2.25 and shortening a fixed Duration.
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
                {
                    RunBatch(indices, [.. indices.Select(i => allChunks[i][chunk])],
                        [.. indices.Select(i => task.RefAudioTokens[i])],
                        [.. indices.Select(i => task.RefTexts[i])]);
                }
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
            {
                RunBatch(indices, [.. indices.Select(i => allChunks[i][chunk])],
                    [.. indices.Select(i => (long[,]?)results[i][0])],
                    [.. indices.Select(i => (string?)allChunks[i][0])],
                    referenceIsGenerated: true);
            }
        }
        return (results, allChunks);
    }

    private static float[] PostProcess(float[] audio, float? refRms, OmniVoiceGenerationOptions config)
    {
        if (OptionChecks.Required(config.PostprocessOutput))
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

        return OmniVoiceAudio.FadeAndPad(audio, OptionChecks.Required(config.PadDuration), OptionChecks.Required(config.FadeDuration), OutputSampleRate);
    }
}