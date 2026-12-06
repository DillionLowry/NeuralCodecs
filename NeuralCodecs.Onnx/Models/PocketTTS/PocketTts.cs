using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Utils;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs Kyutai Pocket TTS ONNX bundles with voice conditioning and streaming output.
/// </summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use, and so is a <see cref="PocketTtsVoice"/>
/// shared between calls. Calls share the inference sessions and keep their own state and random
/// number generator. <see cref="Dispose"/> waits for running calls, and calls that start
/// afterwards throw <see cref="ObjectDisposedException"/>. An open stream keeps the sessions alive
/// until it is disposed, and its next frame throws <see cref="ObjectDisposedException"/>.
/// </remarks>
public sealed partial class PocketTts : ITextToSpeech<PocketTtsGenerationOptions>
{
    /// <summary>
    /// Language bundle loaded when none is given.
    /// </summary>
    public const string DefaultLanguage = "english_2026-04";

    private const double TokensPerSecondEstimate = 3.0;
    private const double GenerationPaddingSeconds = 2.0;
    private const float EosThreshold = -4f;
    private const int DecodeChunkFrames = 12;
    private const int FlowMainStateOffset = 2;
    private const int DecoderStateOffset = 1;
    private const int MaxSessionThreads = 4;

    private static readonly string[] AudioInput = ["audio"];
    private static readonly string[] TokenInput = ["token_ids"];
    private static readonly string[] FlowInputs = ["c", "s", "t", "x"];

    private readonly PocketTtsBundle _bundle;
    private readonly string _bundleDirectory;
    private readonly string? _voicesDirectory;
    private readonly PocketTtsText _text;
    private readonly float[]? _bosBeforeVoice;
    private readonly RunOptions _runOptions;
    private readonly List<InferenceSession> _sessions = [];
    private readonly InferenceSession _mimiEncoder;
    private readonly InferenceSession _textConditioner;
    private readonly InferenceSession _flowMain;
    private readonly InferenceSession _flow;
    private readonly InferenceSession _mimiDecoder;
    private readonly string[] _flowMainInputs;
    private readonly string[] _decoderInputs;
    private readonly LifetimeGuard _lifetime = new(typeof(PocketTts));

    /// <summary>Loads a PocketTTS language bundle.</summary>
    /// <param name="modelsDirectory">
    /// A bundle directory, or a directory containing one folder per language.
    /// </param>
    /// <param name="language">
    /// Language bundle to load. A date written with underscores, as in english_2026_04, also
    /// matches the bundle name english_2026-04.
    /// </param>
    /// <param name="precision">
    /// Precision of the generator and decoder graphs: <see cref="ModelPrecision.Int8"/> for the
    /// quantized graphs, or <see cref="ModelPrecision.Fp32"/>. Int8 uses an Fp32 graph where the
    /// bundle has no quantized one.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.
    /// </param>
    /// <param name="voicesDirectory">Directory containing predefined voice .safetensors files.</param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The bundle is missing or cannot be loaded.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="precision"/> is not Int8 or Fp32.</exception>
    public PocketTts(
        string modelsDirectory,
        string language = DefaultLanguage,
        ModelPrecision precision = ModelPrecision.Int8,
        OnnxRuntimeOptions? runtimeOptions = null,
        string? voicesDirectory = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelsDirectory);
        ArgumentException.ThrowIfNullOrEmpty(language);
        if (precision is not (ModelPrecision.Int8 or ModelPrecision.Fp32))
        {
            throw new ArgumentOutOfRangeException(nameof(precision), precision,
                "Pocket TTS bundles have Int8 and Fp32 graphs only.");
        }

        try
        {
            Language = ResolveLanguage(modelsDirectory, language);
            _bundleDirectory = ResolveBundleDirectory(modelsDirectory, Language);
            _bundle = PocketTtsBundle.Load(Path.Combine(_bundleDirectory, "bundle.json"));
            _voicesDirectory = voicesDirectory;
            _text = new PocketTtsText(Path.Combine(_bundleDirectory, _bundle.TokenizerFile), _bundle);

            if (_bundle.BosBeforeVoiceFile is { } bosFile)
            {
                using var stream = File.OpenRead(Path.Combine(_bundleDirectory, bosFile));
                var bos = NpyReader.ReadNpy(stream);
                if (bos.Data.Length == 0 || bos.Data.Length % _bundle.ConditioningDim != 0)
                {
                    throw new InvalidDataException(
                        $"'{bosFile}' holds {bos.Data.Length} values, not whole frames of {_bundle.ConditioningDim}.");
                }

                _bosBeforeVoice = bos.Data;
            }

            var options = OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
            {
                Device = DeviceConfiguration.CPU,
                OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                IntraOpNumThreads = Math.Min(Environment.ProcessorCount, MaxSessionThreads),
                InterOpNumThreads = 1,
            });

            _flowMainInputs = ["sequence", "text_embeddings", .. _bundle.FlowState.Select(entry => entry.InputName)];
            _decoderInputs = ["latent", .. _bundle.MimiState.Select(entry => entry.InputName)];

            // Native handles are created last, inside the try, so a failure disposes everything built so far.
            _runOptions = new RunOptions();
            try
            {
                _mimiEncoder = Load("mimi_encoder.onnx", options);
                _textConditioner = Load("text_conditioner.onnx", options);
                _flowMain = Load(ResolveModelFile("flow_lm_main", precision), options);
                _flow = Load(ResolveModelFile("flow_lm_flow", precision), options);
                _mimiDecoder = Load(ResolveModelFile("mimi_decoder", precision), options);
            }
            catch
            {
                foreach (var session in _sessions)
                    session.Dispose();
                _runOptions.Dispose();
                throw;
            }
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("PocketTTS", modelsDirectory, ex);
        }
    }

    /// <summary>
    /// Name of the loaded language bundle.
    /// </summary>
    public string Language { get; }
    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => _bundle.SampleRate;
    /// <summary>
    /// Latent frames per second.
    /// </summary>
    public double FrameRate => _bundle.FrameRate;
    /// <summary>
    /// Audio samples decoded from each latent frame.
    /// </summary>
    public int SamplesPerFrame => _bundle.SamplesPerFrame;
    /// <summary>
    /// Number of values in each latent frame.
    /// </summary>
    public int LatentDim => _bundle.LatentDim;
    /// <summary>
    /// Names of the voices that ship with the bundle.
    /// </summary>
    public IReadOnlyList<string> PredefinedVoices => Array.AsReadOnly(_bundle.PredefinedVoices);

    /// <summary>
    /// Splits text into the chunks that are generated one at a time.
    /// </summary>
    public IReadOnlyList<string> SplitText(string text)
    {
        using var lifetime = _lifetime.Enter();
        return _text.SplitIntoChunks(text);
    }

    /// <summary>
    /// Returns the token IDs the model receives for one text chunk.
    /// </summary>
    public long[] Tokenize(string chunk)
    {
        using var lifetime = _lifetime.Enter();
        return _text.Tokenize(chunk);
    }

    /// <summary>
    /// Encodes 24 kHz mono audio to flat voice embeddings shaped (frames, conditioning dimension).
    /// </summary>
    public float[] EncodeVoice(float[] audio)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(audio);
        if (audio.Length == 0)
            throw new ArgumentException("Reference audio is empty.", nameof(audio));

        using var input = OrtValue.CreateTensorValueFromMemory(audio, [1, 1, audio.Length]);
        using var outputs = _mimiEncoder.Run(_runOptions, AudioInput, [input], _mimiEncoder.OutputNames);
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }

    /// <summary>
    /// Prepares a voice from a predefined name, a .safetensors voice state, or a WAV reference clip.
    /// </summary>
    public PocketTtsVoice CreateVoice(string voice)
    {
        using var lifetime = _lifetime.Enter();

        var path = LocateVoice(voice);
        return Path.GetExtension(path).Equals(".safetensors", StringComparison.OrdinalIgnoreCase)
            ? new PocketTtsVoice(PocketTtsState.FromSafeTensors(path, _bundle.FlowState))
            : CreateVoice(AudioFile.ReadWavMono(path, SampleRate));
    }

    /// <summary>
    /// Returns the file of a predefined voice name or a voice path, without reading it.
    /// </summary>
    /// <exception cref="ArgumentException">The voice is empty.</exception>
    /// <exception cref="FileNotFoundException">There is no file for the voice.</exception>
    private string LocateVoice(string voice)
    {
        ArgumentException.ThrowIfNullOrEmpty(voice);

        if (_bundle.PredefinedVoices.Contains(voice))
            return ResolvePredefinedVoice(voice);

        return File.Exists(voice)
            ? voice
            : throw new FileNotFoundException($"Voice '{voice}' is not a predefined voice or an existing file.", voice);
    }

    /// <summary>
    /// Prepares a voice from 24 kHz mono reference audio.
    /// </summary>
    public PocketTtsVoice CreateVoice(float[] audio)
    {
        using var lifetime = _lifetime.Enter();
        return CreateVoiceFromEmbeddings(EncodeVoice(audio));
    }

    /// <summary>
    /// Prepares a voice from embeddings returned by <see cref="EncodeVoice"/>.
    /// </summary>
    public PocketTtsVoice CreateVoiceFromEmbeddings(float[] embeddings)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(embeddings);
        var depth = _bundle.ConditioningDim;
        if (embeddings.Length == 0 || embeddings.Length % depth != 0)
            throw new ArgumentException($"Embeddings must contain whole frames of {depth} values.", nameof(embeddings));

        var prefix = _bundle.InsertBosBeforeVoice ? _bosBeforeVoice : null;
        var combined = new float[(prefix?.Length ?? 0) + embeddings.Length];
        if (_bundle.CachePositions is { } capacity && combined.Length / depth > capacity)
        {
            throw new ArgumentException(
                $"The voice takes {combined.Length / depth} cache positions, but the model has {capacity}. Use a shorter reference clip.",
                nameof(embeddings));
        }

        prefix?.CopyTo(combined, 0);
        embeddings.CopyTo(combined, prefix?.Length ?? 0);

        var state = PocketTtsState.Create(_bundle.FlowState);
        try
        {
            using var sequence = EmptyTensor(LatentDim);
            using var conditioning = OrtValue.CreateTensorValueFromMemory(combined, [1, combined.Length / depth, depth]);
            RunFlowMain(sequence, conditioning, state, keepConditioning: false, out _);
            return new PocketTtsVoice(state);
        }
        catch
        {
            state.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Default generation settings of this model. Unset values in the options passed to a
    /// generation method are taken from here.
    /// </summary>
    public PocketTtsGenerationOptions DefaultOptions => PocketTtsGenerationOptions.ModelDefaults;

    /// <summary>
    /// Checks the text and options and returns the options merged with <see cref="DefaultOptions"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The text is empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    private PocketTtsGenerationOptions Resolve(string text, PocketTtsGenerationOptions? options)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = (options ?? new()).WithDefaults(DefaultOptions);
        merged.Validate();
        return merged;
    }

    /// <summary>
    /// Runs <paramref name="run"/> with the voice of <paramref name="options"/>: <see
    /// cref="PocketTtsGenerationOptions.PreparedVoice"/>, then <see
    /// cref="PocketTtsGenerationOptions.Voice"/>, then <see cref="DefaultVoice"/>. A voice prepared
    /// here is released afterwards.
    /// </summary>
    private T WithVoice<T>(PocketTtsGenerationOptions options, Func<PocketTtsVoice, T> run)
    {
        var (voice, owned) = ResolveVoice(options);
        try
        {
            return run(voice);
        }
        finally
        {
            if (owned)
                voice.Dispose();
        }
    }

    /// <summary>
    /// Generates latent frames for <paramref name="text"/> without decoding them. The result holds
    /// <see cref="LatentDim"/> values per frame. Decode it with <see cref="DecodeLatents"/>. The
    /// voice is chosen as in <see cref="Generate"/>.
    /// </summary>
    public float[] GenerateLatents(
        string text, PocketTtsGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var merged = Resolve(text, options);
        return WithVoice(merged, voice =>
        {
            var random = CreateRandom(merged);
            var latents = new List<float>();
            foreach (var chunk in PlanChunks(text, voice, merged))
            {
                foreach (var frame in RunFlowChunk(voice.State, chunk, merged, random, cancellationToken))
                    latents.AddRange(frame);
            }
            return latents.ToArray();
        });
    }

    /// <summary>
    /// Generates speech for <paramref name="text"/>. Frames are decoded on a background task while
    /// later frames are generated. The voice is <see cref="PocketTtsGenerationOptions.PreparedVoice"/>,
    /// then <see cref="PocketTtsGenerationOptions.Voice"/>, then <see cref="DefaultVoice"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The text is empty, or a chunk does not fit beside the voice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="FileNotFoundException">The voice is not a predefined voice or an existing file.</exception>
    public AudioResult Generate(string text, PocketTtsGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var merged = Resolve(text, options);
        var samples = WithVoice(merged, voice => GenerateAudio(text, voice, merged, cancellationToken));
        return new AudioResult(samples, SampleRate);
    }

    private float[] GenerateAudio(string text, PocketTtsVoice voice, PocketTtsGenerationOptions options, CancellationToken cancellationToken)
    {
        var random = CreateRandom(options);
        var audio = new List<float>();

        foreach (var chunk in PlanChunks(text, voice, options))
        {
            using var queue = new BlockingCollection<float[]>();
            var decoded = new List<float[]>();
            var decoder = Task.Run(() => DecodeQueue(queue, decoded), CancellationToken.None);

            try
            {
                foreach (var frame in RunFlowChunk(voice.State, chunk, options, random, cancellationToken))
                    queue.Add(frame, cancellationToken);
            }
            catch
            {
                queue.CompleteAdding();
                try
                {
                    decoder.Wait(CancellationToken.None);
                }
                catch (AggregateException)
                {
                    // The generation failure is the exception to report.
                }
                throw;
            }

            queue.CompleteAdding();
            decoder.GetAwaiter().GetResult();
            foreach (var samples in decoded)
                audio.AddRange(samples);
        }
        return [.. audio];
    }

    /// <summary>
    /// The first predefined voice in the bundle, used when no voice is given.
    /// </summary>
    public string DefaultVoice => _bundle.PredefinedVoices.Length > 0
        ? _bundle.PredefinedVoices[0]
        : throw new InvalidOperationException(
            "This Pocket TTS bundle has no predefined voices. Set PocketTtsGenerationOptions.Voice or PreparedVoice.");

    /// <summary>
    /// Streams audio with an adaptive playback buffer: the first chunk holds <see
    /// cref="PocketTtsGenerationOptions.FirstChunkFrames"/> frames, then chunks grow up to <see
    /// cref="PocketTtsGenerationOptions.MaxChunkFrames"/> while at least <see
    /// cref="PocketTtsGenerationOptions.TargetBufferSeconds"/> of audio is ahead of playback. The
    /// voice is chosen as in <see cref="Generate"/>. With a <see
    /// cref="PocketTtsGenerationOptions.PreparedVoice"/>, every chunk is checked against the cache
    /// size by this call. For a voice name or path, this call checks that the voice file exists.
    /// The file is read, and the chunks are checked, when enumeration starts, so an unreadable file
    /// or a chunk that does not fit throws then, before any audio.
    /// </summary>
    /// <exception cref="ArgumentException">The text or voice is empty, or a chunk does not fit beside the voice.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="FileNotFoundException">The voice is not a predefined voice or an existing file, or the file of a predefined voice is missing.</exception>
    /// <exception cref="InvalidOperationException">No voice is given and the bundle has no predefined voices.</exception>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(string text, PocketTtsGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var merged = Resolve(text, options);
        List<ChunkPlan>? plans = null;
        if (merged.PreparedVoice is { } prepared)
            plans = PlanChunks(text, prepared, merged);
        else
            _ = LocateVoice(merged.Voice ?? DefaultVoice);
        return TtsStreaming.FromSynchronous(() => StreamWithVoice(text, plans, merged, cancellationToken), SampleRate, cancellationToken);
    }

    // plans is null when the voice is only prepared here.
    private IEnumerable<float[]> StreamWithVoice(
        string text, List<ChunkPlan>? plans, PocketTtsGenerationOptions options, CancellationToken cancellationToken)
    {
        // The lease keeps the sessions alive while the stream is suspended between chunks.
        using var lease = _lifetime.AcquireLease();
        var (voice, owned) = ResolveVoice(options);
        try
        {
            foreach (var chunk in StreamChunks(plans ?? PlanChunks(text, voice, options), voice, options, cancellationToken))
                yield return chunk;
        }
        finally
        {
            if (owned)
                voice.Dispose();
        }
    }

    private (PocketTtsVoice Voice, bool Owned) ResolveVoice(PocketTtsGenerationOptions options) =>
        options.PreparedVoice is { } prepared
            ? (prepared, false)
            : (CreateVoice(options.Voice ?? DefaultVoice), true);

    /// <summary>
    /// Decodes latent frames from <see cref="GenerateLatents"/> to audio, <paramref
    /// name="chunkFrames"/> frames at a time.
    /// </summary>
    public float[] DecodeLatents(float[] latents, int chunkFrames = 15)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentNullException.ThrowIfNull(latents);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunkFrames);
        if (latents.Length % LatentDim != 0)
            throw new ArgumentException($"Latents must contain whole frames of {LatentDim} values.", nameof(latents));

        using var state = PocketTtsState.Create(_bundle.MimiState);
        var audio = new List<float>();
        var frames = latents.Length / LatentDim;
        for (var frame = 0; frame < frames; frame += chunkFrames)
        {
            var count = Math.Min(chunkFrames, frames - frame);
            audio.AddRange(DecodeFrames(latents.AsSpan(frame * LatentDim, count * LatentDim).ToArray(), count, state));
        }
        return [.. audio];
    }

    /// <summary>
    /// Waits for running calls, then releases the inference sessions. An open stream delays the
    /// release until the stream is disposed.
    /// </summary>
    public void Dispose()
    {
        // Open streams hold leases, so the release waits for the last one.
        _lifetime.TryDispose(() =>
        {
            foreach (var session in _sessions)
                session.Dispose();
            _runOptions.Dispose();
        });
    }

    private IEnumerable<float[]> StreamChunks(
        List<ChunkPlan> chunks, PocketTtsVoice voice, PocketTtsGenerationOptions options, CancellationToken cancellationToken)
    {
        var firstChunkFrames = OptionChecks.Required(options.FirstChunkFrames);
        var targetBufferSeconds = OptionChecks.Required(options.TargetBufferSeconds);
        var maxChunkFrames = OptionChecks.Required(options.MaxChunkFrames);
        var random = CreateRandom(options);
        var frameDuration = (double)SamplesPerFrame / SampleRate;

        foreach (var chunk in chunks)
        {
            using var state = PocketTtsState.Create(_bundle.MimiState);
            var generated = new List<float[]>();
            var decodedFrames = 0;
            double? playbackStart = null;
            var clock = Stopwatch.StartNew();

            foreach (var frame in RunFlowChunk(voice.State, chunk, options, random, cancellationToken))
            {
                _lifetime.ThrowIfDisposed();
                generated.Add(frame);
                var pending = generated.Count - decodedFrames;
                var size = 0;

                if (playbackStart is null)
                {
                    if (pending >= firstChunkFrames)
                        size = firstChunkFrames;
                }
                else
                {
                    var buffered = decodedFrames * frameDuration - (clock.Elapsed.TotalSeconds - playbackStart.Value);
                    if (buffered < targetBufferSeconds)
                        size = Math.Min(pending, 3);
                    else if (pending >= maxChunkFrames)
                        size = maxChunkFrames;
                }

                if (size > 0)
                {
                    var audio = DecodeFrames(Flatten(generated, decodedFrames, size), size, state);
                    decodedFrames += size;
                    playbackStart ??= clock.Elapsed.TotalSeconds;
                    yield return audio;
                }
            }

            if (decodedFrames < generated.Count)
            {
                var count = generated.Count - decodedFrames;
                yield return DecodeFrames(Flatten(generated, decodedFrames, count), count, state);
            }
        }
    }

    // The token ids and frame limits of one text chunk.
    private sealed record ChunkPlan(long[] Ids, int FrameLimit, int FramesAfterEos);

    /// <summary>
    /// Splits the text and checks every chunk against the model's cache before any is generated.
    /// </summary>
    /// <exception cref="ArgumentException">A chunk does not fit beside the voice.</exception>
    private List<ChunkPlan> PlanChunks(string text, PocketTtsVoice voice, PocketTtsGenerationOptions options)
    {
        var voicePositions = voice.State.Position;
        var plans = new List<ChunkPlan>();
        foreach (var chunk in _text.SplitIntoChunks(text))
        {
            var (prompt, guess) = _text.PreparePrompt(chunk);
            long[] ids = [.. _text.Encode(prompt).Select(id => (long)id)];
            plans.Add(new ChunkPlan(
                ids,
                FrameLimit(ids.Length, voicePositions, options.MaxFrames),
                options.FramesAfterEos ?? _bundle.RecommendedFramesAfterEos ?? guess + 2));
        }
        return plans;
    }

    private int FrameLimit(int tokens, long voicePositions, int? maxFrames)
    {
        var estimate = maxFrames
            ?? (int)Math.Ceiling((tokens / TokensPerSecondEstimate + GenerationPaddingSeconds) * FrameRate);
        if (_bundle.CachePositions is not { } capacity)
            return estimate;

        var room = capacity - voicePositions - tokens;
        if (estimate <= room)
            return estimate;

        // The estimate includes padding, so it can be shortened as long as the speech still fits.
        if (maxFrames is null && room >= Math.Ceiling(tokens / TokensPerSecondEstimate * FrameRate))
            return (int)room;

        throw new ArgumentException(
            $"The voice ({voicePositions} positions), a chunk of {tokens} text tokens and " +
            $"{(maxFrames is null ? "about " : "MaxFrames = ")}{estimate} frames do not fit in the model's " +
            $"{capacity} cache positions. Use a shorter voice clip" +
            (maxFrames is null ? " or shorter sentences." : " or lower MaxFrames."),
            nameof(maxFrames));
    }

    private IEnumerable<float[]> RunFlowChunk(
        PocketTtsState baseState, ChunkPlan chunk, PocketTtsGenerationOptions options, Random random,
        CancellationToken cancellationToken)
    {
        var (ids, frameLimit, framesAfterEos) = chunk;

        using var state = baseState.Borrow();
        using (var textIds = OrtValue.CreateTensorValueFromMemory(ids, [1, ids.Length]))
        using (var textOutputs = _textConditioner.Run(_runOptions, TokenInput, [textIds], _textConditioner.OutputNames))
        using (var sequence = EmptyTensor(LatentDim))
        using (var embeddings = WithBatchDimension(textOutputs[0]))
        {
            RunFlowMain(sequence, embeddings ?? textOutputs[0], state, keepConditioning: false, out _);
        }

        var lsdSteps = OptionChecks.Required(options.LsdSteps);
        var temperature = OptionChecks.Required(options.Temperature);
        var dt = 1f / lsdSteps;
        var current = new float[LatentDim];
        Array.Fill(current, float.NaN);
        var noise = new float[LatentDim];
        var noiseScale = temperature > 0 ? Math.Sqrt(temperature) : 0;
        var sValue = new float[1];
        var tValue = new float[1];

        using var currentTensor = OrtValue.CreateTensorValueFromMemory(current, [1, 1, LatentDim]);
        using var emptyText = EmptyTensor(_bundle.ConditioningDim);
        using var noiseTensor = OrtValue.CreateTensorValueFromMemory(noise, [1, LatentDim]);
        using var sTensor = OrtValue.CreateTensorValueFromMemory(sValue, [1, 1]);
        using var tTensor = OrtValue.CreateTensorValueFromMemory(tValue, [1, 1]);

        int? eosStep = null;
        for (var step = 0; step < frameLimit; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var conditioning = RunFlowMain(currentTensor, emptyText, state, keepConditioning: true, out var eosLogit)!;

            if (eosLogit > EosThreshold)
                eosStep ??= step;
            if (eosStep is { } eos && step >= eos + framesAfterEos)
                yield break;

            for (var i = 0; i < noise.Length; i++)
                noise[i] = noiseScale > 0 ? (float)(SampleGaussian(random) * noiseScale) : 0f;

            for (var j = 0; j < lsdSteps; j++)
            {
                sValue[0] = (float)((double)j / lsdSteps);
                tValue[0] = (float)((double)j / lsdSteps + 1.0 / lsdSteps);
                using var flowOutputs = _flow.Run(_runOptions, FlowInputs,
                    [conditioning, sTensor, tTensor, noiseTensor], _flow.OutputNames);
                var velocity = flowOutputs[0].GetTensorDataAsSpan<float>();
                for (var i = 0; i < noise.Length; i++)
                    noise[i] += velocity[i] * dt;
            }

            noise.CopyTo(current, 0);
            yield return (float[])noise.Clone();
        }
    }

    /// <summary>
    /// Runs the main flow graph, advances its state, and optionally returns conditioning.
    /// </summary>
    private OrtValue? RunFlowMain(
        OrtValue sequence, OrtValue textEmbeddings, PocketTtsState state, bool keepConditioning, out float eosLogit)
    {
        var inputs = new OrtValue[_flowMainInputs.Length];
        inputs[0] = sequence;
        inputs[1] = textEmbeddings;
        state.Values.CopyTo(inputs.AsSpan(2));

        OrtValue?[] outputs = [.. _flowMain.Run(_runOptions, _flowMainInputs, inputs, _flowMain.OutputNames)];
        try
        {
            eosLogit = outputs[1]!.GetTensorDataAsSpan<float>().IsEmpty ? float.NegativeInfinity
                : outputs[1]!.GetTensorDataAsSpan<float>()[0];
            state.Adopt(outputs, FlowMainStateOffset);

            if (!keepConditioning)
                return null;
            var conditioning = outputs[0];
            outputs[0] = null;
            return conditioning;
        }
        finally
        {
            foreach (var output in outputs)
                output?.Dispose();
        }
    }

    private void DecodeQueue(BlockingCollection<float[]> queue, List<float[]> audio)
    {
        using var state = PocketTtsState.Create(_bundle.MimiState);
        var pending = new List<float[]>(DecodeChunkFrames);
        foreach (var frame in queue.GetConsumingEnumerable())
        {
            pending.Add(frame);
            if (pending.Count == DecodeChunkFrames)
            {
                audio.Add(DecodeFrames(Flatten(pending, 0, pending.Count), pending.Count, state));
                pending.Clear();
            }
        }

        if (pending.Count > 0)
            audio.Add(DecodeFrames(Flatten(pending, 0, pending.Count), pending.Count, state));
    }

    private float[] DecodeFrames(float[] latents, int frames, PocketTtsState state)
    {
        using var latent = OrtValue.CreateTensorValueFromMemory(latents, [1, frames, LatentDim]);
        var inputs = new OrtValue[_decoderInputs.Length];
        inputs[0] = latent;
        state.Values.CopyTo(inputs.AsSpan(1));

        OrtValue?[] outputs = [.. _mimiDecoder.Run(_runOptions, _decoderInputs, inputs, _mimiDecoder.OutputNames)];
        try
        {
            var audio = outputs[0]!.GetTensorDataAsSpan<float>().ToArray();
            state.Adopt(outputs, DecoderStateOffset);
            return audio;
        }
        finally
        {
            foreach (var output in outputs)
                output?.Dispose();
        }
    }

    private float[] Flatten(List<float[]> frames, int start, int count)
    {
        var result = new float[count * LatentDim];
        for (var i = 0; i < count; i++)
            frames[start + i].CopyTo(result, i * LatentDim);
        return result;
    }

    /// <summary>
    /// Adds a batch dimension to [tokens, dim] text embeddings. Returns null when the conditioner
    /// already returned [1, tokens, dim], so the caller uses the original value.
    /// </summary>
    private static OrtValue? WithBatchDimension(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        return shape.Length switch
        {
            2 => OrtValue.CreateTensorValueFromMemory(value.GetTensorDataAsSpan<float>().ToArray(), [1, shape[0], shape[1]]),
            3 when shape[0] == 1 => null,
            _ => throw new InvalidOperationException(
                $"The text conditioner returned shape [{string.Join(", ", shape)}]; expected [tokens, dim] or [1, tokens, dim].")
        };
    }

    private static OrtValue EmptyTensor(int depth) =>
        OrtValue.CreateTensorValueFromMemory(Array.Empty<float>(), [1, 0, depth]);

    private static Random CreateRandom(PocketTtsGenerationOptions options) =>
        options.Seed is { } seed ? new Random(seed) : Random.Shared;

    private static double SampleGaussian(Random random)
    {
        var u1 = 1.0 - random.NextDouble();
        var u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
    }

    private InferenceSession Load(string fileName, OnnxRuntimeOptions options)
    {
        var session = OnnxSessionFactory.Create(Path.Combine(_bundleDirectory, fileName), options);
        _sessions.Add(session);
        return session;
    }

    private string ResolveModelFile(string stem, ModelPrecision precision)
    {
        if (precision == ModelPrecision.Int8 && File.Exists(Path.Combine(_bundleDirectory, $"{stem}_int8.onnx")))
            return $"{stem}_int8.onnx";
        if (File.Exists(Path.Combine(_bundleDirectory, $"{stem}.onnx")))
            return $"{stem}.onnx";
        throw new FileNotFoundException($"Missing ONNX file for {stem} in '{_bundleDirectory}'.");
    }

    private string ResolvePredefinedVoice(string voice)
    {
        string[] candidates =
        [
            .. _voicesDirectory is null ? Array.Empty<string>() : [Path.Combine(_voicesDirectory, $"{voice}.safetensors")],
            Path.Combine(_bundleDirectory, "embeddings", $"{voice}.safetensors"),
            Path.Combine(_bundleDirectory, "voices", $"{voice}.safetensors"),
        ];
        return candidates.FirstOrDefault(File.Exists) ?? throw new FileNotFoundException(
            $"Predefined voice '{voice}' was not found. Download languages/{Language}/embeddings/{voice}.safetensors " +
            "from the gated kyutai/pocket-tts repository and pass its folder as voicesDirectory.");
    }

    internal static string ResolveLanguage(string root, string language)
    {
        if (language == "english")
            return DefaultLanguage;
        if (Directory.Exists(Path.Combine(root, language)))
            return language;
        // Bundle names end in a date written yyyy-mm. Upstream also accepts yyyy_mm.
        return BundleDateSuffixRegex().Replace(language, "_$1-$2");
    }

    private static string ResolveBundleDirectory(string root, string language)
    {
        var candidate = Path.Combine(root, language);
        if (Directory.Exists(candidate))
            return candidate;
        if (File.Exists(Path.Combine(root, "bundle.json")))
            return root;
        throw new DirectoryNotFoundException($"Could not find a PocketTTS bundle for '{language}' under '{root}'.");
    }

    [GeneratedRegex(@"_(\d{4})_(\d{2})(?!\d)")]
    private static partial Regex BundleDateSuffixRegex();
}