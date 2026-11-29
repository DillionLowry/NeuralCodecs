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
using System.Diagnostics.CodeAnalysis;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Selects the quantized or full-precision generator and decoder graphs.
/// </summary>
public enum PocketTtsPrecision
{
    /// <summary>Int8 quantized graphs.</summary>
    Int8,
    /// <summary>Full-precision graphs.</summary>
    Fp32
}

/// <summary>
/// Options for one PocketTTS generation.
/// </summary>
public sealed record PocketTtsGenerationOptions
{
    /// <summary>
    /// Latent noise temperature. Zero produces deterministic output.
    /// </summary>
    public float Temperature { get; init; } = 0.7f;

    /// <summary>
    /// Number of flow integration steps per frame.
    /// </summary>
    public int LsdSteps { get; init; } = 1;

    /// <summary>
    /// Seeds latent noise. Null uses a shared random source.
    /// </summary>
    public int? Seed { get; init; }

    /// <summary>
    /// Frame limit per text chunk. Null estimates the limit from the text length. The voice, a
    /// chunk's text tokens and its frames share the model's cache (1000 positions in the published
    /// bundles), so a limit that does not fit beside the voice and the text is rejected. An
    /// estimate is shortened to what fits.
    /// </summary>
    public int? MaxFrames { get; init; }

    /// <summary>
    /// Frames generated after end of speech. Null uses the bundle or text-length default.
    /// </summary>
    public int? FramesAfterEos { get; init; }

    /// <summary>
    /// Voice for <see cref="PocketTts.Synthesize(string, PocketTtsGenerationOptions?,
    /// CancellationToken)"/>: a predefined voice name, a .safetensors voice state, or a WAV
    /// reference clip. Null uses <see cref="PocketTts.DefaultVoice"/>. Ignored when <see
    /// cref="PreparedVoice"/> is set.
    /// </summary>
    public string? Voice { get; init; }

    /// <summary>
    /// A voice prepared with <see cref="PocketTts.CreateVoice(string)"/>, reused across calls
    /// without re-encoding. The caller owns it and must dispose it.
    /// </summary>
    public PocketTtsVoice? PreparedVoice { get; init; }
}

/// <summary>
/// A prepared voice that can be reused across generations.
/// </summary>
public sealed class PocketTtsVoice : IDisposable
{
    private readonly PocketTtsState _state;
    private bool _disposed;

    internal PocketTtsVoice(PocketTtsState state) => _state = state;

    /// <exception cref="ObjectDisposedException">The voice was disposed.</exception>
    internal PocketTtsState State
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _state;
        }
    }

    /// <summary>
    /// Releases the voice state. Using the voice afterwards throws <see
    /// cref="ObjectDisposedException"/>.
    /// </summary>
    public void Dispose()
    {
        _disposed = true;
        _state.Dispose();
    }
}

/// <summary>
/// Runs Kyutai Pocket TTS ONNX bundles with voice conditioning and streaming output.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed class PocketTts : ITextToSpeech<PocketTtsGenerationOptions>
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
    private bool _disposed;

    /// <param name="modelsDirectory">
    /// A bundle directory, or a directory containing one folder per language.
    /// </param>
    /// <param name="language">
    /// Language bundle to load. A date written with underscores, as in english_2026_04, also
    /// matches the bundle name english_2026-04.
    /// </param>
    /// <param name="precision">Graph precision. Int8 uses quantized graphs, and Fp32 uses full-precision graphs.</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.
    /// </param>
    /// <param name="voicesDirectory">Directory containing predefined voice .safetensors files.</param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The bundle is missing or cannot be loaded.</exception>
    public PocketTts(
        string modelsDirectory,
        string language = DefaultLanguage,
        PocketTtsPrecision precision = PocketTtsPrecision.Int8,
        OnnxRuntimeOptions? runtimeOptions = null,
        string? voicesDirectory = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelsDirectory);
        ArgumentException.ThrowIfNullOrEmpty(language);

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
                    throw new InvalidDataException(
                        $"'{bosFile}' holds {bos.Data.Length} values, not whole frames of {_bundle.ConditioningDim}.");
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _text.SplitIntoChunks(text);
    }

    /// <summary>
    /// Returns the token IDs the model receives for one text chunk.
    /// </summary>
    public long[] Tokenize(string chunk)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _text.Tokenize(chunk);
    }

    /// <summary>
    /// Encodes 24 kHz mono audio to flat voice embeddings shaped (frames, conditioning dimension).
    /// </summary>
    public float[] EncodeVoice(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrEmpty(voice);

        if (_bundle.PredefinedVoices.Contains(voice))
            return new PocketTtsVoice(PocketTtsState.FromSafeTensors(ResolvePredefinedVoice(voice), _bundle.FlowState));

        if (!File.Exists(voice))
            throw new FileNotFoundException($"Voice '{voice}' is not a predefined voice or an existing file.", voice);

        return Path.GetExtension(voice).Equals(".safetensors", StringComparison.OrdinalIgnoreCase)
            ? new PocketTtsVoice(PocketTtsState.FromSafeTensors(voice, _bundle.FlowState))
            : CreateVoice(AudioFile.ReadWavMono(voice, SampleRate));
    }

    /// <summary>
    /// Prepares a voice from 24 kHz mono reference audio.
    /// </summary>
    public PocketTtsVoice CreateVoice(float[] audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return CreateVoiceFromEmbeddings(EncodeVoice(audio));
    }

    /// <summary>
    /// Prepares a voice from embeddings returned by <see cref="EncodeVoice"/>.
    /// </summary>
    public PocketTtsVoice CreateVoiceFromEmbeddings(float[] embeddings)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(embeddings);
        var depth = _bundle.ConditioningDim;
        if (embeddings.Length == 0 || embeddings.Length % depth != 0)
            throw new ArgumentException($"Embeddings must contain whole frames of {depth} values.", nameof(embeddings));

        var prefix = _bundle.InsertBosBeforeVoice ? _bosBeforeVoice : null;
        var combined = new float[(prefix?.Length ?? 0) + embeddings.Length];
        if (_bundle.CachePositions is { } capacity && combined.Length / depth > capacity)
            throw new ArgumentException(
                $"The voice takes {combined.Length / depth} cache positions, but the model has {capacity}. Use a shorter reference clip.",
                nameof(embeddings));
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
    /// Generates latent frames for <paramref name="text"/> without decoding them. The result holds
    /// <see cref="LatentDim"/> values per frame. Decode it with <see cref="DecodeLatents"/>.
    /// </summary>
    public float[] GenerateLatents(
        string text, PocketTtsVoice voice, PocketTtsGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Validate(text, voice, ref options);
        var random = CreateRandom(options);
        var latents = new List<float>();
        foreach (var chunk in PlanChunks(text, voice, options))
        {
            foreach (var frame in RunFlowChunk(voice.State, chunk, options, random, cancellationToken))
                latents.AddRange(frame);
        }
        return [.. latents];
    }

    /// <summary>
    /// Generates speech for <paramref name="text"/> with a prepared voice. Frames are
    /// decoded on a background task while later frames are generated.
    /// </summary>
    public float[] Generate(
        string text, PocketTtsVoice voice, PocketTtsGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Validate(text, voice, ref options);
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
    /// Generates speech for <paramref name="text"/> with a predefined voice name, a .safetensors
    /// voice state, or a WAV reference clip. The voice is prepared for this call and released after
    /// it.
    /// </summary>
    public float[] Generate(
        string text, string voice, PocketTtsGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var prepared = CreateVoice(voice);
        return Generate(text, prepared, options, cancellationToken);
    }

    /// <summary>
    /// The first predefined voice in the bundle, used when no voice is given.
    /// </summary>
    public string DefaultVoice => _bundle.PredefinedVoices.Length > 0
        ? _bundle.PredefinedVoices[0]
        : throw new InvalidOperationException(
            "This Pocket TTS bundle has no predefined voices. Set PocketTtsGenerationOptions.Voice or PreparedVoice.");

    /// <summary>
    /// Synthesizes speech with <see cref="PocketTtsGenerationOptions.PreparedVoice"/>, then <see
    /// cref="PocketTtsGenerationOptions.Voice"/>, then <see cref="DefaultVoice"/>.
    /// </summary>
    public AudioResult Synthesize(string text, PocketTtsGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        CheckOptions(options);

        var (voice, owned) = ResolveVoice(options);
        try
        {
            return new AudioResult(Generate(text, voice, options, cancellationToken), SampleRate);
        }
        finally
        {
            if (owned)
                voice.Dispose();
        }
    }

    /// <summary>
    /// Streams audio with the adaptive playback buffer of <see cref="GenerateStream"/> and its
    /// default chunk sizes. Voice resolution follows <see cref="Synthesize"/>.
    /// </summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, PocketTtsGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        CheckOptions(options);
        return TtsStreaming.FromSynchronous(() => StreamWithVoice(text, options, cancellationToken), SampleRate, cancellationToken);
    }

    private IEnumerable<float[]> StreamWithVoice(string text, PocketTtsGenerationOptions? options, CancellationToken cancellationToken)
    {
        var (voice, owned) = ResolveVoice(options);
        try
        {
            foreach (var chunk in GenerateStream(text, voice, options, cancellationToken: cancellationToken))
                yield return chunk;
        }
        finally
        {
            if (owned)
                voice.Dispose();
        }
    }

    private (PocketTtsVoice Voice, bool Owned) ResolveVoice(PocketTtsGenerationOptions? options) =>
        options?.PreparedVoice is { } prepared
            ? (prepared, false)
            : (CreateVoice(options?.Voice ?? DefaultVoice), true);

    /// <summary>
    /// Decodes latent frames from <see cref="GenerateLatents"/> to audio, <paramref
    /// name="chunkFrames"/> frames at a time.
    /// </summary>
    public float[] DecodeLatents(float[] latents, int chunkFrames = 15)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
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
    /// Streams audio with an adaptive playback buffer.
    /// </summary>
    public IEnumerable<float[]> GenerateStream(
        string text,
        PocketTtsVoice voice,
        PocketTtsGenerationOptions? options = null,
        int firstChunkFrames = 2,
        double targetBufferSeconds = 0.2,
        int maxChunkFrames = 15,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Validate(text, voice, ref options);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(firstChunkFrames);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxChunkFrames);
        return StreamChunks(
            PlanChunks(text, voice, options), voice, options, firstChunkFrames, targetBufferSeconds, maxChunkFrames, cancellationToken);
    }

    /// <summary>
    /// Releases the inference sessions.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        foreach (var session in _sessions)
            session.Dispose();
        _runOptions.Dispose();
    }

    private IEnumerable<float[]> StreamChunks(
        List<ChunkPlan> chunks, PocketTtsVoice voice, PocketTtsGenerationOptions options,
        int firstChunkFrames, double targetBufferSeconds, int maxChunkFrames, CancellationToken cancellationToken)
    {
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

        var dt = 1f / options.LsdSteps;
        var current = new float[LatentDim];
        Array.Fill(current, float.NaN);
        var noise = new float[LatentDim];
        var noiseScale = options.Temperature > 0 ? Math.Sqrt(options.Temperature) : 0;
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

            for (var j = 0; j < options.LsdSteps; j++)
            {
                sValue[0] = (float)((double)j / options.LsdSteps);
                tValue[0] = (float)((double)j / options.LsdSteps + 1.0 / options.LsdSteps);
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

    private void Validate(string text, PocketTtsVoice voice, [NotNull] ref PocketTtsGenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        ArgumentNullException.ThrowIfNull(voice);
        _ = voice.State;
        options = CheckOptions(options);
    }

    /// <summary>
    /// Checks the option ranges and returns the options, or the defaults when null.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    private static PocketTtsGenerationOptions CheckOptions(PocketTtsGenerationOptions? options)
    {
        options ??= new PocketTtsGenerationOptions();
        // Throws for a disposed voice when the call is made rather than during the generation.
        _ = options.PreparedVoice?.State;
        OptionChecks.NonNegative(options.Temperature, nameof(PocketTtsGenerationOptions.Temperature));
        OptionChecks.Positive(options.LsdSteps, nameof(PocketTtsGenerationOptions.LsdSteps));
        if (options.MaxFrames is { } maxFrames)
            OptionChecks.Positive(maxFrames, nameof(PocketTtsGenerationOptions.MaxFrames));
        if (options.FramesAfterEos is { } framesAfterEos)
            OptionChecks.NonNegative(framesAfterEos, nameof(PocketTtsGenerationOptions.FramesAfterEos));
        return options;
    }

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

    private string ResolveModelFile(string stem, PocketTtsPrecision precision)
    {
        if (precision == PocketTtsPrecision.Int8 && File.Exists(Path.Combine(_bundleDirectory, $"{stem}_int8.onnx")))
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
        return Regex.Replace(language, @"_(\d{4})_(\d{2})(?!\d)", "_$1-$2");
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
}