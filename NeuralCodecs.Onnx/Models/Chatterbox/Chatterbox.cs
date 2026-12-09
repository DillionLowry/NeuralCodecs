using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Sampling;
using NeuralCodecs.Onnx.Text;
using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Chatterbox Text-to-Speech model using ONNX Runtime with support for standard and turbo modes.
/// </summary>
/// <remarks>
/// Chatterbox is a full TTS pipeline that includes:
/// - Speech encoding from reference audio
/// - Text embedding with optional exaggeration
/// - Autoregressive language model token generation
/// - Conditional decoding to audio waveforms
///
/// The model supports two modes:
/// - Standard: the Llama-based model, with exaggeration control
/// - Turbo: the GPT-2-based model, with a two-step decoder
///
/// Both modes sample with temperature, top-k, top-p and min-p when
/// <see cref="SamplingOptions.DoSample"/> is true and decode greedily when it is false.
/// Standard decodes greedily by default, as the reference ONNX script does. Turbo samples by
/// default. See <see cref="DefaultOptions"/>.
/// <para>
/// <see cref="SamplingOptions.Seed"/> fixes the speech tokens, not the audio. The conditional
/// decoder exports contain random operators without a seed, so the samples differ between runs.
/// </para>
/// <para>
/// The sampling order follows the ONNX model card scripts: repetition penalty, then temperature
/// and the filters. The upstream Python Turbo pipeline applies the penalty last, so its sampled
/// tokens differ.
/// </para>
/// <para>
/// Thread safety: an instance is safe for concurrent use. Each generation keeps its own buffers,
/// I/O binding and random number generator, and model steps of different generations run in
/// parallel. <see cref="Dispose"/> may be called while generations run on other threads: it waits
/// for their current model steps, and the generations then fail with
/// <see cref="ObjectDisposedException"/>.
/// </para>
/// </remarks>
public class Chatterbox : ITextToSpeech<ChatterboxGenerationOptions>
{
    // Upstream keeps the first 10 s of the reference (DEC_COND_LEN) for the decoder conditioning.
    // The exports cap their prompt tokens and features at 10 s themselves, but compute the speaker
    // embedding from the whole input.
    private const int MaxReferenceSeconds = 10;

    // The shortest reference at 24 kHz for which the published speech encoders return finite
    // speaker embeddings. Shorter input fails inside the encoder or yields NaN.
    private const int MinReferenceSamples = 1079;

    // The upstream Python Turbo pipeline requires a longer reference than this.
    private const int RecommendedReferenceSeconds = 5;

    private InferenceSession? _speechEncoderSession;
    private InferenceSession? _embedTokensSession;
    private InferenceSession? _languageModelSession;
    private InferenceSession? _conditionalDecoderSession;

    // Null when the instance was built from caller-supplied sessions.
    private readonly OnnxSessionManager? _sessionManager;
    private readonly ChatterboxTokenizer? _tokenizer;
    private readonly ChatterboxConfig _config;
    private readonly bool _ownsSessions;
    private readonly string _speechEncoderPath;
    private readonly string _embedTokensPath;
    private readonly string _languageModelPath;
    private readonly string _conditionalDecoderPath;

    // Every session run enters this guard, and Dispose waits for the runs inside it before it
    // releases the sessions. A run that overlaps Dispose therefore ends with
    // ObjectDisposedException instead of reaching a released session.
    private readonly LifetimeGuard _lifetime = new(typeof(Chatterbox));

    // Null when the instance was built from sessions, so there is no default voice to fall back to.
    private readonly string? _modelDirectory;

    /// <summary>Settings read from the model's config.json.</summary>
    public ChatterboxConfig Config => _config;

    /// <summary>
    /// Gets the model version (Standard or Turbo).
    /// </summary>
    public ChatterboxVersion Version => _config.Version;

    /// <summary>
    /// Gets a value indicating whether this model is running in Turbo mode.
    /// </summary>
    public bool IsTurbo => _config.IsTurbo;

    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => _config.SampleRate;

    /// <summary>
    /// Initializes a new instance of the <see cref="Chatterbox"/> class from a model directory.
    /// </summary>
    /// <param name="modelDirectory">
    /// The directory path containing the Chatterbox model files and configuration.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.
    /// </param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="modelDirectory"/> is null or empty.
    /// </exception>
    /// <exception cref="LoadException">
    /// Thrown when the model directory is not found, a graph or tokenizer.json is missing, the
    /// graphs do not match config.json, or model loading fails.
    /// </exception>
    public Chatterbox(string modelDirectory, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelDirectory))
            throw new ArgumentNullException(nameof(modelDirectory));

        if (!Directory.Exists(modelDirectory))
            throw new LoadException($"Model directory not found: {modelDirectory}", "Chatterbox", modelDirectory);

        try
        {
            _config = ChatterboxConfig.LoadFromDirectory(modelDirectory);
            _modelDirectory = modelDirectory;

            var onnxDir = Path.Combine(modelDirectory, "onnx");
            _speechEncoderPath = Path.Combine(onnxDir, "speech_encoder.onnx");
            _embedTokensPath = Path.Combine(onnxDir, "embed_tokens.onnx");
            _languageModelPath = Path.Combine(onnxDir, "language_model.onnx");
            _conditionalDecoderPath = Path.Combine(onnxDir, "conditional_decoder.onnx");

            var tokenizerPath = Path.Combine(modelDirectory, "tokenizer.json");
            ValidateModelFiles(tokenizerPath);

            _sessionManager = new OnnxSessionManager(runtimeOptions, new OnnxRuntimeOptions
            {
                IntraOpNumThreads = Environment.ProcessorCount
            });

            _ownsSessions = true;

            _speechEncoderSession = _sessionManager.CreateSession(_speechEncoderPath);
            _embedTokensSession = _sessionManager.CreateSession(_embedTokensPath);
            _languageModelSession = _sessionManager.CreateSession(_languageModelPath);
            _conditionalDecoderSession = _sessionManager.CreateSession(_conditionalDecoderPath);

            if (!MatchesVariant(_embedTokensSession, _config))
                throw new LoadException(VariantMismatch(_config), "Chatterbox", modelDirectory);

            _tokenizer = LoadTokenizer(tokenizerPath);
        }
        catch (Exception ex)
        {
            _speechEncoderSession?.Dispose();
            _embedTokensSession?.Dispose();
            _languageModelSession?.Dispose();
            _conditionalDecoderSession?.Dispose();
            _sessionManager?.Dispose();

            if (ex is LoadException) throw;
            throw new LoadException($"Failed to load Chatterbox model: {ex.Message}", ex, "Chatterbox", modelDirectory);
        }
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="Chatterbox"/> class with pre-instantiated ONNX sessions.
    /// </summary>
    /// <param name="speechEncoder">The ONNX session for speech encoding.</param>
    /// <param name="embedTokens">The ONNX session for token embedding.</param>
    /// <param name="languageModel">The ONNX session for language model inference.</param>
    /// <param name="conditionalDecoder">The ONNX session for conditional audio decoding.</param>
    /// <param name="tokenizer">
    /// The tokenizer for text encoding. Without one, every generation method fails.
    /// </param>
    /// <param name="config">The Chatterbox model configuration.</param>
    /// <param name="ownsSessions">Whether this instance disposes the sessions. Defaults to true.</param>
    /// <exception cref="ArgumentNullException">Thrown when required sessions or configuration are null.</exception>
    /// <exception cref="ArgumentException">
    /// <paramref name="embedTokens"/> does not belong to the variant of <paramref name="config"/>.
    /// </exception>
    public Chatterbox(
        InferenceSession speechEncoder,
        InferenceSession embedTokens,
        InferenceSession languageModel,
        InferenceSession conditionalDecoder,
        ChatterboxTokenizer? tokenizer,
        ChatterboxConfig config,
        bool ownsSessions = true)
    {
        _speechEncoderSession = speechEncoder ?? throw new ArgumentNullException(nameof(speechEncoder));
        _embedTokensSession = embedTokens ?? throw new ArgumentNullException(nameof(embedTokens));
        _languageModelSession = languageModel ?? throw new ArgumentNullException(nameof(languageModel));
        _conditionalDecoderSession = conditionalDecoder ?? throw new ArgumentNullException(nameof(conditionalDecoder));
        _tokenizer = tokenizer;
        _config = config ?? throw new ArgumentNullException(nameof(config));

        if (!MatchesVariant(embedTokens, config))
            throw new ArgumentException(VariantMismatch(config), nameof(embedTokens));

        _speechEncoderPath = string.Empty;
        _embedTokensPath = string.Empty;
        _languageModelPath = string.Empty;
        _conditionalDecoderPath = string.Empty;
        _sessionManager = null;
        _ownsSessions = ownsSessions;
    }

    // Standard's embed_tokens takes positions and Turbo's takes only ids.
    private static bool MatchesVariant(InferenceSession embedTokens, ChatterboxConfig config) =>
        embedTokens.InputMetadata.ContainsKey("position_ids") != config.IsTurbo;

    private static string VariantMismatch(ChatterboxConfig config) =>
        $"The embed_tokens graph does not match the {config.Version} configuration. Check that config.json belongs to these graphs.";

    /// <summary>
    /// Validates that the ONNX graphs and tokenizer.json exist in the expected locations.
    /// </summary>
    /// <exception cref="FileNotFoundException">
    /// Thrown when one or more required model files are missing.
    /// </exception>
    private void ValidateModelFiles(string tokenizerPath)
    {
        var requiredFiles = new[] { _speechEncoderPath, _embedTokensPath, _languageModelPath, _conditionalDecoderPath, tokenizerPath };
        var missingFiles = requiredFiles.Where(file => !File.Exists(file)).ToArray();

        if (missingFiles.Any())
            throw new FileNotFoundException($"Missing required model files: {string.Join(", ", missingFiles)}");
    }

    /// <summary>
    /// Loads tokenizer.json.
    /// </summary>
    /// <exception cref="LoadException">The file could not be loaded.</exception>
    private static ChatterboxTokenizer LoadTokenizer(string tokenizerPath)
    {
        try
        {
            return new ChatterboxTokenizer(tokenizerPath);
        }
        catch (Exception ex)
        {
            throw new LoadException($"Failed to load Chatterbox tokenizer from {tokenizerPath}: {ex.Message}", ex,
                "Chatterbox-Tokenizer", tokenizerPath);
        }
    }

    #region Speech Generation

    /// <summary>
    /// Default generation settings of this model, which differ between Standard and Turbo. Unset
    /// values in the options passed to a generation method are taken from here.
    /// </summary>
    public ChatterboxGenerationOptions DefaultOptions =>
        IsTurbo ? ChatterboxGenerationOptions.TurboDefaults : ChatterboxGenerationOptions.StandardDefaults;

    /// <summary>
    /// Checks the text and options and returns the options merged with <see cref="DefaultOptions"/>.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The instance was disposed.</exception>
    /// <exception cref="ArgumentException">The text is empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    private ChatterboxGenerationOptions Resolve(string text, ChatterboxGenerationOptions? options)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = (options ?? new()).WithDefaults(DefaultOptions);
        merged.Validate(_config);
        return merged;
    }

    /// <summary>
    /// Generates speech. The voice is <see cref="ChatterboxGenerationOptions.TargetVoicePath"/>,
    /// or default_voice.wav in the model directory when it is not set.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// The text is empty, or too long for the model's positions together with <see
    /// cref="ChatterboxGenerationOptions.MaxNewTokens"/>, or the reference voice is too short to
    /// encode.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="FileNotFoundException">The reference voice file does not exist.</exception>
    /// <exception cref="ObjectDisposedException">The instance was disposed.</exception>
    /// <exception cref="CodecException">Speech generation failed.</exception>
    public AudioResult Generate(string text, ChatterboxGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var merged = Resolve(text, options);
        return Guard("speech generation", CodecOperation.Encoding, () =>
        {
            var inputIds = EncodeText(text);
            var voice = PrepareVoice(merged);
            return Synthesize(inputIds, voice, merged, cancellationToken);
        });
    }

    /// <summary>
    /// Generates speech tokens for one prompt and decodes them. Decoder failures are reported as
    /// <see cref="CodecOperation.Decoding"/>.
    /// </summary>
    private AudioResult Synthesize(long[] inputIds, VoiceConditioning voice, ChatterboxGenerationOptions options, CancellationToken cancellationToken)
    {
        var speechTokens = GenerateSpeechTokens(inputIds, voice, options, cancellationToken, out bool reachedLimit);
        var audio = Guard("decoding", CodecOperation.Decoding, () => DecodeToAudio(speechTokens, voice, options));
        return new AudioResult(audio, SampleRate) { ReachedLengthLimit = reachedLimit };
    }

    /// <summary>
    /// Streams one result per sentence group. Chatterbox decodes whole utterances, so each group is
    /// generated separately. The call checks that the reference voice file exists. The file is read
    /// and encoded once, for the first group.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// The text is empty, or no voice is set on an instance created from sessions. A reference
    /// voice that is too short to encode is reported during enumeration.
    /// </exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="FileNotFoundException">The reference voice file does not exist.</exception>
    /// <exception cref="ObjectDisposedException">The instance was disposed.</exception>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(string text, ChatterboxGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var merged = Resolve(text, options);
        _ = LocateVoice(merged);

        // The chunks run one after another, so the lazily set conditioning needs no lock.
        VoiceConditioning? voice = null;
        return TtsStreaming.PerChunk(
            TextChunker.ChunkText(text, StreamChunkCharacters),
            (chunk, token) =>
            {
                _lifetime.ThrowIfDisposed();
                return Guard("speech generation", CodecOperation.Encoding, () =>
                {
                    var inputIds = EncodeText(chunk);
                    voice ??= PrepareVoice(merged);
                    return Synthesize(inputIds, voice, merged, token);
                });
            },
            cancellationToken);
    }

    // About one or two sentences, which keeps the first chunk's latency low.
    private const int StreamChunkCharacters = 300;

    /// <summary>
    /// Generates speech tokens without running the conditional decoder. The voice is chosen as in
    /// <see cref="Generate"/>.
    /// </summary>
    /// <returns>
    /// The tokens that would be passed to the decoder: the reference voice's prompt tokens, then
    /// the generated speech tokens, then three silence tokens for Turbo.
    /// </returns>
    public long[] GenerateTokens(
        string text,
        ChatterboxGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var merged = Resolve(text, options);
        return Guard("token generation", CodecOperation.Encoding, () =>
        {
            var inputIds = EncodeText(text);
            var voice = PrepareVoice(merged);
            return GenerateSpeechTokens(inputIds, voice, merged, cancellationToken, out _);
        });
    }

    /// <summary>
    /// Runs one generation step and wraps unexpected failures in <see cref="CodecException"/>
    /// tagged with <paramref name="codecOperation"/>. Invalid arguments, a missing voice file,
    /// cancellation and disposal pass through.
    /// </summary>
    private static T Guard<T>(string operation, CodecOperation codecOperation, Func<T> run)
    {
        try
        {
            return run();
        }
        catch (Exception ex) when (ex is not (CodecException or OperationCanceledException or ArgumentException
            or ObjectDisposedException or FileNotFoundException))
        {
            throw new CodecException($"Error during {operation}: {ex.Message}", "Chatterbox", codecOperation, innerException: ex);
        }
    }

    #endregion Speech Generation

    #region Core Inference Pipeline

    /// <summary>
    /// Speech encoder outputs for one reference voice. They do not depend on the text, so a stream
    /// reuses them for every chunk.
    /// </summary>
    private sealed record VoiceConditioning(
        float[,,] ConditioningEmbeds,
        long[] PromptTokens,
        float[,] SpeakerEmbeddings,
        float[,,] SpeakerFeatures);

    private long[] EncodeText(string text)
    {
        if (_tokenizer == null)
        {
            throw new InvalidOperationException("Chatterbox has no tokenizer: none was passed to the constructor.");
        }

        return _tokenizer.EncodeForGeneration(text);
    }

    /// <summary>
    /// Returns the path of the reference voice: <see
    /// cref="ChatterboxGenerationOptions.TargetVoicePath"/>, or default_voice.wav in the model
    /// directory when it is not set. The file is not read.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// No voice is set, and the instance has no model directory to take the default from.
    /// </exception>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    private string LocateVoice(ChatterboxGenerationOptions options)
    {
        var targetVoicePath = options.TargetVoicePath;
        if (string.IsNullOrEmpty(targetVoicePath))
        {
            if (_modelDirectory is null)
            {
                throw new ArgumentException(
                    "No target voice was given, and this instance was created from sessions, so it has no default_voice.wav. " +
                    "Set ChatterboxGenerationOptions.TargetVoicePath.", nameof(options));
            }

            targetVoicePath = Path.Combine(_modelDirectory, "default_voice.wav");
        }

        if (!File.Exists(targetVoicePath))
            throw new FileNotFoundException($"Target voice file not found: {targetVoicePath}", targetVoicePath);

        return targetVoicePath;
    }

    /// <summary>
    /// Loads a reference voice and runs the speech encoder on it.
    /// </summary>
    /// <param name="options">
    /// Merged options. <see cref="ChatterboxGenerationOptions.TargetVoicePath"/> selects the voice,
    /// and default_voice.wav is used when it is not set.
    /// </param>
    /// <remarks>
    /// The audio is resampled to the model's sample rate and mixed to mono. Loudness is measured on
    /// the whole file, then the first 10 seconds are kept, in the order upstream uses. A silent
    /// reference or one under 5 seconds is encoded, and a trace warning reports it.
    /// </remarks>
    /// <exception cref="FileNotFoundException">Thrown when the target voice file is not found.</exception>
    /// <exception cref="ArgumentException">The audio is too short to encode.</exception>
    private VoiceConditioning PrepareVoice(ChatterboxGenerationOptions options)
    {
        var targetVoicePath = LocateVoice(options);

        var samples = AudioFile.Load(targetVoicePath, _config.SampleRate);
        if (samples.Length < MinReferenceSamples)
        {
            throw new ArgumentException(
                $"The reference voice {targetVoicePath} is too short: it has {samples.Length} samples at {_config.SampleRate} Hz, " +
                $"and the speech encoder needs at least {MinReferenceSamples}.", nameof(options));
        }

        if (samples.Length <= (long)RecommendedReferenceSeconds * _config.SampleRate)
        {
            Trace.TraceWarning(
                $"Chatterbox reference voice is {samples.Length / (double)_config.SampleRate:F1} s long. " +
                $"Cloning quality is poor for references of {RecommendedReferenceSeconds} s or less.");
        }

        if (!samples.AsSpan().ContainsAnyExcept(0f))
        {
            Trace.TraceWarning("Chatterbox reference voice is silent.");
        }
        else if (OptionChecks.Required(options.NormalizeLoudness)
            && Loudness.Normalize(samples, _config.SampleRate, OptionChecks.Required(options.TargetLoudnessLufs)) == 1f)
        {
            Trace.TraceWarning("Chatterbox could not measure the reference voice loudness, so it was not normalized.");
        }

        var length = (int)Math.Min(samples.Length, (long)MaxReferenceSeconds * _config.SampleRate);
        var audioValues = new float[1, length];
        Buffer.BlockCopy(samples, 0, audioValues, 0, length * sizeof(float));

        return RunSpeechEncoder(audioValues);
    }

    /// <summary>
    /// Generates speech tokens for a prompt and returns the tokens the decoder takes: the voice's
    /// prompt tokens, the generated tokens without the stop token and anything outside the speech
    /// vocabulary, and for Turbo three silence tokens.
    /// </summary>
    private long[] GenerateSpeechTokens(
        long[] inputIds,
        VoiceConditioning voice,
        ChatterboxGenerationOptions options,
        CancellationToken cancellationToken,
        out bool reachedLimit)
    {
        var maxNewTokens = OptionChecks.Required(options.MaxNewTokens);
        var minNewTokens = OptionChecks.Required(options.MinNewTokens);
        var doSample = OptionChecks.Required(options.DoSample);
        var temperature = OptionChecks.Required(options.Temperature);
        var topK = OptionChecks.Required(options.TopK);
        var topP = OptionChecks.Required(options.TopP);
        var minP = OptionChecks.Required(options.MinP);

        var conditioningLength = voice.ConditioningEmbeds.GetLength(1);
        CheckContextLength(inputIds, conditioningLength, maxNewTokens);

        var repetitionPenaltyProcessor = new RepetitionPenaltyLogitsProcessor(OptionChecks.Required(options.RepetitionPenalty));
        var generatedTokens = new List<long>(maxNewTokens + 1) { _config.StartSpeechToken };
        var random = options.Seed is int seed ? new Random(seed) : Random.Shared;
        var sampling = new RowBuffers();

        using var embedder = new TokenEmbedder(this, OptionChecks.Required(options.Exaggeration));
        using var languageModel = new LanguageModelRunner(this);

        // The first step runs the voice conditioning followed by the whole prompt.
        var promptEmbeds = embedder.EmbedPrompt(inputIds, IsTurbo ? null : CalculatePositionIds(inputIds));
        using var firstEmbeds = CreateOrtValue(ConcatenateAlongDim1(voice.ConditioningEmbeds, promptEmbeds));
        var attentionLength = conditioningLength + promptEmbeds.GetLength(1);

        // The mask grows by one per step, so it is allocated once at its final length.
        var attentionMask = new long[attentionLength + maxNewTokens];
        attentionMask.AsSpan().Fill(1);

        // Turbo passes positions to the language model. Standard's embeddings carry them instead.
        long[]? firstPositions = null;
        if (IsTurbo)
        {
            firstPositions = new long[attentionLength];
            for (int p = 0; p < firstPositions.Length; p++)
                firstPositions[p] = p;
        }

        for (int i = 0; i < maxNewTokens; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            float[] logits;
            var mask = attentionMask.AsMemory(0, attentionLength);
            if (i == 0)
            {
                logits = languageModel.RunPrompt(firstEmbeds, mask, firstPositions);
            }
            else
            {
                // Standard embeds the token generated at step i - 1 at speech position i, as the
                // reference does. Turbo positions continue after the prompt.
                var embeds = embedder.EmbedToken(generatedTokens[^1], i);
                logits = languageModel.RunStep(embeds, mask, IsTurbo ? attentionLength - 1 : null);
            }

            repetitionPenaltyProcessor.Apply(CollectionsMarshal.AsSpan(generatedTokens), logits);

            // MinNewTokens: the stop token cannot be chosen before enough tokens exist.
            if (i < minNewTokens && (ulong)_config.StopSpeechToken < (ulong)logits.Length)
                logits[(int)_config.StopSpeechToken] = float.NegativeInfinity;

            long nextToken;
            if (doSample)
            {
                LogitsFilters.ApplyTemperature(logits, temperature);
                LogitsFilters.ApplyTopK(logits, topK, sampling);
                LogitsFilters.ApplyTopP(logits, topP, sampling);
                LogitsFilters.ApplyMinP(logits, minP);
                nextToken = LogitsFilters.SampleMultinomial(logits, random, sampling)
                    ?? throw new CodecException(
                        $"Cannot sample a token: the maximum logit is {TensorPrimitives.Max(logits)} after filtering.",
                        "Chatterbox", CodecOperation.Encoding);
            }
            else
            {
                nextToken = TensorPrimitives.IndexOfMax(logits);
            }

            generatedTokens.Add(nextToken);

            if (nextToken == _config.StopSpeechToken)
                break;

            attentionLength++;
        }

        // The first entry is the start token, which is not generated.
        reachedLimit = GenerationLimit.WarnIfReached(
            "Chatterbox", CollectionsMarshal.AsSpan(generatedTokens)[1..], maxNewTokens, _config.StopSpeechToken);

        return BuildDecoderTokens(CollectionsMarshal.AsSpan(generatedTokens), voice.PromptTokens, _config);
    }

    /// <summary>
    /// Rejects a prompt that does not leave room for <paramref name="maxNewTokens"/> steps.
    /// </summary>
    /// <remarks>
    /// Step 0 takes the voice conditioning and the prompt; step i feeds one more token, so the last
    /// step reaches position <c>conditioning + prompt + maxNewTokens - 2</c>. Standard's text
    /// positions come from a learned table of <see cref="ChatterboxConfig.TextPositionEmbeddings"/>
    /// rows. The speech table is checked when the options are validated.
    /// </remarks>
    /// <exception cref="ArgumentException">The text is too long.</exception>
    private void CheckContextLength(long[] inputIds, int conditioningLength, int maxNewTokens)
    {
        if (!IsTurbo && _config.TextPositionEmbeddings > 0)
        {
            var maxTextPosition = MaxTextPosition(inputIds);
            if (maxTextPosition >= _config.TextPositionEmbeddings)
            {
                throw new ArgumentException(
                    $"The text is too long: it needs {maxTextPosition + 1} text positions, and the model has {_config.TextPositionEmbeddings}. " +
                    "Split it into shorter requests.", "text");
            }
        }

        var promptLength = (long)conditioningLength + inputIds.Length;
        var needed = promptLength + maxNewTokens - 1;
        if (needed > _config.MaxPositionEmbeddings)
        {
            throw new ArgumentException(
                $"The prompt ({promptLength} positions, {conditioningLength} of them for the voice) and MaxNewTokens ({maxNewTokens}) " +
                $"need {needed} positions, and the model has {_config.MaxPositionEmbeddings}. Shorten the text or lower MaxNewTokens.", "text");
        }
    }

    /// <summary>
    /// Decodes speech tokens to an audio waveform with the conditional decoder.
    /// </summary>
    /// <param name="speechTokens">The tokens from <see cref="GenerateSpeechTokens"/>.</param>
    /// <param name="voice">The reference voice's speaker embeddings and features.</param>
    /// <param name="options">Generation options including CFM timesteps.</param>
    /// <returns>A 1D array of audio samples.</returns>
    /// <remarks>
    /// For exports that take <c>n_timesteps</c>, the decoder uses
    /// <see cref="ChatterboxGenerationOptions.CfmSteps"/> steps. The published Standard and Turbo
    /// exports have no such input and bake the timestep schedule into the graph.
    /// </remarks>
    private float[] DecodeToAudio(long[] speechTokens, VoiceConditioning voice, ChatterboxGenerationOptions options)
    {
        using var tokens = OrtValue.CreateTensorValueFromMemory(speechTokens, [1, speechTokens.Length]);
        using var embeddings = CreateOrtValue(voice.SpeakerEmbeddings);
        using var features = CreateOrtValue(voice.SpeakerFeatures);
        using var timesteps = CreateOrtValue(OptionChecks.Required(options.CfmSteps));

        return RunSession(() => _conditionalDecoderSession, session =>
        {
            var inputs = new Dictionary<string, OrtValue>
            {
                ["speech_tokens"] = tokens,
                ["speaker_embeddings"] = embeddings,
                ["speaker_features"] = features
            };
            if (session.InputMetadata.ContainsKey("n_timesteps"))
                inputs["n_timesteps"] = timesteps;
            return inputs;
        }, outputs => Squeeze(ToFloat2D(outputs[0])));
    }

    #endregion Core Inference Pipeline

    #region ONNX Session Runners

    /// <summary>
    /// Runs the speech_encoder session to extract speaker embeddings and conditioning from audio.
    /// </summary>
    /// <param name="audioValues">The input audio samples of shape [1, audioSamples].</param>
    private VoiceConditioning RunSpeechEncoder(float[,] audioValues)
    {
        using var audio = CreateOrtValue(audioValues);
        return RunSession(() => _speechEncoderSession, _ => new Dictionary<string, OrtValue> { ["audio_values"] = audio },
            outputs => new VoiceConditioning(
                ToFloat3D(outputs[0]),
                Flatten(ToLong2D(outputs[1])),
                ToFloat2D(outputs[2]),
                ToFloat3D(outputs[3])));
    }

    /// <summary>
    /// Runs a session inside the lifetime guard and converts its outputs before they are disposed.
    /// </summary>
    /// <param name="selectSession">Reads the session field. It is called after the disposal check.</param>
    /// <param name="buildInputs">Builds the inputs, which stay owned by the caller.</param>
    /// <param name="convert">Converts the outputs, in the session's output order.</param>
    private T RunSession<T>(
        Func<InferenceSession?> selectSession,
        Func<InferenceSession, Dictionary<string, OrtValue>> buildInputs,
        Func<IReadOnlyList<OrtValue>, T> convert)
    {
        using (_lifetime.Enter())
        {
            var session = selectSession()!;

            // Keep RunOptions rooted for the native call. A temporary object can be finalized mid-run.
            using var runOptions = new RunOptions();
            using var outputs = session.Run(runOptions, buildInputs(session), session.OutputNames);
            return convert([.. outputs]);
        }
    }

    /// <summary>
    /// Runs the embed_tokens session: once for the prompt, then one token per step into buffers
    /// that are reused for the whole generation.
    /// </summary>
    private sealed class TokenEmbedder : IDisposable
    {
        private readonly Chatterbox _owner;
        private readonly bool _hasPositions;
        private readonly string[] _outputNames;
        private readonly long[] _token = new long[1];
        private readonly long[] _position = new long[1];
        private readonly float[] _exaggeration;
        private readonly OrtValue _tokenValue;
        private readonly OrtValue _positionValue;
        private readonly OrtValue _exaggerationValue;
        private readonly OrtValue _embeddingValue;
        private readonly string[] _inputNames;
        private readonly OrtValue[] _inputValues;
        private readonly OrtValue[] _outputValues;
        private readonly RunOptions _runOptions = new();

        public TokenEmbedder(Chatterbox owner, float exaggeration)
        {
            _owner = owner;
            // Standard's export takes positions and an exaggeration value. Turbo's takes only ids.
            _hasPositions = !owner.IsTurbo;
            _exaggeration = [exaggeration];

            int hiddenSize;
            using (owner._lifetime.Enter())
            {
                var session = owner._embedTokensSession!;
                _outputNames = [session.OutputNames[0]];
                var lastDimension = session.OutputMetadata[_outputNames[0]].Dimensions[^1];
                hiddenSize = lastDimension > 0 ? lastDimension : owner._config.HiddenSize;
            }

            _tokenValue = OrtValue.CreateTensorValueFromMemory(_token, [1, 1]);
            _positionValue = OrtValue.CreateTensorValueFromMemory(_position, [1, 1]);
            _exaggerationValue = OrtValue.CreateTensorValueFromMemory(_exaggeration, [1]);
            _embeddingValue = OrtValue.CreateTensorValueFromMemory(new float[hiddenSize], [1, 1, hiddenSize]);
            _outputValues = [_embeddingValue];

            if (_hasPositions)
            {
                _inputNames = ["input_ids", "position_ids", "exaggeration"];
                _inputValues = [_tokenValue, _positionValue, _exaggerationValue];
            }
            else
            {
                _inputNames = ["input_ids"];
                _inputValues = [_tokenValue];
            }
        }

        /// <summary>Embeds the whole prompt, of shape [1, tokens, hidden].</summary>
        public float[,,] EmbedPrompt(long[] inputIds, long[]? positionIds)
        {
            using var ids = OrtValue.CreateTensorValueFromMemory(inputIds, [1, inputIds.Length]);
            using var positions = positionIds is null ? null : OrtValue.CreateTensorValueFromMemory(positionIds, [1, positionIds.Length]);

            return _owner.RunSession(() => _owner._embedTokensSession, _ =>
            {
                var inputs = new Dictionary<string, OrtValue> { ["input_ids"] = ids };
                if (_hasPositions)
                {
                    inputs["position_ids"] = positions!;
                    inputs["exaggeration"] = _exaggerationValue;
                }
                return inputs;
            }, outputs => ToFloat3D(outputs[0]));
        }

        /// <summary>
        /// Embeds one token at a speech position (Standard; Turbo ignores it).
        /// </summary>
        /// <returns>A value owned by this embedder, overwritten by the next call.</returns>
        public OrtValue EmbedToken(long token, long position)
        {
            _token[0] = token;
            _position[0] = position;

            using (_owner._lifetime.Enter())
            {
                _owner._embedTokensSession!.Run(_runOptions, _inputNames, _inputValues, _outputNames, _outputValues);
            }

            return _embeddingValue;
        }

        public void Dispose()
        {
            _tokenValue.Dispose();
            _positionValue.Dispose();
            _exaggerationValue.Dispose();
            _embeddingValue.Dispose();
            _runOptions.Dispose();
        }
    }

    /// <summary>
    /// Runs the language model step by step with its outputs bound to CPU memory.
    /// </summary>
    /// <remarks>
    /// The present tensors are bound as the next step's past inputs, and only the last-position
    /// logits are copied out. The cache stays in CPU memory on purpose. With this export, binding
    /// it to CUDA memory made each decode step about twice as slow (15.8 s against 7.7 s for 9.8 s
    /// of audio on an RTX 3090). ONNX Runtime reports Memcpy nodes for this graph, so part of it
    /// runs on the CPU, and a device-resident cache likely adds copies rather than removing them.
    /// </remarks>
    private sealed class LanguageModelRunner : IDisposable
    {
        private const string EmbedsInput = "inputs_embeds";
        private const string MaskInput = "attention_mask";
        private const string PositionInput = "position_ids";

        private readonly Chatterbox _owner;
        private readonly OrtIoBinding? _binding;
        private readonly RunOptions _runOptions = new();
        private readonly OrtMemoryInfo _cpuMemory = new("Cpu", OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);
        private readonly long[] _position = new long[1];
        private readonly OrtValue _positionValue;
        private readonly string _logitsOutput = string.Empty;
        private readonly string[] _presentOutputs = [];
        private readonly string[] _pastInputs = [];
        private readonly OrtValue?[] _cache = [];
        private float[] _logits = [];

        public LanguageModelRunner(Chatterbox owner)
        {
            _owner = owner;
            _positionValue = OrtValue.CreateTensorValueFromMemory(_position, [1, 1]);

            try
            {
                using (owner._lifetime.Enter())
                {
                    var session = owner._languageModelSession!;

                    _logitsOutput = session.OutputNames[0];
                    _presentOutputs = [.. session.OutputNames.Skip(1)];
                    _pastInputs = [.. _presentOutputs.Select(name => name.Replace("present", "past_key_values"))];
                    _cache = new OrtValue?[_pastInputs.Length];

                    // The first step starts from an empty cache of shape [1, heads, 0, headDim].
                    for (int i = 0; i < _pastInputs.Length; i++)
                    {
                        var metadata = session.InputMetadata[_pastInputs[i]];
                        var shape = metadata.Dimensions.Select(d => d < 0 ? 0L : d).ToArray();
                        shape[0] = 1;
                        _cache[i] = OrtValue.CreateAllocatedTensorValue(OrtAllocator.DefaultInstance, metadata.ElementDataType, shape);
                    }

                    _binding = session.CreateIoBinding();
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        /// <summary>
        /// Runs the first step over the conditioning and prompt embeddings.
        /// </summary>
        /// <param name="inputsEmbeds">Embeddings of shape [1, length, hidden].</param>
        /// <param name="attentionMask">Ones for every position so far, this step included.</param>
        /// <param name="positionIds">Positions for exports that take them, or null.</param>
        /// <returns>A buffer owned by this runner, overwritten by the next call.</returns>
        public float[] RunPrompt(OrtValue inputsEmbeds, Memory<long> attentionMask, long[]? positionIds)
        {
            using var positions = positionIds is null ? null : OrtValue.CreateTensorValueFromMemory(positionIds, [1, positionIds.Length]);
            return Run(inputsEmbeds, attentionMask, positions);
        }

        /// <summary>
        /// Runs one step for a single token embedding.
        /// </summary>
        /// <param name="inputsEmbeds">The token's embedding, of shape [1, 1, hidden].</param>
        /// <param name="attentionMask">Ones for every position so far, this step included.</param>
        /// <param name="position">The token's position for exports that take positions, or null.</param>
        /// <returns>A buffer owned by this runner, overwritten by the next call.</returns>
        public float[] RunStep(OrtValue inputsEmbeds, Memory<long> attentionMask, long? position)
        {
            if (position is long value)
                _position[0] = value;
            return Run(inputsEmbeds, attentionMask, position is null ? null : _positionValue);
        }

        private float[] Run(OrtValue inputsEmbeds, Memory<long> attentionMask, OrtValue? positions)
        {
            var binding = _binding!;
            using var mask = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, attentionMask, [1, attentionMask.Length]);

            IDisposableReadOnlyCollection<OrtValue> outputs;
            using (_owner._lifetime.Enter())
            {

                binding.ClearBoundInputs();
                binding.ClearBoundOutputs();
                binding.BindInput(EmbedsInput, inputsEmbeds);
                binding.BindInput(MaskInput, mask);
                if (positions is not null)
                    binding.BindInput(PositionInput, positions);
                for (int i = 0; i < _pastInputs.Length; i++)
                    binding.BindInput(_pastInputs[i], _cache[i]!);

                binding.BindOutputToDevice(_logitsOutput, _cpuMemory);
                foreach (var name in _presentOutputs)
                    binding.BindOutputToDevice(name, _cpuMemory);

                binding.SynchronizeBoundInputs();
                outputs = _owner._languageModelSession!.RunWithBoundResults(_runOptions, binding);
                binding.SynchronizeBoundOutputs();
            }

            // Outputs follow the binding order: logits, then each present tensor. The present
            // tensors become the cache, so the collection itself is not disposed.
            int index = -1;
            try
            {
                foreach (var output in outputs)
                {
                    if (index < 0)
                    {
                        using (output)
                        {
                            var vocabSize = (int)output.GetTensorTypeAndShape().Shape[^1];
                            if (_logits.Length != vocabSize)
                                _logits = new float[vocabSize];
                            output.GetTensorDataAsSpan<float>()[^vocabSize..].CopyTo(_logits);
                        }
                    }
                    else
                    {
                        _cache[index]?.Dispose();
                        _cache[index] = output;
                    }
                    index++;
                }
            }
            catch
            {
                // The first output (logits) is disposed by its own using block.
                foreach (var output in outputs.Skip(Math.Max(index + 1, 1)))
                    output.Dispose();
                throw;
            }

            return _logits;
        }

        // The binding and cache only hold tensors, so releasing them after the session is safe.
        public void Dispose()
        {
            for (int i = 0; i < _cache.Length; i++)
            {
                _cache[i]?.Dispose();
                _cache[i] = null;
            }
            _binding?.Dispose();
            _positionValue.Dispose();
            _cpuMemory.Dispose();
            _runOptions.Dispose();
        }
    }

    #endregion ONNX Session Runners

    #region Tensor Operations

    /// <summary>
    /// Calculates position IDs for position-aware embeddings: speech tokens take position 0 and
    /// every other token its index minus one, as in the reference script.
    /// </summary>
    private long[] CalculatePositionIds(long[] inputIds)
    {
        var result = new long[inputIds.Length];
        for (int j = 0; j < inputIds.Length; j++)
            result[j] = inputIds[j] >= _config.StartSpeechToken ? 0 : j - 1;
        return result;
    }

    /// <summary>
    /// Returns the largest text position <see cref="CalculatePositionIds"/> gives, or -1 when the
    /// prompt has no text token.
    /// </summary>
    private long MaxTextPosition(long[] inputIds)
    {
        long max = -1;
        for (int j = 0; j < inputIds.Length; j++)
        {
            if (inputIds[j] < _config.StartSpeechToken)
                max = Math.Max(max, j - 1);
        }
        return max;
    }

    /// <summary>
    /// Concatenates two 3D arrays along the second dimension (sequence dimension).
    /// </summary>
    /// <param name="a">First 3D array of shape [batch, seqA, hidden].</param>
    /// <param name="b">Second 3D array of shape [batch, seqB, hidden].</param>
    /// <returns>Concatenated array of shape [batch, seqA + seqB, hidden].</returns>
    private static float[,,] ConcatenateAlongDim1(float[,,] a, float[,,] b)
    {
        var batch = Math.Max(a.GetLength(0), b.GetLength(0));
        var aSeq = a.GetLength(1);
        var bSeq = b.GetLength(1);
        var hidden = a.GetLength(2);
        var result = new float[batch, aSeq + bSeq, hidden];

        for (int i = 0; i < batch; i++)
        {
            for (int j = 0; j < aSeq; j++)
            {
                for (int k = 0; k < hidden; k++)
                {
                    result[i, j, k] = i < a.GetLength(0) ? a[i, j, k] : 0f;
                }
            }
            for (int j = 0; j < bSeq; j++)
            {
                for (int k = 0; k < hidden; k++)
                {
                    result[i, aSeq + j, k] = i < b.GetLength(0) ? b[i, j, k] : 0f;
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Builds the decoder input from the voice's prompt tokens and the generated tokens.
    /// </summary>
    /// <param name="generatedTokens">All generated tokens, starting with the start token.</param>
    /// <param name="promptTokens">The voice's prompt tokens.</param>
    /// <param name="config">The model's special tokens and variant.</param>
    /// <remarks>
    /// Skips the start token at index 0 and stops at the stop token. Tokens outside the speech
    /// vocabulary (StartSpeechToken and above, which the language model can still produce) are
    /// dropped, as the upstream Python pipelines do. The ONNX model card scripts do not filter
    /// them. Turbo gets three silence tokens at the end.
    /// </remarks>
    internal static long[] BuildDecoderTokens(ReadOnlySpan<long> generatedTokens, long[] promptTokens, ChatterboxConfig config)
    {
        var speech = generatedTokens[1..];
        var stop = speech.IndexOf(config.StopSpeechToken);
        if (stop >= 0)
            speech = speech[..stop];

        var tokens = new List<long>(promptTokens.Length + speech.Length + 3);
        foreach (var token in promptTokens)
        {
            if (token < config.StartSpeechToken)
                tokens.Add(token);
        }
        foreach (var token in speech)
        {
            if (token < config.StartSpeechToken)
                tokens.Add(token);
        }

        // The decoder needs at least one token.
        if (tokens.Count == 0)
            tokens.Add(0);

        if (config.IsTurbo)
        {
            tokens.Add(config.SilenceToken);
            tokens.Add(config.SilenceToken);
            tokens.Add(config.SilenceToken);
        }

        return [.. tokens];
    }

    /// <summary>
    /// Converts a 2D array to a 1D array by removing the batch dimension.
    /// </summary>
    /// <param name="array">2D array of shape [1, length].</param>
    /// <returns>1D array of shape [length].</returns>
    private static float[] Squeeze(float[,] array)
    {
        var cols = array.GetLength(1);
        var result = new float[cols];
        for (int i = 0; i < cols; i++)
        {
            result[i] = array[0, i];
        }
        return result;
    }

    /// <summary>
    /// Returns the first row of a [1, length] array.
    /// </summary>
    private static long[] Flatten(long[,] array)
    {
        var result = new long[array.GetLength(1)];
        for (int i = 0; i < result.Length; i++)
            result[i] = array[0, i];
        return result;
    }

    #endregion Tensor Operations

    #region OrtValue Helpers

    /// <summary>
    /// Creates an OrtValue tensor from a 2D float array.
    /// </summary>
    /// <param name="array">2D array to convert.</param>
    /// <returns>OrtValue tensor with shape [dim0, dim1].</returns>
    private static OrtValue CreateOrtValue(float[,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var flat = new float[dim0 * dim1];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(float));
        return OrtValue.CreateTensorValueFromMemory(flat, [dim0, dim1]);
    }

    /// <summary>
    /// Creates an OrtValue tensor from a 3D float array.
    /// </summary>
    /// <param name="array">3D array to convert.</param>
    /// <returns>OrtValue tensor with shape [dim0, dim1, dim2].</returns>
    private static OrtValue CreateOrtValue(float[,,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var dim2 = array.GetLength(2);
        var flat = new float[dim0 * dim1 * dim2];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(float));
        return OrtValue.CreateTensorValueFromMemory(flat, [dim0, dim1, dim2]);
    }

    /// <summary>
    /// Creates an OrtValue tensor from a scalar integer value.
    /// </summary>
    /// <param name="value">Integer value to wrap.</param>
    /// <returns>OrtValue tensor with shape [1].</returns>
    private static OrtValue CreateOrtValue(int value)
    {
        return OrtValue.CreateTensorValueFromMemory([value], [1]);
    }

    /// <summary>
    /// Converts an OrtValue tensor to a 3D float array.
    /// </summary>
    /// <param name="value">OrtValue tensor to convert.</param>
    /// <returns>3D float array of shape [dim0, dim1, dim2].</returns>
    /// <remarks>Handles tensors of shape [d0, d1, d2] or expands 2D tensors to 3D.</remarks>
    private static float[,,] ToFloat3D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<float>();

        if (shape.Length == 3)
        {
            var result = new float[shape[0], shape[1], shape[2]];
            CopyToArray(data, result);
            return result;
        }
        else if (shape.Length == 2)
        {
            var result = new float[1, shape[0], shape[1]];
            CopyToArray(data, result);
            return result;
        }

        throw new InvalidOperationException($"Cannot convert an output of shape [{string.Join(", ", shape)}] to 3D.");
    }

    /// <summary>
    /// Converts an OrtValue tensor to a 2D float array.
    /// </summary>
    /// <param name="value">OrtValue tensor to convert.</param>
    /// <returns>2D float array of shape [dim0, dim1].</returns>
    /// <remarks>
    /// Handles tensors of shapes [length], [d0, d1], or [d0, d1, d2] (flattening first two dims).
    /// </remarks>
    private static float[,] ToFloat2D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<float>();

        float[,] result = shape.Length switch
        {
            1 => new float[1, shape[0]],
            2 => new float[shape[0], shape[1]],
            3 => new float[shape[0] * shape[1], shape[2]],
            _ => throw new InvalidOperationException($"Unsupported output shape: [{string.Join(", ", shape)}]")
        };
        CopyToArray(data, result);
        return result;
    }

    /// <summary>
    /// Converts an OrtValue tensor to a 2D long array.
    /// </summary>
    /// <param name="value">OrtValue tensor to convert.</param>
    /// <returns>2D long array of shape [dim0, dim1].</returns>
    /// <remarks>Handles tensors of shapes [length] or [d0, d1].</remarks>
    private static long[,] ToLong2D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<long>();

        long[,] result = shape.Length switch
        {
            1 => new long[1, shape[0]],
            2 => new long[shape[0], shape[1]],
            _ => throw new InvalidOperationException($"Unsupported output shape: [{string.Join(", ", shape)}]")
        };
        CopyToArray(data, result);
        return result;
    }

    /// <summary>
    /// Copies tensor data into the contiguous storage of a multidimensional array.
    /// </summary>
    private static void CopyToArray<T>(ReadOnlySpan<T> source, Array destination) where T : unmanaged
    {
        if (source.Length != destination.Length)
        {
            throw new InvalidOperationException(
                $"Tensor has {source.Length} elements, but the destination holds {destination.Length}.");
        }

        var target = MemoryMarshal.CreateSpan(
            ref Unsafe.As<byte, T>(ref MemoryMarshal.GetArrayDataReference(destination)),
            destination.Length);
        source.CopyTo(target);
    }

    #endregion OrtValue Helpers

    #region IDisposable

    /// <summary>
    /// Releases all resources used by the <see cref="Chatterbox"/> instance.
    /// </summary>
    /// <remarks>
    /// Disposes the ONNX sessions (if owned) and the session manager. A generation running on
    /// another thread finishes its current step first and then throws
    /// <see cref="ObjectDisposedException"/>.
    /// </remarks>
    public void Dispose()
    {
        if (_lifetime.TryDispose())
        {
            if (_ownsSessions)
            {
                _speechEncoderSession?.Dispose();
                _embedTokensSession?.Dispose();
                _languageModelSession?.Dispose();
                _conditionalDecoderSession?.Dispose();
                _sessionManager?.Dispose();
            }
            _speechEncoderSession = null;
            _embedTokensSession = null;
            _languageModelSession = null;
            _conditionalDecoderSession = null;
        }

        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}
