using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static NeuralCodecs.Onnx.Config.ChatterboxConfig;

namespace NeuralCodecs.Onnx.Models.Chatterbox;

/// <summary>
/// Chatterbox Text-to-Speech model using ONNX Runtime. Faithful port of the Python reference
/// implementation with support for both standard and turbo modes.
/// </summary>
/// <remarks>
/// Chatterbox is a full TTS pipeline that includes:
/// - Speech encoding from reference audio
/// - Text embedding with optional exaggeration
/// - Autoregressive language model token generation
/// - Conditional decoding to audio waveforms
///
/// The model supports two modes:
/// - Standard: Greedy token sampling with exaggeration control
/// - Turbo: Faster inference with temperature, top-k, and top-p sampling
///
/// Uses ONNX Runtime for cross-platform inference with optional GPU acceleration.
/// <para>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </para>
/// </remarks>
public class Chatterbox : ITextToSpeech<ChatterboxConfig.GenerationOptions>
{
    private InferenceSession? _speechEncoderSession;
    private InferenceSession? _embedTokensSession;
    private InferenceSession? _languageModelSession;
    private InferenceSession? _conditionalDecoderSession;

    private readonly OnnxSessionManager _sessionManager;
    private readonly ChatterboxTokenizer? _tokenizer;
    private readonly ChatterboxConfig _config;
    private readonly bool _ownsSessions;
    private readonly bool _ownsTokenizer;

    private readonly string _speechEncoderPath;
    private readonly string _embedTokensPath;
    private readonly string _languageModelPath;
    private readonly string _conditionalDecoderPath;

    private readonly object _lockObject = new();
    private readonly Random _random = new();
    private bool _disposed = false;

    // Null when the instance was built from sessions, so there is no default voice to fall back to.
    private readonly string? _modelDirectory;

    /// <summary>
    /// Gets the model configuration.
    /// </summary>
    public IModelConfig Config => _config;

    /// <summary>
    /// Gets the model version (Standard or Turbo).
    /// </summary>
    public ModelVersion Version => _config.MVersion;

    /// <summary>
    /// Gets a value indicating whether this model is running in Turbo mode.
    /// </summary>
    public bool IsTurbo => _config.MVersion == ModelVersion.Turbo;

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
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="modelDirectory"/> is null or empty.
    /// </exception>
    /// <exception cref="LoadException">
    /// Thrown when the model directory is not found or model loading fails.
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

            ValidateModelFiles();

            _sessionManager = new OnnxSessionManager(runtimeOptions, new OnnxRuntimeOptions
            {
                Device = DeviceConfiguration.CUDA(),
                IntraOpNumThreads = Environment.ProcessorCount
            });

            _ownsSessions = true;
            _ownsTokenizer = true;

            _speechEncoderSession = _sessionManager.CreateSession(_speechEncoderPath);
            _embedTokensSession = _sessionManager.CreateSession(_embedTokensPath);
            _languageModelSession = _sessionManager.CreateSession(_languageModelPath);
            _conditionalDecoderSession = _sessionManager.CreateSession(_conditionalDecoderPath);

            _tokenizer = InitializeTokenizer(modelDirectory);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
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
    /// The tokenizer for text encoding. Can be null if text encoding is handled externally.
    /// </param>
    /// <param name="config">The Chatterbox model configuration.</param>
    /// <param name="ownsSessions">
    /// Whether this instance owns the session lifecycle. Defaults to true.
    /// </param>
    /// <param name="ownsTokenizer">
    /// Whether this instance owns the tokenizer lifecycle. Defaults to true.
    /// </param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when required sessions or configuration are null.
    /// </exception>
    public Chatterbox(
        InferenceSession speechEncoder,
        InferenceSession embedTokens,
        InferenceSession languageModel,
        InferenceSession conditionalDecoder,
        ChatterboxTokenizer? tokenizer,
        ChatterboxConfig config,
        bool ownsSessions = true,
        bool ownsTokenizer = true)
    {
        _speechEncoderSession = speechEncoder ?? throw new ArgumentNullException(nameof(speechEncoder));
        _embedTokensSession = embedTokens ?? throw new ArgumentNullException(nameof(embedTokens));
        _languageModelSession = languageModel ?? throw new ArgumentNullException(nameof(languageModel));
        _conditionalDecoderSession = conditionalDecoder ?? throw new ArgumentNullException(nameof(conditionalDecoder));
        _tokenizer = tokenizer;
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _ownsSessions = ownsSessions;
        _ownsTokenizer = ownsTokenizer;

        _speechEncoderPath = string.Empty;
        _embedTokensPath = string.Empty;
        _languageModelPath = string.Empty;
        _conditionalDecoderPath = string.Empty;
        _sessionManager = null!;
    }

    /// <summary>
    /// Validates that all required ONNX model files exist in the expected locations.
    /// </summary>
    /// <exception cref="FileNotFoundException">
    /// Thrown when one or more required model files are missing.
    /// </exception>
    private void ValidateModelFiles()
    {
        var requiredFiles = new[] { _speechEncoderPath, _embedTokensPath, _languageModelPath, _conditionalDecoderPath };
        var missingFiles = requiredFiles.Where(file => !File.Exists(file)).ToArray();

        if (missingFiles.Any())
            throw new FileNotFoundException($"Missing required model files: {string.Join(", ", missingFiles)}");
    }

    /// <summary>
    /// Initializes the tokenizer from the model directory if available.
    /// </summary>
    /// <param name="modelDirectory">The model directory to search for tokenizer.json.</param>
    /// <returns>The initialized tokenizer, or null if tokenizer.json is not in the directory.</returns>
    /// <exception cref="LoadException">tokenizer.json exists but could not be loaded.</exception>
    private static ChatterboxTokenizer? InitializeTokenizer(string modelDirectory)
    {
        var tokenizerPath = Path.Combine(modelDirectory, "tokenizer.json");
        if (!File.Exists(tokenizerPath))
            return null;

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
    /// Generates audio samples synchronously for the given text using a reference voice.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="targetVoicePath">
    /// Path to a reference audio file to clone the voice from. If null, uses default voice.
    /// </param>
    /// <param name="options">
    /// Generation options including temperature, sampling parameters, and CFM timesteps. Uses mode
    /// defaults if null.
    /// </param>
    /// <param name="cancellationToken">A cancellation token to stop generation.</param>
    /// <returns>An array of audio samples (float values, typically in the range [-1.0, 1.0]).</returns>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="text"/> is null or empty.
    /// </exception>
    /// <exception cref="ObjectDisposedException">Thrown if the instance has been disposed.</exception>
    /// <exception cref="CodecException">Thrown when speech generation fails.</exception>
    public float[] GenerateSpeech(
        string text,
        string? targetVoicePath = null,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        ObjectDisposedException.ThrowIf(_disposed, this);

        options ??= IsTurbo ? GenerationOptions.Turbo : GenerationOptions.Default;

        return GenerateSpeechCore(text, targetVoicePath, options, cancellationToken);
    }

    /// <summary>
    /// Core implementation of speech generation that orchestrates the full TTS pipeline.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="targetVoicePath">Path to a reference audio file for voice cloning.</param>
    /// <param name="options">Generation options.</param>
    /// <param name="cancellationToken">Cancellation token for early termination.</param>
    /// <returns>An array of audio samples.</returns>
    /// <remarks>
    /// Performs the complete TTS pipeline:
    /// 1. Loads and processes the target voice audio
    /// 2. Runs text-to-audio inference to generate speech tokens
    /// 3. Decodes speech tokens to audio waveform
    /// </remarks>
    private float[] GenerateSpeechCore(
        string text,
        string? targetVoicePath,
        GenerationOptions options,
        CancellationToken cancellationToken)
    {
        try
        {
            var audioValues = LoadTargetVoice(targetVoicePath, options);
            var (speechTokens, speakerEmbeddings, speakerFeatures) =
                ExecuteTextToAudioInference(text, audioValues, options, cancellationToken);
            return DecodeToAudio(speechTokens, speakerEmbeddings, speakerFeatures, options);
        }
        catch (Exception ex) when (ex is not CodecException and not OperationCanceledException)
        {
            throw new CodecException($"Error during speech generation: {ex.Message}", "Chatterbox", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Synthesizes speech. The voice is <see cref="GenerationOptions.TargetVoicePath"/>, or
    /// default_voice.wav in the model directory when it is not set.
    /// </summary>
    public AudioResult Synthesize(string text, GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new(GenerateSpeech(text, null, options, cancellationToken), SampleRate);
    }

    /// <summary>
    /// Streams one result per sentence group. Chatterbox decodes whole utterances, so each group is
    /// synthesized separately.
    /// </summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));
        ObjectDisposedException.ThrowIf(_disposed, this);

        return TtsStreaming.PerChunk(
            TextChunker.ChunkText(text, StreamChunkCharacters),
            (chunk, token) => GenerateSpeech(chunk, null, options, token),
            SampleRate,
            cancellationToken);
    }

    // About one or two sentences, which keeps the first chunk's latency low.
    private const int StreamChunkCharacters = 300;

    /// <summary>
    /// Generates speech tokens without running the conditional decoder.
    /// </summary>
    /// <param name="text">The text to synthesize.</param>
    /// <param name="targetVoicePath">Path to a reference voice. If null, uses the default voice.</param>
    /// <param name="options">Generation options. If null, uses the defaults for this model.</param>
    /// <param name="cancellationToken">A cancellation token to stop generation.</param>
    /// <returns>The speech tokens that would be passed to the decoder.</returns>
    public long[] GenerateTokens(
        string text,
        string? targetVoicePath = null,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        ObjectDisposedException.ThrowIf(_disposed, this);

        options ??= IsTurbo ? GenerationOptions.Turbo : GenerationOptions.Default;

        try
        {
            var audioValues = LoadTargetVoice(targetVoicePath, options);
            var (speechTokens, _, _) = ExecuteTextToAudioInference(text, audioValues, options, cancellationToken);
            return [.. speechTokens.Cast<long>()];
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error during token generation: {ex.Message}", "Chatterbox", CodecOperation.Encoding, innerException: ex);
        }
    }

    #endregion Speech Generation

    #region Core Inference Pipeline

    /// <summary>
    /// Loads and processes a target voice audio file for voice cloning.
    /// </summary>
    /// <param name="targetVoicePath">
    /// Path to the reference audio file. If null or empty, uses default_voice.wav.
    /// </param>
    /// <param name="options">Generation options (currently unused but available for future expansion).</param>
    /// <returns>A 2D array of shape [1, sampleCount] containing normalized audio samples.</returns>
    /// <remarks>
    /// Performs the following preprocessing:
    /// - Loads audio using NAudio (equivalent to librosa.load)
    /// - Resamples to the model's sample rate if needed
    /// - Converts to mono if the audio is stereo
    /// - Returns as 2D array with shape [1, samples]
    /// </remarks>
    /// <exception cref="FileNotFoundException">Thrown when the target voice file is not found.</exception>
    /// <exception cref="CodecException">Thrown when the loaded audio is empty.</exception>
    private float[,] LoadTargetVoice(string? targetVoicePath, GenerationOptions options)
    {
        if (string.IsNullOrEmpty(targetVoicePath))
            targetVoicePath = options.TargetVoicePath;
        if (string.IsNullOrEmpty(targetVoicePath))
        {
            if (_modelDirectory is null)
                throw new ArgumentException(
                    "No target voice was given, and this instance was created from sessions, so it has no default_voice.wav. " +
                    "Pass a target voice path or set GenerationOptions.TargetVoicePath.", nameof(targetVoicePath));
            targetVoicePath = Path.Combine(_modelDirectory, "default_voice.wav");
        }

        if (!File.Exists(targetVoicePath))
        {
            throw new FileNotFoundException($"Target voice file not found: {targetVoicePath}");
        }

        // Mono at the model rate, equivalent to librosa.load(path, sr=24000).
        var samples = AudioFile.Load(targetVoicePath, _config.SampleRate);
        if (options.NormalizeLoudness)
            Loudness.Normalize(samples, _config.SampleRate, options.TargetLoudnessLufs);

        // Shape [1, samples], equivalent to audio_values[np.newaxis, :].
        var audioValues = new float[1, samples.Length];
        Buffer.BlockCopy(samples, 0, audioValues, 0, samples.Length * sizeof(float));
        if (audioValues.GetLength(1) == 0)
        {
            throw new CodecException("Loaded audio file is empty", "Chatterbox", CodecOperation.Encoding);
        }
        return audioValues;
    }

    private (long[,] speechTokens, float[,] speakerEmbeddings, float[,,] speakerFeatures)
        ExecuteTextToAudioInference(
            string text,
            float[,] audioValues,
            GenerationOptions options,
            CancellationToken cancellationToken)
    {
        if (_tokenizer == null)
            throw new InvalidOperationException(
                "Chatterbox has no tokenizer: tokenizer.json was not in the model directory and none was passed to the constructor.");

        // Prepare text input
        var inputIds = _tokenizer.EncodeForGenerationToTensor(text);

        var repetitionPenaltyProcessor = new RepetitionPenaltyLogitsProcessor(options.RepetitionPenalty);
        var generatedTokens = new List<long>(options.MaxNewTokens + 1) { _config.StartSpeechToken };
        var random = options.Seed is int seed ? new Random(seed) : _random;

        long[,]? promptToken = null;
        float[,]? speakerEmbeddings = null;
        float[,,]? speakerFeatures = null;

        using var languageModel = new LanguageModelRunner(_languageModelSession!, _lockObject);
        var sampling = new SamplingScratch();
        long[] attentionMask = [];
        int attentionLength = 0;
        long nextPosition = 0;

        for (int i = 0; i < options.MaxNewTokens; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            // Get embeddings for current input_ids
            float[,,] inputsEmbeds;
            if (IsTurbo)
            {
                // Turbo: simple embedding lookup
                inputsEmbeds = RunEmbedTokens(inputIds);
            }
            else
            {
                // Standard: embedding with position_ids and exaggeration
                var posIds = i == 0 ? CalculatePositionIds(inputIds) : new long[,] { { i + 1 } };
                inputsEmbeds = RunEmbedTokensStandard(inputIds, posIds, options.Exaggeration);
            }

            long[]? positionIds = null;
            if (i == 0)
            {
                // First iteration: encode speech and concatenate
                var (condEmb, prompt, embed, feat) = RunSpeechEncoder(audioValues);
                promptToken = prompt;
                speakerEmbeddings = embed;
                speakerFeatures = feat;

                inputsEmbeds = ConcatenateAlongDim1(condEmb, inputsEmbeds);

                // The mask grows by one per step, so it is allocated once at its final length.
                attentionLength = inputsEmbeds.GetLength(1);
                attentionMask = new long[attentionLength + options.MaxNewTokens];
                attentionMask.AsSpan().Fill(1);

                if (IsTurbo)
                {
                    positionIds = new long[attentionLength];
                    for (int p = 0; p < positionIds.Length; p++)
                        positionIds[p] = p;
                    nextPosition = attentionLength;
                }
            }
            else if (IsTurbo)
            {
                positionIds = [nextPosition++];
            }

            var logits = languageModel.Run(inputsEmbeds, attentionMask.AsMemory(0, attentionLength), positionIds);

            ApplyRepetitionPenalty(repetitionPenaltyProcessor, CollectionsMarshal.AsSpan(generatedTokens), logits);

            // MinLength: the stop token cannot be chosen before enough tokens exist.
            if (i < options.MinLength && (ulong)_config.StopSpeechToken < (ulong)logits.Length)
                logits[(int)_config.StopSpeechToken] = float.NegativeInfinity;

            long nextToken;
            if (IsTurbo)
            {
                // Turbo: apply temperature/top-k/top-p/min-p sampling
                ApplyTemperature(logits, options.Temperature);
                ApplyTopK(logits, options.TopK, sampling);
                ApplyTopP(logits, options.TopP, sampling);
                ApplyMinP(logits, options.MinP);
                nextToken = SampleMultinomial(logits, random, sampling);
            }
            else
            {
                // Standard: greedy
                nextToken = TensorPrimitives.IndexOfMax(logits);
            }

            generatedTokens.Add(nextToken);

            if (nextToken == _config.StopSpeechToken)
                break;

            inputIds = new long[,] { { nextToken } };
            attentionLength++;
        }

        // Extract speech tokens
        var speechTokens = ExtractSpeechTokens(CollectionsMarshal.AsSpan(generatedTokens), promptToken!);

        // Post-process for Turbo
        if (IsTurbo)
        {
            speechTokens = FilterOutOfVocabTokens(speechTokens);
            speechTokens = AppendSilenceTokens(speechTokens);
        }

        return (speechTokens, speakerEmbeddings!, speakerFeatures!);
    }

    /// <summary>
    /// Decodes generated speech tokens to audio waveform using the conditional decoder.
    /// </summary>
    /// <param name="speechTokens">The speech tokens from generation, shape [1, tokenCount].</param>
    /// <param name="speakerEmbeddings">
    /// The speaker embeddings extracted from reference voice, shape [1, embeddingDim].
    /// </param>
    /// <param name="speakerFeatures">
    /// The speaker features from speech encoding, shape [1, seqLen, featureDim].
    /// </param>
    /// <param name="options">Generation options including CFM timesteps.</param>
    /// <returns>A 1D array of audio samples.</returns>
    /// <remarks>
    /// Converts discrete speech tokens back to continuous audio waveform using the conditional flow
    /// matching decoder. For models with Meanflow enabled, uses the specified number of CFM
    /// timesteps for improved quality.
    /// </remarks>
    private float[] DecodeToAudio(
        long[,] speechTokens,
        float[,] speakerEmbeddings,
        float[,,] speakerFeatures,
        GenerationOptions options)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["speech_tokens"] = CreateOrtValue(speechTokens),
            ["speaker_embeddings"] = CreateOrtValue(speakerEmbeddings),
            ["speaker_features"] = CreateOrtValue(speakerFeatures)
        };

        // Published Turbo exports bake the timestep schedule into the graph.
        if (_config.UseMeanflow && _conditionalDecoderSession!.InputMetadata.ContainsKey("n_timesteps"))
        {
            inputs["n_timesteps"] = CreateOrtValue(options.NumCfmTimesteps);
        }

        var outputs = RunSession(_conditionalDecoderSession!, inputs);
        var wav = ToFloat2D(outputs[0]);
        DisposeOrtValues(inputs);
        DisposeOrtValues(outputs);

        return Squeeze(wav);
    }

    #endregion Core Inference Pipeline

    #region ONNX Session Runners

    /// <summary>
    /// Runs the embed_tokens session to get token embeddings (Turbo mode).
    /// </summary>
    /// <param name="inputIds">The input token IDs of shape [batch, seqLen].</param>
    /// <returns>The token embeddings of shape [batch, seqLen, hiddenDim].</returns>
    private float[,,] RunEmbedTokens(long[,] inputIds)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["input_ids"] = CreateOrtValue(inputIds)
        };

        var outputs = RunSession(_embedTokensSession!, inputs);
        var result = ToFloat3D(outputs[0]);

        DisposeOrtValues(inputs);
        DisposeOrtValues(outputs);

        return result;
    }

    /// <summary>
    /// Runs the embed_tokens session with position IDs and exaggeration (Standard mode).
    /// </summary>
    /// <param name="inputIds">The input token IDs of shape [batch, seqLen].</param>
    /// <param name="positionIds">
    /// The position IDs for position-aware embeddings, shape [batch, seqLen].
    /// </param>
    /// <param name="exaggeration">Exaggeration factor for emphasis in the embeddings.</param>
    /// <returns>The token embeddings of shape [batch, seqLen, hiddenDim].</returns>
    private float[,,] RunEmbedTokensStandard(long[,] inputIds, long[,] positionIds, float exaggeration)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["input_ids"] = CreateOrtValue(inputIds),
            ["position_ids"] = CreateOrtValue(positionIds),
            ["exaggeration"] = CreateOrtValue([exaggeration])
        };

        var outputs = RunSession(_embedTokensSession!, inputs);
        var result = ToFloat3D(outputs[0]);

        DisposeOrtValues(inputs);
        DisposeOrtValues(outputs);

        return result;
    }

    /// <summary>
    /// Runs the speech_encoder session to extract speaker embeddings and conditioning from audio.
    /// </summary>
    /// <param name="audioValues">The input audio samples of shape [1, audioSamples].</param>
    /// <returns>
    /// A tuple containing:
    /// - condEmb: Conditioning embeddings from speech encoding
    /// - promptToken: The prompt token for initialization
    /// - speakerEmbeddings: Speaker identity embeddings
    /// - speakerFeatures: Frame-level speaker features
    /// </returns>
    private (float[,,] condEmb, long[,] promptToken, float[,] speakerEmbeddings, float[,,] speakerFeatures)
        RunSpeechEncoder(float[,] audioValues)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["audio_values"] = CreateOrtValue(audioValues)
        };

        var outputs = RunSession(_speechEncoderSession!, inputs);

        var condEmb = ToFloat3D(outputs[0]);
        var promptToken = ToLong2D(outputs[1]);
        var speakerEmbeddings = ToFloat2D(outputs[2]);
        var speakerFeatures = ToFloat3D(outputs[3]);

        DisposeOrtValues(inputs);
        DisposeOrtValues(outputs);

        return (condEmb, promptToken, speakerEmbeddings, speakerFeatures);
    }

    /// <summary>
    /// Executes an ONNX session with thread-safe execution.
    /// </summary>
    /// <param name="session">The ONNX inference session to run.</param>
    /// <param name="inputs">Dictionary of input names to OrtValue tensors.</param>
    /// <returns>A list of output OrtValue tensors in the session's output order.</returns>
    /// <remarks>
    /// Uses locking to ensure thread-safe session execution, as ONNX Runtime sessions may not be
    /// safe for concurrent access.
    /// </remarks>
    private List<OrtValue> RunSession(InferenceSession session, Dictionary<string, OrtValue> inputs)
    {
        lock (_lockObject)
        {
            // Keep RunOptions rooted for the whole native call; a temporary can be finalized mid-run.
            using var runOptions = new RunOptions();
            var results = session.Run(runOptions, inputs, outputNames: session.OutputNames);
            return [.. results];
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

        private readonly InferenceSession _session;
        private readonly object _sessionLock;
        private readonly OrtIoBinding? _binding;
        private readonly RunOptions _runOptions = new();
        private readonly OrtMemoryInfo _cpuMemory = new("Cpu", OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);
        private readonly string _logitsOutput;
        private readonly string[] _presentOutputs;
        private readonly string[] _pastInputs;
        private readonly OrtValue?[] _cache;
        private float[] _logits = [];

        public LanguageModelRunner(InferenceSession session, object sessionLock)
        {
            _session = session;
            _sessionLock = sessionLock;
            _logitsOutput = session.OutputNames[0];
            _presentOutputs = [.. session.OutputNames.Skip(1)];
            _pastInputs = [.. _presentOutputs.Select(name => name.Replace("present", "past_key_values"))];
            _cache = new OrtValue?[_pastInputs.Length];

            try
            {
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
            catch
            {
                Dispose();
                throw;
            }
        }

        /// <summary>
        /// Runs one step and returns the logits of the last position.
        /// </summary>
        /// <returns>A buffer owned by this runner, overwritten by the next call.</returns>
        public float[] Run(float[,,] inputsEmbeds, Memory<long> attentionMask, long[]? positionIds)
        {
            var binding = _binding!;
            using var embeds = CreateOrtValue(inputsEmbeds);
            using var mask = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, attentionMask, [1, attentionMask.Length]);
            using var positions = positionIds is null ? null : OrtValue.CreateTensorValueFromMemory(positionIds, [1, positionIds.Length]);

            binding.ClearBoundInputs();
            binding.ClearBoundOutputs();
            binding.BindInput(EmbedsInput, embeds);
            binding.BindInput(MaskInput, mask);
            if (positions is not null)
                binding.BindInput(PositionInput, positions);
            for (int i = 0; i < _pastInputs.Length; i++)
                binding.BindInput(_pastInputs[i], _cache[i]!);

            binding.BindOutputToDevice(_logitsOutput, _cpuMemory);
            foreach (var name in _presentOutputs)
                binding.BindOutputToDevice(name, _cpuMemory);

            IDisposableReadOnlyCollection<OrtValue> outputs;
            lock (_sessionLock)
            {
                binding.SynchronizeBoundInputs();
                outputs = _session.RunWithBoundResults(_runOptions, binding);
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
                foreach (var output in outputs.Skip(index + 1))
                    output.Dispose();
                throw;
            }

            return _logits;
        }

        public void Dispose()
        {
            for (int i = 0; i < _cache.Length; i++)
            {
                _cache[i]?.Dispose();
                _cache[i] = null;
            }
            _binding?.Dispose();
            _cpuMemory.Dispose();
            _runOptions.Dispose();
        }
    }

    #endregion ONNX Session Runners

    #region Tensor Operations

    /// <summary>
    /// Calculates position IDs for position-aware embeddings, resetting at speech token start.
    /// </summary>
    /// <param name="inputIds">Input token IDs of shape [batch, seqLen].</param>
    /// <returns>Position IDs of shape [batch, seqLen] where positions reset at speech tokens.</returns>
    private long[,] CalculatePositionIds(long[,] inputIds)
    {
        var batchSize = inputIds.GetLength(0);
        var seqLen = inputIds.GetLength(1);
        var result = new long[batchSize, seqLen];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < seqLen; j++)
            {
                // Matches the reference: np.where(input_ids >= START_SPEECH, 0, np.arange(n) - 1)
                result[i, j] = inputIds[i, j] >= _config.StartSpeechToken ? 0 : j - 1;
            }
        }

        return result;
    }

    /// <summary>
    /// Concatenates two 3D arrays along the second dimension (sequence dimension).
    /// </summary>
    /// <param name="a">First 3D array of shape [batch, seqA, hidden].</param>
    /// <param name="b">Second 3D array of shape [batch, seqB, hidden].</param>
    /// <returns>Concatenated array of shape [batch, seqA + seqB, hidden].</returns>
    private float[,,] ConcatenateAlongDim1(float[,,] a, float[,,] b)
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
    /// Reusable buffers for the sampling steps of one generation.
    /// </summary>
    private sealed class SamplingScratch
    {
        private float[] _values = [];
        private float[] _probabilities = [];
        private double[] _exponentials = [];
        private int[] _indices = [];
        private bool[] _allowed = [];

        public float[] Values(int length) => Ensure(ref _values, length);

        public float[] Probabilities(int length) => Ensure(ref _probabilities, length);

        public double[] Exponentials(int length) => Ensure(ref _exponentials, length);

        public bool[] Allowed(int length) => Ensure(ref _allowed, length);

        /// <summary>
        /// Returns the identity permutation 0..length-1.
        /// </summary>
        public int[] Indices(int length)
        {
            var indices = Ensure(ref _indices, length);
            for (int i = 0; i < length; i++)
                indices[i] = i;
            return indices;
        }

        private static T[] Ensure<T>(ref T[] buffer, int length)
        {
            if (buffer.Length != length)
                buffer = new T[length];
            return buffer;
        }
    }

    /// <summary>
    /// Applies repetition penalty to the logits based on previously generated tokens.
    /// </summary>
    /// <param name="processor">The repetition penalty processor.</param>
    /// <param name="generatedTokens">Previously generated tokens.</param>
    /// <param name="logits">Last-position logits, modified in place.</param>
    private static void ApplyRepetitionPenalty(RepetitionPenaltyLogitsProcessor processor, ReadOnlySpan<long> generatedTokens, Span<float> logits) =>
        processor.Apply(generatedTokens, logits);

    /// <summary>
    /// Applies temperature scaling to logits for sampling control.
    /// </summary>
    /// <param name="logits">Last-position logits, modified in place.</param>
    /// <param name="temperature">
    /// Temperature value (&gt;0). Lower values make distribution sharper, higher values softer.
    /// </param>
    private static void ApplyTemperature(Span<float> logits, float temperature)
    {
        if (temperature <= 0 || Math.Abs(temperature - 1.0f) < 1e-6f)
            return;

        TensorPrimitives.Divide(logits, temperature, logits);
    }

    /// <summary>
    /// Applies top-k filtering to logits, keeping only the k highest probability tokens.
    /// </summary>
    /// <param name="logits">
    /// Last-position logits, modified in place. Values below the k-th largest become negative infinity.
    /// </param>
    /// <param name="topK">Number of top tokens to keep. If ≤0, no filtering is applied.</param>
    /// <param name="scratch">Reusable buffers.</param>
    private static void ApplyTopK(Span<float> logits, int topK, SamplingScratch scratch)
    {
        if (topK <= 0)
            return;

        // The k-th largest value is the threshold, so sorting a copy of the values is enough.
        var sorted = scratch.Values(logits.Length);
        logits.CopyTo(sorted);
        Array.Sort(sorted);
        var threshold = sorted[logits.Length - Math.Min(topK, logits.Length)];

        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] < threshold)
                logits[i] = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// Applies nucleus (top-p) filtering to logits, keeping tokens until cumulative probability
    /// reaches p.
    /// </summary>
    /// <param name="logits">
    /// Last-position logits, modified in place. Tokens outside the nucleus become negative infinity.
    /// </param>
    /// <param name="topP">
    /// Cumulative probability threshold in range (0, 1). If ≥1, no filtering is applied.
    /// </param>
    /// <param name="scratch">Reusable buffers.</param>
    private static void ApplyTopP(Span<float> logits, float topP, SamplingScratch scratch)
    {
        if (topP >= 1.0f)
            return;

        var vocabSize = logits.Length;
        float maxLogit = TensorPrimitives.Max(logits);

        // The sum is accumulated in double, as before, so seeded runs keep the same nucleus.
        double expSum = 0;
        var probs = scratch.Probabilities(vocabSize);
        for (int i = 0; i < vocabSize; i++)
        {
            probs[i] = (float)Math.Exp(logits[i] - maxLogit);
            expSum += probs[i];
        }
        TensorPrimitives.Divide(probs, (float)expSum, probs);

        // Sort by probability descending
        var indices = scratch.Indices(vocabSize);
        Array.Sort(indices, (a, b) => probs[b].CompareTo(probs[a]));

        // Find cutoff
        float cumProb = 0f;
        int cutoffIdx = vocabSize - 1;
        for (int i = 0; i < vocabSize; i++)
        {
            cumProb += probs[indices[i]];
            if (cumProb >= topP)
            {
                cutoffIdx = i;
                break;
            }
        }

        var allowed = scratch.Allowed(vocabSize);
        Array.Clear(allowed);
        for (int i = 0; i <= cutoffIdx; i++)
            allowed[indices[i]] = true;

        for (int i = 0; i < vocabSize; i++)
        {
            if (!allowed[i])
                logits[i] = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// Applies min-p filtering: tokens whose probability is below <paramref name="minP"/> times the
    /// largest probability become negative infinity. In log space that is every logit below <c>max
    /// + ln(minP)</c>.
    /// </summary>
    /// <param name="logits">Last-position logits, modified in place.</param>
    /// <param name="minP">Relative probability floor in (0, 1]. Zero or less applies no filtering.</param>
    private static void ApplyMinP(Span<float> logits, float minP)
    {
        if (minP <= 0f)
            return;

        var threshold = TensorPrimitives.Max(logits) + MathF.Log(minP);
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] < threshold)
                logits[i] = float.NegativeInfinity;
        }
    }

    /// <summary>
    /// Samples a token index from the logits distribution using multinomial sampling.
    /// </summary>
    /// <param name="logits">Last-position logits.</param>
    /// <param name="random">Random source for this generation.</param>
    /// <param name="scratch">Reusable buffers.</param>
    /// <returns>A sampled token index.</returns>
    /// <remarks>
    /// Converts logits to probabilities using softmax, then performs weighted random sampling. The
    /// softmax is computed in double so that seeded runs reproduce earlier output.
    /// </remarks>
    private static long SampleMultinomial(ReadOnlySpan<float> logits, Random random, SamplingScratch scratch)
    {
        var vocabSize = logits.Length;
        float maxLogit = TensorPrimitives.Max(logits);

        var exponentials = scratch.Exponentials(vocabSize);
        double expSum = 0;
        for (int i = 0; i < vocabSize; i++)
        {
            exponentials[i] = Math.Exp(logits[i] - maxLogit);
            expSum += exponentials[i];
        }

        var sample = random.NextDouble();
        double cumProb = 0;

        for (int i = 0; i < vocabSize; i++)
        {
            cumProb += exponentials[i] / expSum;
            if (sample <= cumProb)
            {
                return i;
            }
        }

        return vocabSize - 1;
    }

    /// <summary>
    /// Extracts speech tokens from the generated token sequence.
    /// </summary>
    /// <param name="generatedTokens">All generated tokens, starting with the start token.</param>
    /// <param name="promptToken">The initial prompt token of shape [batch, seqLen].</param>
    /// <returns>Extracted speech tokens (prompt + generated) of shape [1, totalLen].</returns>
    /// <remarks>
    /// Skips the start token at index 0, stops at the stop token, and concatenates the prompt token
    /// with generated tokens.
    /// </remarks>
    private long[,] ExtractSpeechTokens(ReadOnlySpan<long> generatedTokens, long[,] promptToken)
    {
        // Python: speech_tokens = generate_tokens[:, 1:-1]
        var speech = generatedTokens[1..];
        var stop = speech.IndexOf(_config.StopSpeechToken);
        if (stop >= 0)
            speech = speech[..stop];

        // Python: speech_tokens = np.concatenate([prompt_token, speech_tokens], axis=1)
        var promptLen = promptToken.GetLength(1);
        var result = new long[1, promptLen + speech.Length];
        var target = MemoryMarshal.CreateSpan(ref Unsafe.As<byte, long>(ref MemoryMarshal.GetArrayDataReference(result)), result.Length);

        for (int i = 0; i < promptLen; i++)
            target[i] = promptToken[0, i];
        speech.CopyTo(target[promptLen..]);

        return result;
    }

    /// <summary>
    /// Filters out-of-vocabulary tokens from speech tokens (Turbo mode post-processing).
    /// </summary>
    /// <param name="speechTokens">Speech tokens of shape [1, seqLen].</param>
    /// <returns>Filtered tokens containing only valid tokens.</returns>
    private long[,] FilterOutOfVocabTokens(long[,] speechTokens)
    {
        var seqLen = speechTokens.GetLength(1);
        var validTokens = new List<long>();

        for (int i = 0; i < seqLen; i++)
        {
            var token = speechTokens[0, i];
            if (token < _config.StartSpeechToken)
            {
                validTokens.Add(token);
            }
        }

        if (validTokens.Count == 0)
            validTokens.Add(0);

        var result = new long[1, validTokens.Count];
        for (int i = 0; i < validTokens.Count; i++)
        {
            result[0, i] = validTokens[i];
        }

        return result;
    }

    /// <summary>
    /// Appends silence tokens to the end of speech tokens (Turbo mode post-processing).
    /// </summary>
    /// <param name="speechTokens">Speech tokens of shape [1, seqLen].</param>
    /// <returns>Extended tokens with 3 silence tokens appended, shape [1, seqLen + 3].</returns>
    private long[,] AppendSilenceTokens(long[,] speechTokens)
    {
        var oldLen = speechTokens.GetLength(1);
        var result = new long[1, oldLen + 3];

        for (int i = 0; i < oldLen; i++)
        {
            result[0, i] = speechTokens[0, i];
        }

        result[0, oldLen] = _config.SilenceToken;
        result[0, oldLen + 1] = _config.SilenceToken;
        result[0, oldLen + 2] = _config.SilenceToken;

        return result;
    }

    /// <summary>
    /// Converts a 2D array to a 1D array by removing the batch dimension.
    /// </summary>
    /// <param name="array">2D array of shape [1, length].</param>
    /// <returns>1D array of shape [length].</returns>
    private float[] Squeeze(float[,] array)
    {
        var cols = array.GetLength(1);
        var result = new float[cols];
        for (int i = 0; i < cols; i++)
        {
            result[i] = array[0, i];
        }
        return result;
    }

    #endregion Tensor Operations

    #region OrtValue Helpers

    /// <summary>
    /// Creates an OrtValue tensor from a 2D long array.
    /// </summary>
    /// <param name="array">2D array to convert.</param>
    /// <returns>OrtValue tensor with shape [dim0, dim1].</returns>
    private static OrtValue CreateOrtValue(long[,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var flat = new long[dim0 * dim1];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(long));
        return OrtValue.CreateTensorValueFromMemory(flat, [dim0, dim1]);
    }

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
    /// Creates an OrtValue tensor from a 4D float array.
    /// </summary>
    /// <param name="array">4D array to convert.</param>
    /// <returns>OrtValue tensor with shape [dim0, dim1, dim2, dim3].</returns>
    private static OrtValue CreateOrtValue(float[,,,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var dim2 = array.GetLength(2);
        var dim3 = array.GetLength(3);
        var flat = new float[dim0 * dim1 * dim2 * dim3];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(float));

        return OrtValue.CreateTensorValueFromMemory(flat, [dim0, dim1, dim2, dim3]);
    }

    /// <summary>
    /// Creates an OrtValue tensor from a 1D float array.
    /// </summary>
    /// <param name="array">1D array to convert.</param>
    /// <returns>OrtValue tensor with shape [length].</returns>
    private static OrtValue CreateOrtValue(float[] array)
    {
        return OrtValue.CreateTensorValueFromMemory(array, [array.Length]);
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
    private float[,,] ToFloat3D(OrtValue value)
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
            // Expand to 3D: [batch, seq] -> [1, batch, seq]
            var result = new float[1, shape[0], shape[1]];
            CopyToArray(data, result);
            return result;
        }

        throw new ArgumentException($"Cannot convert shape [{string.Join(", ", shape)}] to 3D");
    }

    /// <summary>
    /// Converts an OrtValue tensor to a 2D float array.
    /// </summary>
    /// <param name="value">OrtValue tensor to convert.</param>
    /// <returns>2D float array of shape [dim0, dim1].</returns>
    /// <remarks>
    /// Handles tensors of shapes [length], [d0, d1], or [d0, d1, d2] (flattening first two dims).
    /// </remarks>
    private float[,] ToFloat2D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<float>();

        float[,] result = shape.Length switch
        {
            1 => new float[1, shape[0]],
            2 => new float[shape[0], shape[1]],
            // Flatten first two dimensions
            3 => new float[shape[0] * shape[1], shape[2]],
            _ => throw new ArgumentException($"Unsupported shape: [{string.Join(", ", shape)}]")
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
    private long[,] ToLong2D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<long>();

        long[,] result = shape.Length switch
        {
            1 => new long[1, shape[0]],
            2 => new long[shape[0], shape[1]],
            _ => throw new ArgumentException($"Unsupported shape: [{string.Join(", ", shape)}]")
        };
        CopyToArray(data, result);
        return result;
    }

    /// <summary>
    /// Copies tensor data into the contiguous storage of a multidimensional array.
    /// </summary>
    private static void CopyToArray<T>(ReadOnlySpan<T> source, Array destination) where T : unmanaged
    {
        var target = MemoryMarshal.CreateSpan(
            ref Unsafe.As<byte, T>(ref MemoryMarshal.GetArrayDataReference(destination)),
            destination.Length);
        source.CopyTo(target);
    }

    /// <summary>
    /// Disposes all OrtValue tensors in a dictionary.
    /// </summary>
    /// <param name="values">Dictionary of OrtValue tensors to dispose.</param>
    private void DisposeOrtValues(Dictionary<string, OrtValue> values)
    {
        foreach (var value in values.Values)
        {
            value.Dispose();
        }
    }

    /// <summary>
    /// Disposes all OrtValue tensors in a list.
    /// </summary>
    /// <param name="values">List of OrtValue tensors to dispose.</param>
    private void DisposeOrtValues(List<OrtValue> values)
    {
        foreach (var value in values)
        {
            value.Dispose();
        }
    }

    #endregion OrtValue Helpers

    #region IDisposable

    /// <summary>
    /// Releases the unmanaged resources and optionally releases managed resources.
    /// </summary>
    /// <param name="disposing">
    /// True to release both managed and unmanaged resources; false to release only unmanaged resources.
    /// </param>
    private void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            lock (_lockObject)
            {
                if (_ownsSessions)
                {
                    _speechEncoderSession?.Dispose();
                    _embedTokensSession?.Dispose();
                    _languageModelSession?.Dispose();
                    _conditionalDecoderSession?.Dispose();
                    _sessionManager?.Dispose();
                }

                // Current implementation does not need disposal
                //if (_ownsTokenizer)
                //{
                //    _tokenizer?.Dispose();
                //}

                _speechEncoderSession = null;
                _embedTokensSession = null;
                _languageModelSession = null;
                _conditionalDecoderSession = null;
            }

            _disposed = true;
        }
    }

    /// <summary>
    /// Releases all resources used by the <see cref="Chatterbox"/> instance.
    /// </summary>
    /// <remarks>
    /// This method disposes all ONNX sessions (if owned), the tokenizer (if owned), and the session
    /// manager. Call this method when the instance is no longer needed to free GPU and CPU resources.
    /// </remarks>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}