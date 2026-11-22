using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Chatterbox;
using NeuralCodecs.Onnx.Utils;
using static NeuralCodecs.Onnx.Config.ChatterboxConfig;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Chatterbox Text-to-Speech model using ONNX Runtime.
/// Faithful port of the Python reference implementation with support for both standard and turbo modes.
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
/// </remarks>
public class Chatterbox : INeuralCodec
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
    private string _modelDirectory;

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

    // TODO: Move useGpu to config and remove from constructor, as it is not a model property but an inference property.
    /// <summary>
    /// Initializes a new instance of the <see cref="Chatterbox"/> class from a model directory.
    /// </summary>
    /// <param name="modelDirectory">The directory path containing the Chatterbox model files and configuration.</param>
    /// <param name="useGpu">Whether to use GPU acceleration via CUDA. Defaults to true.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="modelDirectory"/> is null or empty.</exception>
    /// <exception cref="LoadException">Thrown when the model directory is not found or model loading fails.</exception>
    public Chatterbox(string modelDirectory, bool useGpu = true) 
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

            var deviceConfig = useGpu ? DeviceConfiguration.CUDA(0) : DeviceConfiguration.CPU;
            _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
            {
                Device = deviceConfig,
                OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                EnableMemoryPattern = true,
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
    /// <param name="tokenizer">The tokenizer for text encoding. Can be null if text encoding is handled externally.</param>
    /// <param name="config">The Chatterbox model configuration.</param>
    /// <param name="ownsSessions">Whether this instance owns the session lifecycle. Defaults to true.</param>
    /// <param name="ownsTokenizer">Whether this instance owns the tokenizer lifecycle. Defaults to true.</param>
    /// <exception cref="ArgumentNullException">Thrown when required sessions or configuration are null.</exception>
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
    /// <exception cref="FileNotFoundException">Thrown when one or more required model files are missing.</exception>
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
    /// <returns>The initialized tokenizer, or null if tokenizer.json is not found or initialization fails.</returns>
    private ChatterboxTokenizer? InitializeTokenizer(string modelDirectory)
    {
        var tokenizerPath = Path.Combine(modelDirectory, "tokenizer.json");
        if (File.Exists(tokenizerPath))
        {
            try
            {
                return new ChatterboxTokenizer(tokenizerPath);
            }
            catch
            {
                return null;
            }
        }
        return null;
    }

    #region Speech Generation

    /// <summary>
    /// Generates audio samples asynchronously for the given text using a reference voice.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="targetVoicePath">Path to a reference audio file to clone the voice from. If null, uses default voice.</param>
    /// <param name="options">Generation options including temperature, sampling parameters, and CFM timesteps. Uses mode defaults if null.</param>
    /// <param name="cancellationToken">A cancellation token to stop generation.</param>
    /// <returns>A task that represents the asynchronous operation and returns an array of audio samples.</returns>
    /// <exception cref="ArgumentException">Thrown when <paramref name="text"/> is null or empty.</exception>
    /// <exception cref="ObjectDisposedException">Thrown if the instance has been disposed.</exception>
    /// <exception cref="CodecException">Thrown when speech generation fails.</exception>
    public Task<float[]> GenerateSpeechAsync(
        string text,
        string? targetVoicePath = null,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        ObjectDisposedException.ThrowIf(_disposed, this);

        options ??= IsTurbo ? GenerationOptions.Turbo : GenerationOptions.Default;

        return Task.Run(() => GenerateSpeechCore(text, targetVoicePath, options, cancellationToken), cancellationToken);
    }

    /// <summary>
    /// Generates audio samples synchronously for the given text using a reference voice.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="targetVoicePath">Path to a reference audio file to clone the voice from. If null, uses default voice.</param>
    /// <param name="options">Generation options including temperature, sampling parameters, and CFM timesteps. Uses mode defaults if null.</param>
    /// <param name="cancellationToken">A cancellation token to stop generation.</param>
    /// <returns>An array of audio samples (float values, typically in the range [-1.0, 1.0]).</returns>
    /// <exception cref="ArgumentException">Thrown when <paramref name="text"/> is null or empty.</exception>
    /// <exception cref="ObjectDisposedException">Thrown if the instance has been disposed.</exception>
    /// <exception cref="CodecException">Thrown when speech generation fails.</exception>
    public float[] GenerateSpeech(
        string text,
        string? targetVoicePath = null,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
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
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error during speech generation: {ex.Message}", "Chatterbox", CodecOperation.Encoding, innerException: ex);
        }
    }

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
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        ObjectDisposedException.ThrowIf(_disposed, this);

        options ??= IsTurbo ? GenerationOptions.Turbo : GenerationOptions.Default;

        try
        {
            var audioValues = LoadTargetVoice(targetVoicePath, options);
            var (speechTokens, _, _) = ExecuteTextToAudioInference(text, audioValues, options, cancellationToken);
            return speechTokens.Cast<long>().ToArray();
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error during token generation: {ex.Message}", "Chatterbox", CodecOperation.Encoding, innerException: ex);
        }
    }

    #endregion

    #region Core Inference Pipeline

    /// <summary>
    /// Loads and processes a target voice audio file for voice cloning.
    /// </summary>
    /// <param name="targetVoicePath">Path to the reference audio file. If null or empty, uses default_voice.wav.</param>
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
        {
            targetVoicePath = Path.Combine(_modelDirectory, "default_voice.wav");
        }

        if (!File.Exists(targetVoicePath))
        {
            throw new FileNotFoundException($"Target voice file not found: {targetVoicePath}");
        }

        // Load audio using NAudio (similar to librosa.load in Python)
        using var audioFile = new NAudio.Wave.AudioFileReader(targetVoicePath);

        // Resample to target sample rate if needed (librosa.load(path, sr=24000))
        NAudio.Wave.ISampleProvider sampleProvider = audioFile;

        if (audioFile.WaveFormat.SampleRate != _config.SampleRate)
        {
            var resampler = new NAudio.Wave.SampleProviders.WdlResamplingSampleProvider(
                audioFile, _config.SampleRate);
            sampleProvider = resampler;
        }

        // Convert to mono if stereo (librosa loads as mono by default)
        if (sampleProvider.WaveFormat.Channels > 1)
        {
            sampleProvider = new NAudio.Wave.SampleProviders.StereoToMonoSampleProvider(sampleProvider);
        }

        // Read all samples
        var samples = new List<float>();
        var buffer = new float[4096];
        int samplesRead;

        while ((samplesRead = sampleProvider.Read(buffer.AsSpan())) > 0)
        {
            for (int i = 0; i < samplesRead; i++)
            {
                samples.Add(buffer[i]);
            }
        }
        // Convert to 2D array with shape [1, samples] (equivalent to audio_values[np.newaxis, :])
        var audioValues = new float[1, samples.Count];
        for (int i = 0; i < samples.Count; i++)
        {
            audioValues[0, i] = samples[i];
        }
        if (audioValues.GetLength(1) == 0)
        {
            throw new CodecException("Loaded audio file is empty", "Chatterbox", CodecOperation.Encoding);
        }
        return audioValues;
    }

    /// <summary>
    /// Executes the complete text-to-audio inference pipeline using the language model.
    /// </summary>
    /// <param name="text">The text to synthesize into speech tokens.</param>
    /// <param name="audioValues">The preprocessed reference voice audio of shape [1, samples].</param>
    /// <param name="options">Generation options including max tokens, temperature, sampling parameters, and mode-specific settings.</param>
    /// <param name="cancellationToken">Cancellation token for early termination.</param>
    /// <returns>A tuple containing the generated speech tokens, speaker embeddings, and speaker features.</returns>
    /// <remarks>
    /// This method implements the main inference loop that:
    /// 1. Encodes the reference voice to get speaker embeddings and conditioning
    /// 2. Tokenizes the input text
    /// 3. Generates speech tokens autoregressively using the language model
    /// 4. Handles model-specific sampling (greedy for Standard, temperature/top-k/top-p for Turbo)
    /// 5. Detects and stops at the end-of-speech token
    /// 6. Post-processes tokens (Turbo-specific filtering and silence padding)
    /// 
    /// The implementation matches the Python reference exactly for consistency.
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown when the tokenizer is not initialized.</exception>
    private (long[,] speechTokens, float[,] speakerEmbeddings, float[,,] speakerFeatures)
        ExecuteTextToAudioInference(
            string text,
            float[,] audioValues,
            GenerationOptions options,
            CancellationToken cancellationToken)
    {
        if (_tokenizer == null)
            throw new InvalidOperationException("Tokenizer not initialized");

        // Prepare text input
        var inputIds = _tokenizer.EncodeForGenerationToTensor(text);

        // Initialize generation
        var repetitionPenaltyProcessor = new RepetitionPenaltyLogitsProcessor(options.RepetitionPenalty);
        var generateTokens = new long[,] { { _config.StartSpeechToken } };

        // Cached values
        float[,,]? condEmb = null;
        long[,]? promptToken = null;
        float[,]? speakerEmbeddings = null;
        float[,,]? speakerFeatures = null;
        Dictionary<string, OrtValue>? pastKeyValues = null;
        long[,]? attentionMask = null;
        long[,]? positionIds = null;

        var random = options.RandomSeed is int seed ? new Random(seed) : _random;

        // Generation loop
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
                var posIds = i == 0 ? CalculatePositionIds(inputIds) : CreatePositionIdsSingle(i + 1);
                inputsEmbeds = RunEmbedTokensStandard(inputIds, posIds, options.Exaggeration);
            }

            // First iteration: encode speech and concatenate
            if (i == 0)
            {
                var (cond, prompt, embed, feat) = RunSpeechEncoder(audioValues);
                condEmb = cond;
                promptToken = prompt;
                speakerEmbeddings = embed;
                speakerFeatures = feat;

                // Concatenate conditioning with text embeddings
                inputsEmbeds = ConcatenateAlongDim1(condEmb, inputsEmbeds);

                // Initialize KV cache and attention mask
                var batchSize = inputsEmbeds.GetLength(0);
                var seqLen = inputsEmbeds.GetLength(1);
                pastKeyValues = InitializeKVCache(batchSize);
                attentionMask = CreateOnes(batchSize, seqLen);

                // Initialize position_ids for Turbo
                if (IsTurbo)
                {
                    positionIds = CreateArange(batchSize, seqLen);
                }
            }

            // Run language model
            var (logits, presentKV) = RunLanguageModel(inputsEmbeds, attentionMask!, pastKeyValues!, positionIds);

            // Extract last token logits
            var lastLogits = ExtractLastToken(logits);

            // Apply repetition penalty
            lastLogits = ApplyRepetitionPenalty(repetitionPenaltyProcessor, generateTokens, lastLogits);

            // Sample next token
            long nextToken;
            if (IsTurbo)
            {
                // Turbo: apply temperature/top-k/top-p sampling
                lastLogits = ApplyTemperature(lastLogits, options.Temperature);
                lastLogits = ApplyTopK(lastLogits, options.TopK);
                lastLogits = ApplyTopP(lastLogits, options.TopP);
                nextToken = SampleMultinomial(lastLogits, random);
            }
            else
            {
                // Standard: greedy
                nextToken = ArgMax(lastLogits);
            }

            // Append to generated tokens
            generateTokens = AppendTokenToSequence(generateTokens, nextToken);

            // Check for stop token
            if (nextToken == _config.StopSpeechToken)
                break;

            // Update for next iteration
            inputIds = new long[,] { { nextToken } };
            attentionMask = AppendOnes(attentionMask!, 1);

            if (IsTurbo)
            {
                positionIds = IncrementLastPosition(positionIds!);
            }

            // Update KV cache
            DisposeKVCache(pastKeyValues!);
            pastKeyValues = presentKV;
        }

        // Cleanup
        DisposeKVCache(pastKeyValues!);

        // Extract speech tokens
        var speechTokens = ExtractSpeechTokens(generateTokens, promptToken!);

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
    /// <param name="speakerEmbeddings">The speaker embeddings extracted from reference voice, shape [1, embeddingDim].</param>
    /// <param name="speakerFeatures">The speaker features from speech encoding, shape [1, seqLen, featureDim].</param>
    /// <param name="options">Generation options including CFM timesteps.</param>
    /// <returns>A 1D array of audio samples.</returns>
    /// <remarks>
    /// Converts discrete speech tokens back to continuous audio waveform using the conditional flow matching decoder.
    /// For models with Meanflow enabled, uses the specified number of CFM timesteps for improved quality.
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

    #endregion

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
    /// <param name="positionIds">The position IDs for position-aware embeddings, shape [batch, seqLen].</param>
    /// <param name="exaggeration">Exaggeration factor for emphasis in the embeddings.</param>
    /// <returns>The token embeddings of shape [batch, seqLen, hiddenDim].</returns>
    private float[,,] RunEmbedTokensStandard(long[,] inputIds, long[,] positionIds, float exaggeration)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["input_ids"] = CreateOrtValue(inputIds),
            ["position_ids"] = CreateOrtValue(positionIds),
            ["exaggeration"] = CreateOrtValue(new float[] { exaggeration })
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
    /// <returns>A tuple containing:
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
    /// Runs the language_model session to generate next-token logits.
    /// </summary>
    /// <param name="inputsEmbeds">The input embeddings of shape [batch, seqLen, hiddenDim].</param>
    /// <param name="attentionMask">Attention mask of shape [batch, seqLen].</param>
    /// <param name="pastKV">Dictionary of cached key-value pairs from previous steps for efficient generation.</param>
    /// <param name="positionIds">Optional position IDs for Turbo mode, shape [batch, seqLen].</param>
    /// <returns>A tuple containing the logits and updated key-value cache.</returns>
    private (float[,] logits, Dictionary<string, OrtValue> presentKV)
        RunLanguageModel(float[,,] inputsEmbeds, long[,] attentionMask, Dictionary<string, OrtValue> pastKV, long[,]? positionIds)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["inputs_embeds"] = CreateOrtValue(inputsEmbeds),
            ["attention_mask"] = CreateOrtValue(attentionMask)
        };

        // Add position_ids for Turbo
        if (IsTurbo && positionIds != null)
        {
            inputs["position_ids"] = CreateOrtValue(positionIds);
        }

        // Add past key values
        foreach (var kvp in pastKV)
        {
            inputs[kvp.Key] = kvp.Value;
        }

        var outputs = RunSession(_languageModelSession!, inputs);

        var logits = ToFloat2D(outputs[0]);

        // Extract present key values
        var presentKV = new Dictionary<string, OrtValue>();
        for (int i = 1; i < outputs.Count; i++)
        {
            var outputName = _languageModelSession!.OutputNames[i];
            presentKV[outputName.Replace("present", "past_key_values")] = outputs[i];
        }

        // Dispose only the inputs we created (not pastKV which was passed in)
        inputs["inputs_embeds"].Dispose();
        inputs["attention_mask"].Dispose();
        if (inputs.ContainsKey("position_ids"))
        {
            inputs["position_ids"].Dispose();
        }

        // Don't dispose outputs - they're being returned as presentKV
        outputs[0].Dispose(); // Only dispose logits output

        return (logits, presentKV);
    }

    /// <summary>
    /// Executes an ONNX session with thread-safe execution.
    /// </summary>
    /// <param name="session">The ONNX inference session to run.</param>
    /// <param name="inputs">Dictionary of input names to OrtValue tensors.</param>
    /// <returns>A list of output OrtValue tensors in the session's output order.</returns>
    /// <remarks>
    /// Uses locking to ensure thread-safe session execution, as ONNX Runtime sessions
    /// may not be safe for concurrent access.
    /// </remarks>
    private List<OrtValue> RunSession(InferenceSession session, Dictionary<string, OrtValue> inputs)
    {
        lock (_lockObject)
        {
            // Keep RunOptions rooted for the whole native call; a temporary can be finalized mid-run.
            using var runOptions = new RunOptions();
            var results = session.Run(runOptions, inputs, outputNames: session.OutputNames);
            return results.ToList();
        }
    }

    #endregion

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
    /// Creates a single position ID tensor for a specific position.
    /// </summary>
    /// <param name="position">The position value.</param>
    /// <returns>A 2D array of shape [1, 1] containing the position.</returns>
    private long[,] CreatePositionIdsSingle(int position)
    {
        return new long[,] { { position } };
    }

    /// <summary>
    /// Creates an arange tensor of position indices for all positions.
    /// </summary>
    /// <param name="batchSize">The batch size.</param>
    /// <param name="seqLen">The sequence length.</param>
    /// <returns>A 2D array of shape [batchSize, seqLen] with values [0, seqLen).</returns>
    private long[,] CreateArange(int batchSize, int seqLen)
    {
        var result = new long[batchSize, seqLen];
        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < seqLen; j++)
            {
                result[i, j] = j;
            }
        }
        return result;
    }

    /// <summary>
    /// Creates new position IDs with the last position incremented by 1.
    /// </summary>
    /// <param name="positionIds">Current position IDs of shape [batch, seqLen].</param>
    /// <returns>New position IDs of shape [batch, 1] with the last position incremented.</returns>
    private long[,] IncrementLastPosition(long[,] positionIds)
    {
        var batchSize = positionIds.GetLength(0);
        var lastCol = positionIds.GetLength(1) - 1;
        var result = new long[batchSize, 1];

        for (int i = 0; i < batchSize; i++)
        {
            result[i, 0] = positionIds[i, lastCol] + 1;
        }

        return result;
    }

    /// <summary>
    /// Initializes an empty key-value cache for the language model.
    /// </summary>
    /// <param name="batchSize">The batch size.</param>
    /// <returns>A dictionary of empty cache tensors for each layer's key-value pairs.</returns>
    /// <remarks>
    /// Creates empty cache tensors of shape [batchSize, numHeads, 0, headDim] to be populated
    /// during autoregressive generation.
    /// </remarks>
    private Dictionary<string, OrtValue> InitializeKVCache(int batchSize)
    {
        var cache = new Dictionary<string, OrtValue>();
        var numLayers = _config.NumHiddenLayers;
        var numHeads = _config.NumKeyValueHeads;
        var headDim = _config.HeadDim;

        for (int layer = 0; layer < numLayers; layer++)
        {
            var emptyCache = new float[batchSize, numHeads, 0, headDim];
            cache[$"past_key_values.{layer}.key"] = CreateOrtValue(emptyCache);
            cache[$"past_key_values.{layer}.value"] = CreateOrtValue(emptyCache);
        }

        return cache;
    }

    /// <summary>
    /// Disposes all OrtValue tensors in the key-value cache dictionary.
    /// </summary>
    /// <param name="cache">The key-value cache dictionary to dispose.</param>
    private void DisposeKVCache(Dictionary<string, OrtValue> cache)
    {
        foreach (var value in cache.Values)
        {
            value.Dispose();
        }
    }

    /// <summary>
    /// Creates a 2D array filled with ones (used for attention masks).
    /// </summary>
    /// <param name="dim0">First dimension size.</param>
    /// <param name="dim1">Second dimension size.</param>
    /// <returns>A 2D array of shape [dim0, dim1] filled with 1s.</returns>
    private long[,] CreateOnes(int dim0, int dim1)
    {
        var result = new long[dim0, dim1];
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                result[i, j] = 1;
            }
        }
        return result;
    }

    /// <summary>
    /// Appends ones to the second dimension of an attention mask.
    /// </summary>
    /// <param name="mask">The existing mask of shape [batchSize, oldLen].</param>
    /// <param name="count">The number of ones to append.</param>
    /// <returns>The extended mask of shape [batchSize, oldLen + count].</returns>
    private long[,] AppendOnes(long[,] mask, int count)
    {
        var batchSize = mask.GetLength(0);
        var oldLen = mask.GetLength(1);
        var newLen = oldLen + count;
        var result = new long[batchSize, newLen];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < oldLen; j++)
            {
                result[i, j] = mask[i, j];
            }
            for (int j = oldLen; j < newLen; j++)
            {
                result[i, j] = 1;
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
    /// Extracts the logits of the last token in the sequence.
    /// </summary>
    /// <param name="logits">Logits of shape [batchSize, vocabSize].</param>
    /// <returns>The last token's logits as a 2D array of shape [1, vocabSize].</returns>
    private float[,] ExtractLastToken(float[,] logits)
    {
        var batchSize = logits.GetLength(0);
        var vocabSize = logits.GetLength(1);
        var result = new float[1, vocabSize];

        for (int j = 0; j < vocabSize; j++)
        {
            result[0, j] = logits[batchSize - 1, j];
        }

        return result;
    }

    /// <summary>
    /// Applies repetition penalty to the logits based on previously generated tokens.
    /// </summary>
    /// <param name="processor">The repetition penalty processor.</param>
    /// <param name="generateTokens">Previously generated tokens of shape [batch, tokenCount].</param>
    /// <param name="logits">Current logits of shape [1, vocabSize].</param>
    /// <returns>Modified logits with repetition penalty applied.</returns>
    private float[,] ApplyRepetitionPenalty(RepetitionPenaltyLogitsProcessor processor, long[,] generateTokens, float[,] logits)
    {
        var vocabSize = logits.GetLength(1);
        var tokenCount = generateTokens.GetLength(1);

        var prevTokens = new long[tokenCount];
        for (int t = 0; t < tokenCount; t++)
        {
            prevTokens[t] = generateTokens[0, t];
        }

        var logitsArray = new float[vocabSize];
        for (int v = 0; v < vocabSize; v++)
        {
            logitsArray[v] = logits[0, v];
        }

        var processed = processor.ProcessLogits(prevTokens, logitsArray);

        var result = new float[1, vocabSize];
        for (int v = 0; v < vocabSize; v++)
        {
            result[0, v] = processed[v];
        }

        return result;
    }

    /// <summary>
    /// Applies temperature scaling to logits for sampling control.
    /// </summary>
    /// <param name="logits">Input logits of shape [1, vocabSize].</param>
    /// <param name="temperature">Temperature value (>0). Lower values make distribution sharper, higher values softer.</param>
    /// <returns>Temperature-scaled logits.</returns>
    private float[,] ApplyTemperature(float[,] logits, float temperature)
    {
        if (temperature <= 0 || Math.Abs(temperature - 1.0f) < 1e-6f)
            return logits;

        var vocabSize = logits.GetLength(1);
        var result = new float[1, vocabSize];

        for (int j = 0; j < vocabSize; j++)
        {
            result[0, j] = logits[0, j] / temperature;
        }

        return result;
    }

    /// <summary>
    /// Applies top-k filtering to logits, keeping only the k highest probability tokens.
    /// </summary>
    /// <param name="logits">Input logits of shape [1, vocabSize].</param>
    /// <param name="topK">Number of top tokens to keep. If ≤0, no filtering is applied.</param>
    /// <returns>Filtered logits with non-top-k values set to negative infinity.</returns>
    private float[,] ApplyTopK(float[,] logits, int topK)
    {
        if (topK <= 0)
            return logits;

        var vocabSize = logits.GetLength(1);
        var indices = Enumerable.Range(0, vocabSize).ToArray();

        Array.Sort(indices, (a, b) => logits[0, b].CompareTo(logits[0, a]));

        var threshold = logits[0, indices[Math.Min(topK - 1, vocabSize - 1)]];
        var result = new float[1, vocabSize];

        for (int i = 0; i < vocabSize; i++)
        {
            result[0, i] = logits[0, i] < threshold ? float.NegativeInfinity : logits[0, i];
        }

        return result;
    }

    /// <summary>
    /// Applies nucleus (top-p) filtering to logits, keeping tokens until cumulative probability reaches p.
    /// </summary>
    /// <param name="logits">Input logits of shape [1, vocabSize].</param>
    /// <param name="topP">Cumulative probability threshold in range (0, 1). If ≥1, no filtering is applied.</param>
    /// <returns>Filtered logits with tokens outside the nucleus set to negative infinity.</returns>
    private float[,] ApplyTopP(float[,] logits, float topP)
    {
        if (topP >= 1.0f)
            return logits;

        var vocabSize = logits.GetLength(1);

        // Compute softmax
        float maxLogit = float.NegativeInfinity;
        for (int i = 0; i < vocabSize; i++)
        {
            if (logits[0, i] > maxLogit) maxLogit = logits[0, i];
        }

        double expSum = 0;
        var probs = new float[vocabSize];
        for (int i = 0; i < vocabSize; i++)
        {
            probs[i] = (float)Math.Exp(logits[0, i] - maxLogit);
            expSum += probs[i];
        }
        for (int i = 0; i < vocabSize; i++)
        {
            probs[i] /= (float)expSum;
        }

        // Sort by probability descending
        var indices = Enumerable.Range(0, vocabSize).ToArray();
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

        // Create result
        var allowed = new HashSet<int>(indices.Take(cutoffIdx + 1));
        var result = new float[1, vocabSize];
        for (int i = 0; i < vocabSize; i++)
        {
            result[0, i] = allowed.Contains(i) ? logits[0, i] : float.NegativeInfinity;
        }

        return result;
    }

    /// <summary>
    /// Returns the index of the maximum logit value (greedy sampling).
    /// </summary>
    /// <param name="logits">Logits of shape [1, vocabSize].</param>
    /// <returns>The index of the maximum value.</returns>
    private long ArgMax(float[,] logits)
    {
        var vocabSize = logits.GetLength(1);
        int maxIdx = 0;
        float maxVal = logits[0, 0];

        for (int i = 1; i < vocabSize; i++)
        {
            if (logits[0, i] > maxVal)
            {
                maxVal = logits[0, i];
                maxIdx = i;
            }
        }

        return maxIdx;
    }

    /// <summary>
    /// Samples a token index from the logits distribution using multinomial sampling.
    /// </summary>
    /// <param name="logits">Logits of shape [1, vocabSize].</param>
    /// <param name="random">Random source for this generation.</param>
    /// <returns>A sampled token index.</returns>
    /// <remarks>
    /// Converts logits to probabilities using softmax, then performs weighted random sampling.
    /// </remarks>
    private static long SampleMultinomial(float[,] logits, Random random)
    {
        var vocabSize = logits.GetLength(1);

        // Compute softmax
        float maxLogit = float.NegativeInfinity;
        for (int i = 0; i < vocabSize; i++)
        {
            if (logits[0, i] > maxLogit) maxLogit = logits[0, i];
        }

        double expSum = 0;
        for (int i = 0; i < vocabSize; i++)
        {
            expSum += Math.Exp(logits[0, i] - maxLogit);
        }

        var sample = random.NextDouble();
        double cumProb = 0;

        for (int i = 0; i < vocabSize; i++)
        {
            cumProb += Math.Exp(logits[0, i] - maxLogit) / expSum;
            if (sample <= cumProb)
            {
                return i;
            }
        }

        return vocabSize - 1;
    }

    /// <summary>
    /// Appends a new token to the end of a token sequence.
    /// </summary>
    /// <param name="tokens">Current tokens of shape [batch, seqLen].</param>
    /// <param name="newToken">Token value to append.</param>
    /// <returns>Extended token sequence of shape [batch, seqLen + 1].</returns>
    private long[,] AppendTokenToSequence(long[,] tokens, long newToken)
    {
        var batchSize = tokens.GetLength(0);
        var oldLen = tokens.GetLength(1);
        var result = new long[batchSize, oldLen + 1];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < oldLen; j++)
            {
                result[i, j] = tokens[i, j];
            }
            result[i, oldLen] = newToken;
        }

        return result;
    }

    /// <summary>
    /// Extracts speech tokens from the generated token sequence.
    /// </summary>
    /// <param name="generateTokens">All generated tokens of shape [batch, seqLen].</param>
    /// <param name="promptToken">The initial prompt token of shape [batch, seqLen].</param>
    /// <returns>Extracted speech tokens (prompt + generated) of shape [1, totalLen].</returns>
    /// <remarks>
    /// Skips the start token at index 0, stops at the stop token, and concatenates
    /// the prompt token with generated tokens.
    /// </remarks>
    private long[,] ExtractSpeechTokens(long[,] generateTokens, long[,] promptToken)
    {
        var genLen = generateTokens.GetLength(1);

        // Extract tokens from index 1 onwards (skip START token at index 0)
        // Stop when we hit STOP token
        // Python: speech_tokens = generate_tokens[:, 1:-1]
        var tokenList = new List<long>();
        for (int i = 1; i < genLen; i++)
        {
            var token = generateTokens[0, i];
            if (token == _config.StopSpeechToken)
                break;
            // Include ALL tokens (they're valid speech tokens)
            tokenList.Add(token);
        }

        // Concatenate prompt + generated tokens
        // Python: speech_tokens = np.concatenate([prompt_token, speech_tokens], axis=1)
        var promptLen = promptToken.GetLength(1);
        var totalLen = promptLen + tokenList.Count;
        var result = new long[1, totalLen];

        for (int i = 0; i < promptLen; i++)
        {
            result[0, i] = promptToken[0, i];
        }
        for (int i = 0; i < tokenList.Count; i++)
        {
            result[0, promptLen + i] = tokenList[i];
        }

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

    #endregion

    #region OrtValue Helpers

    /// <summary>
    /// Creates an OrtValue tensor from a 2D long array.
    /// </summary>
    /// <param name="array">2D array to convert.</param>
    /// <returns>OrtValue tensor with shape [dim0, dim1].</returns>
    private OrtValue CreateOrtValue(long[,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var flat = new long[dim0 * dim1];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(long));
        return OrtValue.CreateTensorValueFromMemory(flat, new long[] { dim0, dim1 });
    }

    /// <summary>
    /// Creates an OrtValue tensor from a 2D float array.
    /// </summary>
    /// <param name="array">2D array to convert.</param>
    /// <returns>OrtValue tensor with shape [dim0, dim1].</returns>
    private OrtValue CreateOrtValue(float[,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var flat = new float[dim0 * dim1];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(float));
        return OrtValue.CreateTensorValueFromMemory(flat, new long[] { dim0, dim1 });
    }

    /// <summary>
    /// Creates an OrtValue tensor from a 3D float array.
    /// </summary>
    /// <param name="array">3D array to convert.</param>
    /// <returns>OrtValue tensor with shape [dim0, dim1, dim2].</returns>
    private OrtValue CreateOrtValue(float[,,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var dim2 = array.GetLength(2);
        var flat = new float[dim0 * dim1 * dim2];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(float));
        return OrtValue.CreateTensorValueFromMemory(flat, new long[] { dim0, dim1, dim2 });
    }

    /// <summary>
    /// Creates an OrtValue tensor from a 4D float array.
    /// </summary>
    /// <param name="array">4D array to convert.</param>
    /// <returns>OrtValue tensor with shape [dim0, dim1, dim2, dim3].</returns>
    private OrtValue CreateOrtValue(float[,,,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var dim2 = array.GetLength(2);
        var dim3 = array.GetLength(3);
        var flat = new float[dim0 * dim1 * dim2 * dim3];

        int idx = 0;
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                for (int k = 0; k < dim2; k++)
                {
                    for (int l = 0; l < dim3; l++)
                    {
                        flat[idx++] = array[i, j, k, l];
                    }
                }
            }
        }

        return OrtValue.CreateTensorValueFromMemory(flat, new long[] { dim0, dim1, dim2, dim3 });
    }

    /// <summary>
    /// Creates an OrtValue tensor from a 1D float array.
    /// </summary>
    /// <param name="array">1D array to convert.</param>
    /// <returns>OrtValue tensor with shape [length].</returns>
    private OrtValue CreateOrtValue(float[] array)
    {
        return OrtValue.CreateTensorValueFromMemory(array, new long[] { array.Length });
    }

    /// <summary>
    /// Creates an OrtValue tensor from a scalar integer value.
    /// </summary>
    /// <param name="value">Integer value to wrap.</param>
    /// <returns>OrtValue tensor with shape [1].</returns>
    private OrtValue CreateOrtValue(int value)
    {
        return OrtValue.CreateTensorValueFromMemory(new int[] { value }, new long[] { 1 });
    }

    /// <summary>
    /// Converts an OrtValue tensor to a 3D float array.
    /// </summary>
    /// <param name="value">OrtValue tensor to convert.</param>
    /// <returns>3D float array of shape [dim0, dim1, dim2].</returns>
    /// <remarks>
    /// Handles tensors of shape [d0, d1, d2] or expands 2D tensors to 3D.
    /// </remarks>
    private float[,,] ToFloat3D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<float>();

        if (shape.Length == 3)
        {
            var result = new float[shape[0], shape[1], shape[2]];
            int idx = 0;
            for (int i = 0; i < shape[0]; i++)
            {
                for (int j = 0; j < shape[1]; j++)
                {
                    for (int k = 0; k < shape[2]; k++)
                    {
                        result[i, j, k] = data[idx++];
                    }
                }
            }
            return result;
        }
        else if (shape.Length == 2)
        {
            // Expand to 3D: [batch, seq] -> [1, batch, seq] or [batch, 1, seq]
            var result = new float[1, shape[0], shape[1]];
            int idx = 0;
            for (int j = 0; j < shape[0]; j++)
            {
                for (int k = 0; k < shape[1]; k++)
                {
                    result[0, j, k] = data[idx++];
                }
            }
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

        if (shape.Length == 1)
        {
            var result = new float[1, shape[0]];
            for (int i = 0; i < shape[0]; i++)
            {
                result[0, i] = data[i];
            }
            return result;
        }
        else if (shape.Length == 2)
        {
            var result = new float[shape[0], shape[1]];
            int idx = 0;
            for (int i = 0; i < shape[0]; i++)
            {
                for (int j = 0; j < shape[1]; j++)
                {
                    result[i, j] = data[idx++];
                }
            }
            return result;
        }
        else if (shape.Length == 3)
        {
            // Flatten first two dimensions
            var dim0 = shape[0] * shape[1];
            var dim1 = shape[2];
            var result = new float[dim0, dim1];
            int idx = 0;
            for (int i = 0; i < dim0; i++)
            {
                for (int j = 0; j < dim1; j++)
                {
                    result[i, j] = data[idx++];
                }
            }
            return result;
        }

        throw new ArgumentException($"Unsupported shape: [{string.Join(", ", shape)}]");
    }

    /// <summary>
    /// Converts an OrtValue tensor to a 2D long array.
    /// </summary>
    /// <param name="value">OrtValue tensor to convert.</param>
    /// <returns>2D long array of shape [dim0, dim1].</returns>
    /// <remarks>
    /// Handles tensors of shapes [length] or [d0, d1].
    /// </remarks>
    private long[,] ToLong2D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<long>();

        if (shape.Length == 1)
        {
            var result = new long[1, shape[0]];
            for (int i = 0; i < shape[0]; i++)
            {
                result[0, i] = data[i];
            }
            return result;
        }
        else if (shape.Length == 2)
        {
            var result = new long[shape[0], shape[1]];
            int idx = 0;
            for (int i = 0; i < shape[0]; i++)
            {
                for (int j = 0; j < shape[1]; j++)
                {
                    result[i, j] = data[idx++];
                }
            }
            return result;
        }

        throw new ArgumentException($"Unsupported shape: [{string.Join(", ", shape)}]");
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

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases the unmanaged resources and optionally releases managed resources.
    /// </summary>
    /// <param name="disposing">True to release both managed and unmanaged resources; false to release only unmanaged resources.</param>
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

                if (_ownsTokenizer)
                {
                    _tokenizer?.Dispose();
                }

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
    /// This method disposes all ONNX sessions (if owned), the tokenizer (if owned),
    /// and the session manager. Call this method when the instance is no longer needed
    /// to free GPU and CPU resources.
    /// </remarks>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion
}