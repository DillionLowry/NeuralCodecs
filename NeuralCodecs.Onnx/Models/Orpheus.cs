using Microsoft.ML.OnnxRuntimeGenAI;
using NAudio.Wave;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Orpheus;
using System.Runtime.CompilerServices;
using System.Text;
using static NeuralCodecs.Onnx.Config.OrpheusConfig;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Orpheus Text-to-Speech model using ONNX Runtime GenAI.
/// A high-quality TTS model that generates SNAC audio codec tokens from text.
/// Supports multiple voices and emotive tags for expressive speech synthesis.
/// </summary>
public sealed class Orpheus : INeuralCodec
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly SNAC _decoder;
    private readonly OrpheusConfig _config;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private CachedGenerator? _cachedGenerator;
    private bool _disposed = false;

    public IModelConfig Config => _config;

    /// <summary>
    /// Initializes the Orpheus TTS model from a model path.
    /// </summary>
    /// <param name="modelPath">Path to the Orpheus ONNX model directory</param>
    /// <param name="snacDecoderPath">Path to the SNAC decoder ONNX model file</param>
    /// <param name="useGpu">Whether to use GPU acceleration for SNAC decoder</param>
    public Orpheus(string modelPath, string snacDecoderPath, bool useGpu = true)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!Directory.Exists(modelPath))
            throw new LoadException($"Model directory not found: {modelPath}", "Orpheus", modelPath);

        _config = new OrpheusConfig { ModelPath = modelPath };
        try
        {
            _ownsModel = true;
            _ownsDecoder = true;
            _model = global::NeuralCodecs.Onnx.Utils.GenAiModelLoader.Load(modelPath, useGpu);
            _tokenizer = new Tokenizer(_model);
            _decoder = new SNAC(snacDecoderPath, SNACConfig.SNAC24kHz, useGpu);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load Orpheus model: {ex.Message}", ex, "Orpheus", modelPath);
        }
    }

    /// <summary>
    /// Initializes the Orpheus TTS model from an existing Model instance.
    /// </summary>
    /// <param name="model">The model to employ</param>
    /// <param name="snacDecoderPath">Path to the SNAC decoder ONNX model file</param>
    /// <param name="useGpu">Whether to use GPU acceleration for SNAC decoder</param>
    /// <param name="ownsModel">Whether this instance owns the model and should dispose it</param>
    public Orpheus(Model model, string snacDecoderPath, bool useGpu = true, bool ownsModel = true)
    {
        if (model is null)
            throw new ArgumentNullException(nameof(model));

        _config = new OrpheusConfig();

        try
        {
            _ownsModel = ownsModel;
            _ownsDecoder = true;
            _model = model;
            _tokenizer = new Tokenizer(_model);
            _decoder = new SNAC(snacDecoderPath, useGpu: useGpu);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to initialize Orpheus model: {ex.Message}", ex, "Orpheus", "");
        }
    }

    /// <summary>
    /// Initializes the Orpheus TTS model from an existing Model and SNAC decoder.
    /// </summary>
    /// <param name="model">The model to employ</param>
    /// <param name="decoder">The SNAC decoder to employ</param>
    /// <param name="ownsModel">Whether this instance owns the model and should dispose it</param>
    /// <param name="ownsDecoder">Whether this instance owns the decoder and should dispose it</param>
    public Orpheus(Model model, SNAC decoder, bool ownsModel = true, bool ownsDecoder = true)
    {
        if (model is null)
            throw new ArgumentNullException(nameof(model));
        if (decoder is null)
            throw new ArgumentNullException(nameof(decoder));

        _config = new OrpheusConfig();
        _ownsModel = ownsModel;
        _ownsDecoder = ownsDecoder;
        _model = model;
        _tokenizer = new Tokenizer(_model);
        _decoder = decoder;
    }

    #region Prompt Formatting

    /// <summary>
    /// Formats a text prompt with the Orpheus TTS template.
    /// Format: &lt;custom_token_3&gt;&lt;|begin_of_text|&gt;{voice}: {text}&lt;|eot_id|&gt;&lt;custom_token_4&gt;&lt;custom_token_5&gt;&lt;custom_token_1&gt;
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="voice">Voice to use (default: tara)</param>
    /// <param name="useSpecialTokens">Whether to add special tokens</param>
    /// <returns>Formatted prompt string</returns>
    public string FormatPrompt(string text, string voice = "tara", bool useSpecialTokens = true)
    {
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (!Voices.All.Contains(voice.ToLowerInvariant()))
            throw new ArgumentException($"Invalid voice '{voice}'. Valid options: {string.Join(", ", Voices.All)}", nameof(voice));

        if (!useSpecialTokens)
        {
            return $"{voice}: {text}";
        }

        var sb = new StringBuilder();
        sb.Append("<custom_token_3>");
        sb.Append("<|begin_of_text|>");
        sb.Append($"{voice}: {text}");
        sb.Append("<|eot_id|>");
        sb.Append("<custom_token_4>");
        sb.Append("<custom_token_5>");
        sb.Append("<custom_token_1>");

        return sb.ToString();
    }

    /// <summary>
    /// Formats a prompt with emotive tags for expressive speech.
    /// </summary>
    /// <param name="text">Base text</param>
    /// <param name="emotiveTag">Emotive tag to insert (e.g., OrpheusModel.EmotiveTags.Laugh)</param>
    /// <param name="position">Position to insert tag (0-based character index, -1 for end)</param>
    /// <returns>Text with emotive tag inserted</returns>
    public static string AddEmotiveTag(string text, string emotiveTag, int position = -1)
    {
        if (position < 0 || position > text.Length)
        {
            return text + " " + emotiveTag;
        }

        return text.Insert(position, emotiveTag + " ");
    }

    #endregion

    #region Synchronous Token Generation

    /// <summary>
    /// Generates audio tokens from text using the Orpheus TTS model.
    /// Returns an array of generated tokens.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Array containing generated tokens</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] GenerateTokens(string text, GenerationOptions? options = null)
    {
        options ??= GenerationOptions.Default;

        string prompt = FormatPrompt(text, options.Voice, true);
        using var sequences = _tokenizer.Encode(prompt);

        CachedGenerator? generator = Interlocked.Exchange(ref _cachedGenerator, null);
        if (generator is null)// || generator.ConversationId != options.ConversationId)
        {
            generator?.Dispose();

            using var generatorParams = new GeneratorParams(_model);
            UpdateGeneratorParamsFromOptions(generatorParams, options);
            generator = new CachedGenerator(new Generator(_model, generatorParams));
        }

        //generator.ConversationId = options.ConversationId;

        try
        {
            generator.Generator.AppendTokenSequences(sequences);

            var allTokens = new List<long>();

            while (!generator.Generator.IsDone())
            {
                if (options.MaxLength > 0 && allTokens.Count >= options.MaxLength)
                {
                    break;
                }

                generator.Generator.GenerateNextToken();

                var generatedSequence = generator.Generator.GetSequence(0);
                if (generatedSequence.Length > 0)
                {
                    long lastToken = generatedSequence[^1];
                    allTokens.Add(lastToken);
                }
            }

            return allTokens.ToArray();
        }
        finally
        {
            if (generator.ConversationId is null ||
                Interlocked.CompareExchange(ref _cachedGenerator, generator, null) != null)
            {
                generator.Dispose();
            }
        }
    }

    #endregion

    #region Async Token Generation

    /// <summary>
    /// Generates audio tokens asynchronously, yielding each token as it's produced.
    /// Enables real-time processing and streaming scenarios.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Async enumerable of generated tokens</returns>
    public async IAsyncEnumerable<long> GenerateTokensAsync(
        string text,
        GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        options ??= GenerationOptions.Default;

        string prompt = FormatPrompt(text, options.Voice, true);
        using var sequences = _tokenizer.Encode(prompt);

        CachedGenerator? generator = Interlocked.Exchange(ref _cachedGenerator, null);
        if (generator is null )//|| generator.ConversationId != options.ConversationId)
        {
            generator?.Dispose();

            using var generatorParams = new GeneratorParams(_model);
            UpdateGeneratorParamsFromOptions(generatorParams, options);
            generator = new CachedGenerator(new Generator(_model, generatorParams));
        }

        //generator.ConversationId = options.ConversationId;

        try
        {
            generator.Generator.AppendTokenSequences(sequences);

            int tokenCount = 0;

            while (!generator.Generator.IsDone() && !cancellationToken.IsCancellationRequested)
            {
                if (options.MaxLength > 0 && tokenCount >= options.MaxLength)
                {
                    break;
                }

                await YieldAwaiter.Instance;
                generator.Generator.GenerateNextToken();

                if (!generator.Generator.IsDone())
                {
                    var lastToken = await Task.Run(() =>
                    {
                        var sequence = generator.Generator.GetSequence(0);
                        return sequence.Length > 0 ? (long?)sequence[^1] : null;
                    }, cancellationToken);

                    if (lastToken.HasValue)
                    {
                        tokenCount++;
                        yield return lastToken.Value;
                    }
                }
            }
        }
        finally
        {
            if (generator.ConversationId is null ||
                Interlocked.CompareExchange(ref _cachedGenerator, generator, null) != null)
            {
                generator.Dispose();
            }
        }
    }

    #endregion

    #region Audio Token Extraction

    /// <summary>
    /// Extracts only audio tokens from a sequence of tokens.
    /// Audio tokens are those >= 128266 (OrpheusTokenConverter.CODE_TOKEN_OFFSET).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        var result = new List<long>(allTokens.Length);
        foreach (var token in allTokens)
        {
            if (token >= OrpheusTokenConverter.CODE_TOKEN_OFFSET)
            {
                result.Add(token);
            }
        }
        return result.ToArray();
    }

    /// <summary>
    /// Extracts only audio tokens from an array.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(long[] allTokens)
    {
        return ExtractAudioTokens(allTokens.AsSpan());
    }

    #endregion

    #region Speech Generation

    /// <summary>
    /// Generates speech from text and returns audio samples.
    /// This is the primary speech generation method.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Audio samples as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(string text, GenerationOptions? options = null)
    {
        try
        {
            var allTokens = GenerateTokens(text, options);
            var audioTokens = ExtractAudioTokens(allTokens);

            if (audioTokens.Length == 0)
            {
                return Array.Empty<float>();
            }

            var snacCodes = OrpheusTokenConverter.ConvertTokensToSnacCodes(audioTokens);
            return DecodeAndDispose(snacCodes);
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException(
                $"Failed to generate speech: {ex.Message}",
                "Orpheus",
                CodecOperation.Decoding,
                text,
                ex
            );
        }
    }

    /// <summary>
    /// Generates speech asynchronously, yielding audio chunks as they're produced.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="chunkSize">Number of tokens to accumulate before decoding (0 for all at once)</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Async enumerable of audio sample arrays</returns>
    public async IAsyncEnumerable<float[]> GenerateSpeechAsync(
        string text,
        GenerationOptions? options = null,
        int chunkSize = 0,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (chunkSize <= 0)
        {
            var audio = await Task.Run(() => GenerateSpeech(text, options), cancellationToken);
            yield return audio;
            yield break;
        }

        // SNAC frames are seven tokens, so each decoded chunk must contain whole frames.
        const int SnacTokensPerFrame = 7;
        int tokensPerChunk = Math.Max(1, chunkSize / SnacTokensPerFrame) * SnacTokensPerFrame;
        var tokenBuffer = new List<long>(tokensPerChunk);

        await foreach (var token in GenerateTokensAsync(text, options, cancellationToken))
        {
            if (token >= OrpheusTokenConverter.CODE_TOKEN_OFFSET)
            {
                tokenBuffer.Add(token);

                if (tokenBuffer.Count >= tokensPerChunk)
                {
                    var snacCodes = OrpheusTokenConverter.ConvertTokensToSnacCodes(tokenBuffer);
                    var audioChunk = DecodeAndDispose(snacCodes);
                    yield return audioChunk;
                    tokenBuffer.Clear();
                }
            }
        }

        int completeTokens = tokenBuffer.Count / SnacTokensPerFrame * SnacTokensPerFrame;
        if (completeTokens > 0)
        {
            var snacCodes = OrpheusTokenConverter.ConvertTokensToSnacCodes(tokenBuffer.GetRange(0, completeTokens));
            var audioChunk = DecodeAndDispose(snacCodes);
            yield return audioChunk;
        }
    }

    #endregion

    #region Utility Methods

    /// <summary>
    /// Decodes tokens back to text (for debugging).
    /// </summary>
    public string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        using var tokenizerStream = _tokenizer.CreateStream();
        var sb = new StringBuilder();

        foreach (var token in tokens)
        {
            sb.Append(tokenizerStream.Decode((int)token));
        }

        return sb.ToString();
    }

    /// <summary>
    /// Validates the voice name.
    /// </summary>
    public static bool IsValidVoice(string voice)
    {
        return Voices.All.Contains(voice?.ToLowerInvariant() ?? "");
    }

    /// <summary>
    /// Gets the available voices for speech synthesis.
    /// </summary>
    public static string[] GetAvailableVoices() => Voices.All;

    /// <summary>
    /// Gets the available emotive tags for expressive speech.
    /// </summary>
    public static string[] GetAvailableEmotiveTags() => EmotiveTags.All;

    /// <summary>
    /// Gets a service from this instance.
    /// </summary>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        return
            serviceKey is not null ? null :
            serviceType == typeof(Model) ? _model :
            serviceType == typeof(Tokenizer) ? _tokenizer :
            serviceType == typeof(SNAC) ? _decoder :
            serviceType == typeof(OrpheusConfig) ? _config :
            serviceType?.IsInstanceOfType(this) is true ? this :
            null;
    }

    #endregion

    #region Private Methods

    private static void UpdateGeneratorParamsFromOptions(GeneratorParams generatorParams, GenerationOptions options)
    {
        try
        {
            generatorParams.SetSearchOption("max_length", options.MaxLength);
        }
        catch (OnnxRuntimeGenAIException)
        {
            // Ignore failure to set max_length
        }

        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("do_sample", options.DoSample);
        generatorParams.SetSearchOption("early_stopping", options.EarlyStopping);
        generatorParams.SetSearchOption("length_penalty", options.LengthPenalty);
        generatorParams.SetSearchOption("min_length", options.MinLength);
        generatorParams.SetSearchOption("num_beams", options.NumBeams);
        generatorParams.SetSearchOption("num_return_sequences", options.NumReturnSequences);
        generatorParams.SetSearchOption("past_present_share_buffer", options.PastPresentShareBuffer);

        if (options.RandomSeed is int seed)
            generatorParams.SetSearchOption("random_seed", seed);
    }

    private float[] DecodeAndDispose(IReadOnlyCollection<Microsoft.ML.OnnxRuntime.OrtValue> codes)
    {
        try
        {
            return _decoder.Decode(codes);
        }
        finally
        {
            foreach (var value in codes)
                value.Dispose();
        }
    }

    #endregion

    #region Supporting Types

    private sealed class CachedGenerator : IDisposable
    {
        public Generator Generator { get; }
        public string? ConversationId { get; set; }

        public CachedGenerator(Generator generator)
        {
            Generator = generator;
        }

        public void Dispose()
        {
            Generator?.Dispose();
        }
    }

    private sealed class YieldAwaiter : INotifyCompletion
    {
        public static YieldAwaiter Instance { get; } = new();
        public YieldAwaiter GetAwaiter() => this;
        public bool IsCompleted => false;
        public void OnCompleted(Action continuation) => Task.Run(continuation);
        public void GetResult() { }
    }

    #endregion

    #region IDisposable

    private void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            if (Interlocked.Exchange(ref _cachedGenerator, null) is CachedGenerator cachedGenerator)
            {
                cachedGenerator.Dispose();
            }

            _tokenizer?.Dispose();

            if (_ownsDecoder)
            {
                _decoder?.Dispose();
            }

            if (_ownsModel)
            {
                _model?.Dispose();
            }

            _disposed = true;
        }
    }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion
}