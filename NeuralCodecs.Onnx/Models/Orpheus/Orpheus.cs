using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using System.Runtime.CompilerServices;
using System.Text;
using static NeuralCodecs.Onnx.Config.OrpheusConfig;

namespace NeuralCodecs.Onnx.Models.Orpheus;

/// <summary>
/// Orpheus text-to-speech model using ONNX Runtime GenAI. It generates SNAC audio codec tokens
/// from text and supports multiple voices and emotive tags.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed class Orpheus : ITextToSpeech<OrpheusConfig.GenerationOptions>
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly SNAC _decoder;
    private readonly OrpheusConfig _config;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private bool _disposed = false;

    public IModelConfig Config => _config;

    /// <summary>
    /// Initializes the Orpheus TTS model from a model path.
    /// </summary>
    /// <param name="modelPath">Path to the Orpheus ONNX model directory</param>
    /// <param name="snacDecoderPath">Path to the SNAC decoder ONNX model file</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public Orpheus(string modelPath, string snacDecoderPath, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));
        ArgumentException.ThrowIfNullOrEmpty(snacDecoderPath);

        if (!Directory.Exists(modelPath))
            throw new LoadException($"Model directory not found: {modelPath}", "Orpheus", modelPath);

        _config = new OrpheusConfig { ModelPath = modelPath };
        _ownsModel = true;
        _ownsDecoder = true;
        try
        {
            _model = global::NeuralCodecs.Onnx.Runtime.GenAiModelLoader.Load(modelPath, runtimeOptions, DeviceConfiguration.CUDA());
            _tokenizer = new Tokenizer(_model);
            _decoder = new SNAC(snacDecoderPath, SNACConfig.SNAC24kHz, OnnxRuntimeOptions.Resolve(runtimeOptions, OnnxRuntimeOptions.Cuda()));
        }
        catch (Exception ex)
        {
            _tokenizer?.Dispose();
            _model?.Dispose();
            if (ex is LoadException)
                throw;
            throw new LoadException($"Failed to load Orpheus model: {ex.Message}", ex, "Orpheus", modelPath);
        }
    }

    /// <summary>
    /// Initializes the Orpheus TTS model from an existing Model instance.
    /// </summary>
    /// <param name="model">The model to use</param>
    /// <param name="snacDecoderPath">Path to the SNAC decoder ONNX model file</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="ownsModel">Whether this instance owns the model and should dispose it</param>
    public Orpheus(Model model, string snacDecoderPath, OnnxRuntimeOptions? runtimeOptions = null, bool ownsModel = true)
    {
        if (model is null)
            throw new ArgumentNullException(nameof(model));
        ArgumentException.ThrowIfNullOrEmpty(snacDecoderPath);

        _config = new OrpheusConfig();
        _ownsModel = ownsModel;
        _ownsDecoder = true;
        _model = model;
        try
        {
            _tokenizer = new Tokenizer(_model);
            _decoder = new SNAC(snacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Resolve(runtimeOptions, OnnxRuntimeOptions.Cuda()));
        }
        catch (Exception ex)
        {
            // The caller keeps ownership of the model when construction fails.
            _tokenizer?.Dispose();
            if (ex is LoadException)
                throw;
            throw new LoadException($"Failed to initialize Orpheus model: {ex.Message}", ex, "Orpheus", "");
        }
    }

    /// <summary>
    /// Initializes the Orpheus TTS model from an existing Model and SNAC decoder.
    /// </summary>
    /// <param name="model">The model to use</param>
    /// <param name="decoder">The SNAC decoder to use</param>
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
        ObjectDisposedException.ThrowIf(_disposed, this);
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

    #endregion Prompt Formatting

    #region Synchronous Token Generation

    /// <summary>
    /// Generates audio tokens from text using the Orpheus TTS model.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Array containing generated tokens</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] GenerateTokens(string text, GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GenerateTokens(text, options, CancellationToken.None);
    }

    private long[] GenerateTokens(string text, GenerationOptions? options, CancellationToken cancellationToken)
    {
        options ??= GenerationOptions.Default;

        string prompt = FormatPrompt(text, options.Voice, options.UseSpecialTokens);
        using var sequences = _tokenizer.Encode(prompt);

        using var generatorParams = new GeneratorParams(_model);
        UpdateGeneratorParamsFromOptions(generatorParams, options);
        var generator = new Generator(_model, generatorParams);

        try
        {
            generator.AppendTokenSequences(sequences);

            var allTokens = new List<long>();

            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (options.MaxLength > 0 && allTokens.Count >= options.MaxLength)
                {
                    break;
                }

                generator.GenerateNextToken();

                var generatedSequence = generator.GetSequence(0);
                if (generatedSequence.Length > 0)
                {
                    long lastToken = generatedSequence[^1];
                    allTokens.Add(lastToken);

                    // StopTokenId defaults to the end-of-speech token (128258). genai_config.json
                    // lists only <|eot_id|>, which the model emits 16-45 tokens later, so stopping
                    // here skips that tail instead of waiting for GenAI's own stop.
                    if (lastToken == options.StopTokenId)
                        break;
                }
            }

            return [.. allTokens];
        }
        finally
        {
            generator.Dispose();
        }
    }

    #endregion Synchronous Token Generation

    #region Async Token Generation

    /// <summary>
    /// Yields each audio token as the model produces it.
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= GenerationOptions.Default;

        string prompt = FormatPrompt(text, options.Voice, options.UseSpecialTokens);
        using var sequences = _tokenizer.Encode(prompt);

        using var generatorParams = new GeneratorParams(_model);
        UpdateGeneratorParamsFromOptions(generatorParams, options);
        var generator = new Generator(_model, generatorParams);

        try
        {
            generator.AppendTokenSequences(sequences);

            int tokenCount = 0;

            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (options.MaxLength > 0 && tokenCount >= options.MaxLength)
                {
                    break;
                }

                await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
                generator.GenerateNextToken();

                if (!generator.IsDone())
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var lastToken = ReadLastToken(generator);

                    if (lastToken.HasValue)
                    {
                        tokenCount++;
                        yield return lastToken.Value;

                        if (lastToken.Value == options.StopTokenId)
                            yield break;
                    }
                }
            }
        }
        finally
        {
            generator.Dispose();
        }
    }

    #endregion Async Token Generation

    #region Audio Token Extraction

    /// <summary>
    /// Extracts only audio tokens from a sequence of tokens. Audio tokens are those &gt;= 128266 (OrpheusTokenConverter.CODE_TOKEN_OFFSET).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int count = 0;
        foreach (var token in allTokens)
        {
            if (token >= OrpheusTokenConverter.CODE_TOKEN_OFFSET)
                count++;
        }

        var result = new long[count];
        int index = 0;
        foreach (var token in allTokens)
        {
            if (token >= OrpheusTokenConverter.CODE_TOKEN_OFFSET)
                result[index++] = token;
        }
        return result;
    }

    /// <summary>
    /// Extracts only audio tokens from an array.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(long[] allTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return ExtractAudioTokens(allTokens.AsSpan());
    }

    #endregion Audio Token Extraction

    #region Speech Generation

    /// <summary>
    /// Generates speech from text and returns audio samples.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Audio samples as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(string text, GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GenerateSpeech(text, options, CancellationToken.None);
    }

    private float[] GenerateSpeech(string text, GenerationOptions? options, CancellationToken cancellationToken)
    {
        try
        {
            var allTokens = GenerateTokens(text, options, cancellationToken);
            var audioTokens = ExtractAudioTokens(allTokens);

            if (audioTokens.Length == 0)
            {
                return [];
            }

            var snacCodes = OrpheusTokenConverter.ConvertTokensToSnacCodes(audioTokens);
            return DecodeAndDispose(snacCodes);
        }
        catch (Exception ex) when (ex is not CodecException and not OperationCanceledException)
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (chunkSize <= 0)
        {
            var audio = await Task.Run(() => GenerateSpeech(text, options, cancellationToken), cancellationToken).ConfigureAwait(false);
            yield return audio;
            yield break;
        }

        // SNAC frames are seven tokens, so each decoded chunk must contain whole frames.
        const int SnacTokensPerFrame = 7;
        int tokensPerChunk = Math.Max(1, chunkSize / SnacTokensPerFrame) * SnacTokensPerFrame;
        var tokenBuffer = new List<long>(tokensPerChunk);

        await foreach (var token in GenerateTokensAsync(text, options, cancellationToken).ConfigureAwait(false))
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

    #endregion Speech Generation

    #region ITextToSpeech

    public int SampleRate => _config.SampleRate;

    /// <summary>
    /// Synthesizes speech. The voice is <see cref="GenerationOptions.Voice"/>.
    /// </summary>
    public AudioResult Synthesize(string text, GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new(GenerateSpeech(text, options, cancellationToken), SampleRate);
    }

    /// <summary>
    /// Streams audio decoded every <see cref="StreamChunkTokens"/> generated tokens (24 SNAC
    /// frames, about 2 s). The voice is <see cref="GenerationOptions.Voice"/>.
    /// </summary>
    public async IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(
        string text, GenerationOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await foreach (var chunk in GenerateSpeechAsync(text, options, StreamChunkTokens, cancellationToken).ConfigureAwait(false))
        {
            if (chunk.Length > 0)
                yield return new AudioResult(chunk, SampleRate);
        }
    }

    /// <summary>
    /// Tokens decoded per streamed chunk: 24 frames of 7 SNAC tokens.
    /// </summary>
    public const int StreamChunkTokens = 7 * 24;

    #endregion ITextToSpeech

    #region Utility Methods

    /// <summary>
    /// Decodes token IDs back to text.
    /// </summary>
    public string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var tokenizerStream = _tokenizer.CreateStream();
        var sb = new StringBuilder();

        foreach (var token in tokens)
        {
            sb.Append(tokenizerStream.Decode((int)token));
        }

        return sb.ToString();
    }

    /// <summary>
    /// Validates the voice by name.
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
    /// Returns a requested runtime service, or null if the service is unsupported.
    /// </summary>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return
            serviceKey is not null ? null :
            serviceType == typeof(Model) ? _model :
            serviceType == typeof(Tokenizer) ? _tokenizer :
            serviceType == typeof(SNAC) ? _decoder :
            serviceType == typeof(OrpheusConfig) ? _config :
            serviceType?.IsInstanceOfType(this) is true ? this :
            null;
    }

    #endregion Utility Methods

    #region Private Methods

    private static void UpdateGeneratorParamsFromOptions(GeneratorParams generatorParams, GenerationOptions options)
    {
        try
        {
            generatorParams.SetSearchOption("max_length", options.MaxLength);
        }
        catch (OnnxRuntimeGenAIException)
        {
            // Some runtimes don't accept max_length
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
        if (options.PastPresentShareBuffer is bool share)
            generatorParams.SetSearchOption("past_present_share_buffer", share);

        if (options.Seed is int seed)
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

    #endregion Private Methods

    #region Supporting Types

    private static long? ReadLastToken(Generator generator)
    {
        var sequence = generator.GetSequence(0);
        return sequence.Length > 0 ? sequence[^1] : null;
    }

    #endregion Supporting Types

    #region IDisposable

    private void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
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

    #endregion IDisposable
}