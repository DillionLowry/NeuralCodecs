using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models.Maya1;

/// <summary>
/// Maya1 text-to-speech model using ONNX Runtime GenAI, optimized for minimal CPU-GPU transfers.
/// </summary>
/// <remarks>
/// <para>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers, and I/O bindings between calls, so call it from one thread at a time or create one
/// instance per thread.
/// </para>
/// </remarks>
public sealed class Maya1 : ITextToSpeech<Maya1Config.GenerationOptions>
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly SNAC _decoder;
    private readonly Maya1Config _config;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private bool _disposed = false;

    /// <summary>
    /// Gets the model configuration.
    /// </summary>
    public IModelConfig Config => _config;

    /// <summary>
    /// Initializes a new instance of the <see cref="Maya1"/> class from a model directory path.
    /// </summary>
    /// <param name="modelPath">The directory path containing the ONNX model files.</param>
    /// <param name="snacDecoderPath">The path to the SNAC decoder model.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="modelPath"/> is null or empty.
    /// </exception>
    /// <exception cref="LoadException">
    /// Thrown when the model directory is not found or model loading fails.
    /// </exception>
    public Maya1(string modelPath, string snacDecoderPath, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));
        ArgumentException.ThrowIfNullOrEmpty(snacDecoderPath);

        if (!Directory.Exists(modelPath))
            throw new LoadException($"Model directory not found: {modelPath}", "Maya1", modelPath);

        _config = new Maya1Config { ModelPath = modelPath };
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
            throw new LoadException($"Failed to load Maya1 model: {ex.Message}", ex, "Maya1", modelPath);
        }
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="Maya1"/> class with a pre-instantiated ONNX model.
    /// </summary>
    /// <param name="model">The ONNX Runtime model instance.</param>
    /// <param name="snacDecoderPath">The path to the SNAC decoder model.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="ownsModel">Whether this instance owns the model lifecycle. Defaults to true.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="model"/> is null.</exception>
    /// <exception cref="LoadException">Thrown when model initialization fails.</exception>
    public Maya1(Model model, string snacDecoderPath, OnnxRuntimeOptions? runtimeOptions = null, bool ownsModel = true)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentException.ThrowIfNullOrEmpty(snacDecoderPath);

        _config = new Maya1Config();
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
            throw new LoadException($"Failed to initialize Maya1 model: {ex.Message}", ex, "Maya1", "");
        }
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="Maya1"/> class with pre-instantiated model and decoder.
    /// </summary>
    /// <param name="model">The ONNX Runtime model instance.</param>
    /// <param name="decoder">The SNAC audio decoder instance.</param>
    /// <param name="ownsModel">Whether this instance owns the model lifecycle. Defaults to true.</param>
    /// <param name="ownsDecoder">
    /// Whether this instance owns the decoder lifecycle. Defaults to true.
    /// </param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="model"/> or <paramref name="decoder"/> is null.
    /// </exception>
    public Maya1(Model model, SNAC decoder, bool ownsModel = true, bool ownsDecoder = true)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(decoder);

        _config = new Maya1Config();
        _ownsModel = ownsModel;
        _ownsDecoder = ownsDecoder;
        _model = model;
        _tokenizer = new Tokenizer(_model);
        _decoder = decoder;
    }

    #region Prompt Building

    /// <summary>
    /// Combines text and a voice description in Maya1 prompt format.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="description">The voice description or style to apply to the synthesis.</param>
    /// <returns>A formatted prompt string with description metadata.</returns>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="text"/> or <paramref name="description"/> is null or empty.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string FormatPrompt(string text, string description)
    {
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (string.IsNullOrEmpty(description))
            throw new ArgumentException("Description cannot be null or empty", nameof(description));

        return $"<description=\"{description}\"> {text}";
    }

    /// <summary>
    /// Creates the prompt token sequence, including Maya1 control and audio start tokens.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="description">The voice description or style to apply.</param>
    /// <returns>An array of integer tokens representing the formatted prompt.</returns>
    /// <remarks>
    /// This method creates a prompt structure with special tokens (BOS, SOH, TextEOT, EOH, SOA,
    /// CodeStart) that are required by the Maya1 model architecture.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="text"/> or <paramref name="description"/> is null or empty.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int[] BuildPromptTokens(string text, string description)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (string.IsNullOrEmpty(description))
            throw new ArgumentException("Description cannot be null or empty", nameof(description));

        string formattedText = FormatPrompt(text, description);
        using var textTokenSequences = _tokenizer.Encode(formattedText);

        int textTokenCount = textTokenSequences.NumSequences > 0 ? textTokenSequences[0].Length : 0;

        const int prefixCount = 3;
        const int suffixCount = 4;
        int totalTokens = prefixCount + textTokenCount + suffixCount;

        var promptTokens = new int[totalTokens];
        int writeIndex = 0;

        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.BOS;
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.SOH;
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.BOS;

        if (textTokenCount > 0)
        {
            var sequence = textTokenSequences[0];
            for (int i = 0; i < textTokenCount; i++)
            {
                promptTokens[writeIndex++] = sequence[i];
            }
        }

        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.TextEOT;
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.EOH;
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.SOA;
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.CodeStart;

        return promptTokens;
    }

    #endregion Prompt Building

    #region Token Generation

    /// <summary>
    /// Generates the token sequence for text synchronously.
    /// </summary>
    /// <param name="text">The text to generate tokens for.</param>
    /// <param name="options">Options for token generation</param>
    /// <returns>An array of generated tokens.</returns>
    /// <remarks>
    /// This method generates tokens until completion or until it reaches the maximum length. If
    /// <see cref="Maya1Config.GenerationOptions.DetectRepetitionLoops"/> is enabled, it will stop
    /// early when it detects a 7-token repetition pattern within the last 14 generated tokens.
    /// </remarks>
    /// <exception cref="CodecException">Thrown when token generation fails.</exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] GenerateTokens(string text, Maya1Config.GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GenerateTokens(text, options, CancellationToken.None);
    }

    private long[] GenerateTokens(string text, Maya1Config.GenerationOptions? options, CancellationToken cancellationToken)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        var promptTokens = BuildPromptTokens(text, options.Description);

        using var generatorParams = new GeneratorParams(_model);
        UpdateGeneratorParamsFromOptions(generatorParams, options);
        var generator = new Generator(_model, generatorParams);

        try
        {
            generator.AppendTokens(promptTokens);

            var tokenList = new List<long>(options.MaxLength);

            Span<long> recentWindow = stackalloc long[14];
            int windowIndex = 0;
            bool windowFull = false;

            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (options.MaxLength > 0 && tokenList.Count >= options.MaxLength)
                {
                    break;
                }

                generator.GenerateNextToken();

                if (generator.IsDone())
                    break;

                var generatedSequence = generator.GetSequence(0);
                if (generatedSequence.Length == 0)
                    continue;

                long lastToken = generatedSequence[^1];
                tokenList.Add(lastToken);

                if (options.DetectRepetitionLoops && tokenList.Count >= 14)
                {
                    recentWindow[windowIndex] = lastToken;
                    windowIndex = (windowIndex + 1) % 14;

                    if (!windowFull && windowIndex == 0)
                        windowFull = true;

                    if (windowFull)
                    {
                        bool isLoop = true;
                        for (int i = 0; i < 7; i++)
                        {
                            int idx1 = (windowIndex + i) % 14;
                            int idx2 = (windowIndex + i + 7) % 14;
                            if (recentWindow[idx1] != recentWindow[idx2])
                            {
                                isLoop = false;
                                break;
                            }
                        }

                        if (isLoop)
                        {
                            break;
                        }
                    }
                }
            }

            return [.. tokenList];
        }
        finally
        {
            generator.Dispose();
        }
    }

    #endregion Token Generation

    #region Async Token Generation

    /// <summary>
    /// Generates the token sequence for text asynchronously and yields tokens as
    /// they are generated.
    /// </summary>
    /// <param name="text">The text to generate tokens for.</param>
    /// <param name="options">
    /// Generation options including max length, temperature, and repetition detection. Uses
    /// defaults if null.
    /// </param>
    /// <param name="cancellationToken">A cancellation token to stop generation.</param>
    /// <returns>An async enumerable that yields tokens as they are generated.</returns>
    /// <remarks>
    /// This method streams tokens to the caller. Callers can update UI or stop generation early.
    /// If <see cref="Maya1Config.GenerationOptions.DetectRepetitionLoops"/> is enabled, this method
    /// stops yielding when it detects a 7-token repetition pattern within the last 14 tokens.
    /// </remarks>
    /// <exception cref="OperationCanceledException">
    /// Thrown when the cancellation token is signaled.
    /// </exception>
    public async IAsyncEnumerable<long> GenerateTokensAsync(
        string text,
        Maya1Config.GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= Maya1Config.GenerationOptions.Default;

        var promptTokens = BuildPromptTokens(text, options.Description);

        using var generatorParams = new GeneratorParams(_model);
        UpdateGeneratorParamsFromOptions(generatorParams, options);
        var generator = new Generator(_model, generatorParams);

        try
        {
            generator.AppendTokens(promptTokens);

            int tokenCount = 0;
            var recentWindow = new long[14];
            int windowIndex = 0;
            bool windowFull = false;

            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (options.MaxLength > 0 && tokenCount >= options.MaxLength)
                {
                    break;
                }

                await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
                generator.GenerateNextToken();

                if (generator.IsDone())
                    break;

                cancellationToken.ThrowIfCancellationRequested();
                var lastToken = ReadLastToken(generator);

                if (lastToken.HasValue)
                {
                    tokenCount++;
                    yield return lastToken.Value;

                    if (options.DetectRepetitionLoops && tokenCount >= 14)
                    {
                        recentWindow[windowIndex] = lastToken.Value;
                        windowIndex = (windowIndex + 1) % 14;

                        if (!windowFull && windowIndex == 0)
                            windowFull = true;

                        if (windowFull)
                        {
                            bool isLoop = true;
                            for (int i = 0; i < 7; i++)
                            {
                                int idx1 = (windowIndex + i) % 14;
                                int idx2 = (windowIndex + i + 7) % 14;
                                if (recentWindow[idx1] != recentWindow[idx2])
                                {
                                    isLoop = false;
                                    break;
                                }
                            }

                            if (isLoop)
                                yield break;
                        }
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
    /// Returns the audio tokens from a generated token sequence.
    /// </summary>
    /// <param name="allTokens">The generated sequence containing control and audio tokens.</param>
    /// <returns>An array containing only the audio tokens.</returns>
    /// <remarks>
    /// Audio tokens are those that fall between <see cref="Maya1Config.SpecialTokens.CodeStart"/>
    /// and <see cref="Maya1Config.SpecialTokens.CodeEnd"/>, which represent audio codes for the decoder.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Maya1TokenConverter.ExtractAudioTokens(allTokens, Maya1Config.SpecialTokens.CodeEnd);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(long[] allTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return ExtractAudioTokens(allTokens.AsSpan());
    }

    #endregion Audio Token Extraction

    #region Speech Generation

    /// <summary>
    /// Generates audio samples for the given text synchronously.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="options">
    /// Generation options including description and other synthesis parameters. Uses defaults if null.
    /// </param>
    /// <returns>An array of audio samples (float values, typically in the range [-1.0, 1.0]).</returns>
    /// <remarks>
    /// This method runs the synthesis pipeline:
    /// 1. Generates token sequence from the input text
    /// 2. Extracts audio tokens
    /// 3. Converts tokens to SNAC codes
    /// 4. Decodes SNAC codes to audio samples
    /// 5. Trims the first 2048 samples (warmup period)
    /// </remarks>
    /// <exception cref="CodecException">Thrown when speech generation fails.</exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(string text, Maya1Config.GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GenerateSpeech(text, options, CancellationToken.None);
    }

    private float[] GenerateSpeech(string text, Maya1Config.GenerationOptions? options, CancellationToken cancellationToken)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        try
        {
            var allTokens = GenerateTokens(text, options, cancellationToken);

            var audioTokens = ExtractAudioTokens(allTokens);

            if (audioTokens.Length == 0)
            {
                Trace.TraceWarning("Maya1 generated no audio tokens.");
                return [];
            }

            var snacCodes = Maya1TokenConverter.ConvertTokensToSnacCodes(audioTokens.AsSpan(), Maya1Config.SpecialTokens.CodeEnd);
            var audio = DecodeAndDispose(snacCodes);

            if (audio.Length > WarmupSamples)
            {
                var trimmedLength = audio.Length - WarmupSamples;
                var trimmedAudio = new float[trimmedLength];
                Array.Copy(audio, WarmupSamples, trimmedAudio, 0, trimmedLength);

                return trimmedAudio;
            }

            return audio;
        }
        catch (Exception ex) when (ex is not CodecException and not OperationCanceledException)
        {
            throw new CodecException(
                $"Failed to generate speech: {ex.Message}",
                "Maya1",
                CodecOperation.Decoding,
                text,
                ex
            );
        }
    }

    /// <summary>
    /// Generates audio samples for the given text asynchronously, yielding audio chunks as they are generated.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="options">
    /// Generation options including description and other synthesis parameters. Uses defaults if null.
    /// </param>
    /// <param name="chunkSize">
    /// The number of audio tokens to batch before decoding. If 0 or less, generates entire audio at once.
    /// </param>
    /// <param name="cancellationToken">A cancellation token to stop generation.</param>
    /// <returns>An async enumerable that yields audio chunks as they are generated.</returns>
    /// <remarks>
    /// This method streams audio data to the caller for incremental playback or early termination.
    /// When <paramref name="chunkSize"/> is greater than 0, it batches tokens and decodes each
    /// whole batch before yielding audio.
    /// </remarks>
    /// <exception cref="OperationCanceledException">
    /// Thrown when the cancellation token is signaled.
    /// </exception>
    public async IAsyncEnumerable<float[]> GenerateSpeechAsync(
        string text,
        Maya1Config.GenerationOptions? options = null,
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

        // Decode whole SNAC frames. Each frame contains seven tokens.
        int tokensPerChunk = Math.Max(1, chunkSize / SnacTokensPerFrame) * SnacTokensPerFrame;
        var tokenBuffer = new List<long>(tokensPerChunk);
        int warmupRemaining = WarmupSamples;

        await foreach (var token in GenerateTokensAsync(text, options, cancellationToken).ConfigureAwait(false))
        {
            if (token == Maya1Config.SpecialTokens.CodeEnd)
                break;

            if (token < Maya1TokenConverter.SNAC_MIN_ID || token > Maya1TokenConverter.SNAC_MAX_ID)
                continue;

            tokenBuffer.Add(token);

            if (tokenBuffer.Count >= tokensPerChunk)
            {
                var audioChunk = DecodeStreamChunk(tokenBuffer, tokensPerChunk, ref warmupRemaining);
                tokenBuffer.Clear();
                if (audioChunk.Length > 0)
                    yield return audioChunk;
            }
        }

        int completeTokens = tokenBuffer.Count / SnacTokensPerFrame * SnacTokensPerFrame;
        if (completeTokens > 0)
        {
            var audioChunk = DecodeStreamChunk(tokenBuffer, completeTokens, ref warmupRemaining);
            if (audioChunk.Length > 0)
                yield return audioChunk;
        }
    }

    #region ITextToSpeech

    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => _config.SampleRate;

    /// <summary>
    /// Synthesizes speech. The voice is described by <see cref="Maya1Config.GenerationOptions.Description"/>.
    /// </summary>
    public AudioResult Synthesize(string text, Maya1Config.GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new(GenerateSpeech(text, options, cancellationToken), SampleRate);
    }

    /// <summary>
    /// Streams audio every <see cref="StreamChunkTokens"/> generated tokens.
    /// Each chunk contains 24 SNAC frames and lasts about 2 seconds.
    /// The voice is described by <see cref="Maya1Config.GenerationOptions.Description"/>.
    /// </summary>
    public async IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(
        string text, Maya1Config.GenerationOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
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

    private float[] DecodeStreamChunk(List<long> tokens, int count, ref int warmupRemaining)
    {
        var snacCodes = Maya1TokenConverter.ConvertTokensToSnacCodes(
            CollectionsMarshal.AsSpan(tokens)[..count], Maya1Config.SpecialTokens.CodeEnd);
        var audio = DecodeAndDispose(snacCodes);

        int trim = Math.Min(warmupRemaining, audio.Length);
        warmupRemaining -= trim;
        return trim == 0 ? audio : audio[trim..];
    }

    #endregion Speech Generation

    #region Private Methods

    private static void UpdateGeneratorParamsFromOptions(GeneratorParams generatorParams, Maya1Config.GenerationOptions options)
    {
        try
        {
            generatorParams.SetSearchOption("max_length", options.MaxLength);
        }
        catch (OnnxRuntimeGenAIException)
        {
            // Ignore if not supported
        }

        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

        if (options.Seed is int seed)
            generatorParams.SetSearchOption("random_seed", seed);
    }

    private const int SnacTokensPerFrame = 7;
    private const int WarmupSamples = 2048;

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

    /// <summary>
    /// Releases the unmanaged resources and optionally releases managed resources.
    /// </summary>
    /// <param name="disposing">
    /// True to release both managed and unmanaged resources. False to release only unmanaged resources.
    /// </param>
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

    /// <summary>
    /// Releases all resources used by the <see cref="Maya1"/> instance.
    /// </summary>
    /// <remarks>
    /// This method disposes the cached generator, tokenizer, decoder (if owned), and model (if
    /// owned). Call this method when the instance is no longer needed to free GPU and CPU resources.
    /// </remarks>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}