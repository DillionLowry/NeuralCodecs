using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models;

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
    private readonly int[] _endTokenIds;
    private readonly SNAC _decoder;
    private readonly Maya1Config _config;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private bool _disposed = false;

    public IModelConfig Config => _config;

    /// <summary>
    /// Initializes a new instance of the <see cref="Maya1"/> class from a model directory path.
    /// </summary>
    /// <param name="modelPath">The directory path containing the ONNX model files.</param>
    /// <param name="snacDecoderPath">The path to the SNAC decoder model.</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The language model and the SNAC decoder run on CUDA by default.
    /// </param>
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
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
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
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The language model and the SNAC decoder run on CUDA by default.
    /// </param>
    /// <param name="ownsModel">
    /// Whether this instance disposes <paramref name="model"/>. Defaults to true. Ownership passes
    /// only when the constructor succeeds: if it throws, the model is not disposed and the caller
    /// still owns it.
    /// </param>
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
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            _decoder = new SNAC(snacDecoderPath, SNACConfig.SNAC24kHz, OnnxRuntimeOptions.Resolve(runtimeOptions, OnnxRuntimeOptions.Cuda()));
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
    /// <param name="ownsModel">
    /// Whether this instance disposes <paramref name="model"/>. Defaults to true.
    /// </param>
    /// <param name="ownsDecoder">
    /// Whether this instance disposes <paramref name="decoder"/>. Defaults to true.
    /// </param>
    /// <remarks>
    /// Ownership passes only when the constructor succeeds: if it throws, neither the model nor
    /// the decoder is disposed, and the caller still owns both.
    /// </remarks>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="model"/> or <paramref name="decoder"/> is null.
    /// </exception>
    /// <exception cref="LoadException">Thrown when the tokenizer cannot be created from the model.</exception>
    public Maya1(Model model, SNAC decoder, bool ownsModel = true, bool ownsDecoder = true)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(decoder);

        _config = new Maya1Config();
        _ownsModel = ownsModel;
        _ownsDecoder = ownsDecoder;
        _model = model;
        _decoder = decoder;

        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
        }
        catch (Exception ex)
        {
            throw new LoadException($"Failed to initialize Maya1 model: {ex.Message}", ex, "Maya1", "");
        }
    }

    #region Prompt Building

    /// <summary>
    /// Combines text and a voice description in Maya1 prompt format.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="description">The voice description or style to apply to the synthesis.</param>
    /// <returns>A formatted prompt string with description metadata.</returns>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="text"/> or <paramref name="description"/> is null or empty, or
    /// when <paramref name="description"/> contains a double quote, which would end the
    /// <c>description</c> attribute early.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string FormatPrompt(string text, string description)
    {
        ArgumentException.ThrowIfNullOrEmpty(text);
        CheckDescription(description, nameof(description));

        return $"<description=\"{description}\"> {text}";
    }

    private static void CheckDescription(string description, string paramName)
    {
        if (string.IsNullOrEmpty(description))
            throw new ArgumentException("Description cannot be null or empty", paramName);

        if (description.Contains('"'))
            throw new ArgumentException("Description cannot contain a double quote (\"), because the prompt puts it inside description=\"...\".", paramName);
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
    /// Thrown when <paramref name="text"/> or <paramref name="description"/> is null or empty, or
    /// when <paramref name="description"/> contains a double quote.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int[] BuildPromptTokens(string text, string description)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrEmpty(text);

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
    /// <param name="cancellationToken">Checked between tokens.</param>
    /// <returns>
    /// The generated tokens, without the prompt and without the end token (genai_config.json
    /// <c>eos_token_id</c>) that stopped generation.
    /// </returns>
    /// <remarks>
    /// Generation runs until an end token or until the prompt plus the generated tokens reach
    /// <see cref="Maya1Config.GenerationOptions.MaxLength"/>. If
    /// <see cref="Maya1Config.GenerationOptions.DetectRepetitionLoops"/> is enabled, it also stops
    /// when the last 14 tokens are the same 7 tokens twice, and the repeat is not returned.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// The text or description is empty, the length settings are invalid for the prompt, or
    /// <see cref="Maya1Config.GenerationOptions.NumReturnSequences"/> is above 1.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] GenerateTokens(string text, Maya1Config.GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= Maya1Config.GenerationOptions.Default;
        RequireSingleSequence(options);
        return Generate(text, options, cancellationToken)[0];
    }

    /// <summary>
    /// Generates <see cref="Maya1Config.GenerationOptions.NumReturnSequences"/> candidate token
    /// sequences, best first. More than one needs beam search:
    /// <see cref="Maya1Config.GenerationOptions.NumBeams"/> at least as large and
    /// <see cref="SamplingOptions.DoSample"/> false. Decode a sequence with
    /// <see cref="DecodeAudioTokens"/>.
    /// </summary>
    /// <param name="text">The text to generate tokens for.</param>
    /// <param name="options">Options for token generation (null for defaults).</param>
    /// <param name="cancellationToken">Checked between model steps.</param>
    /// <remarks>
    /// With <see cref="Maya1Config.GenerationOptions.DetectRepetitionLoops"/>, each beam search
    /// result is cut before its first repeated frame after the search, which does not stop it early.
    /// </remarks>
    public IReadOnlyList<long[]> GenerateTokenSequences(
        string text, Maya1Config.GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Generate(text, options ?? Maya1Config.GenerationOptions.Default, cancellationToken);
    }

    private static void RequireSingleSequence(Maya1Config.GenerationOptions options)
    {
        if (options.NumReturnSequences > 1)
            throw new ArgumentException(
                $"{nameof(options.NumReturnSequences)} is {options.NumReturnSequences}, but this method returns " +
                $"one result. Use {nameof(GenerateTokenSequences)} and {nameof(DecodeAudioTokens)}.",
                nameof(options));
    }

    private long[][] Generate(string text, Maya1Config.GenerationOptions options, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var promptTokens = BuildPromptTokens(text, options.Description);

        using var generatorParams = new GeneratorParams(_model);
        UpdateGeneratorParamsFromOptions(generatorParams, options, promptTokens.Length);
        var generator = new Generator(_model, generatorParams);

        try
        {
            generator.AppendTokens(promptTokens);

            if (options.NumBeams > 1)
            {
                // Sequences are read only after the search (see ReadBeamSequences).
                while (!generator.IsDone())
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    generator.GenerateNextToken();
                }
                return ReadBeams(generator, options, promptTokens.Length);
            }

            var tokenList = new List<long>(options.MaxLength - promptTokens.Length);
            var loopDetector = options.DetectRepetitionLoops ? new Maya1RepetitionDetector() : null;
            int sequenceLength = generator.GetSequence(0).Length;

            // GenAI stops at max_length (prompt included) or on an end token. The token that
            // fills max_length is kept, end tokens are not returned.
            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                generator.GenerateNextToken();

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long token))
                    continue;

                tokenList.Add(token);

                if (loopDetector?.Add(token) == true)
                {
                    // Keep the first copy of the frame and drop the repeat.
                    tokenList.RemoveRange(tokenList.Count - Maya1RepetitionDetector.FrameTokens, Maya1RepetitionDetector.FrameTokens);
                    break;
                }
            }

            return [[.. tokenList]];
        }
        finally
        {
            generator.Dispose();
        }
    }

    private long[][] ReadBeams(Generator generator, Maya1Config.GenerationOptions options, int promptLength)
    {
        // The end tokens of genai_config.json are Maya1's only stop tokens.
        var results = GenAiTokens.ReadBeamSequences(
            generator, options.NumReturnSequences, promptLength, _endTokenIds, stopTokenId: null);
        if (options.DetectRepetitionLoops)
        {
            for (int i = 0; i < results.Length; i++)
                results[i] = Maya1RepetitionDetector.CutAtRepeat(results[i]);
        }
        return results;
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
    /// <returns>
    /// The tokens <see cref="GenerateTokens(string, Maya1Config.GenerationOptions?, CancellationToken)"/> returns,
    /// yielded as they are generated.
    /// </returns>
    /// <remarks>
    /// If <see cref="Maya1Config.GenerationOptions.DetectRepetitionLoops"/> is enabled, the newest
    /// six tokens are held back until they cannot be part of a repeated frame, so a repeat is
    /// never yielded. With beam search (<see cref="Maya1Config.GenerationOptions.NumBeams"/>
    /// above 1) the beams change until the search ends, so the tokens of the best sequence are
    /// yielded after generation.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// The text or description is empty, the length settings are invalid for the prompt, or
    /// <see cref="Maya1Config.GenerationOptions.NumReturnSequences"/> is above 1.
    /// </exception>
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
        RequireSingleSequence(options);

        var promptTokens = BuildPromptTokens(text, options.Description);

        using var generatorParams = new GeneratorParams(_model);
        UpdateGeneratorParamsFromOptions(generatorParams, options, promptTokens.Length);
        var generator = new Generator(_model, generatorParams);

        try
        {
            generator.AppendTokens(promptTokens);

            if (options.NumBeams > 1)
            {
                while (!generator.IsDone())
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
                    generator.GenerateNextToken();
                }

                foreach (var token in ReadBeams(generator, options, promptTokens.Length)[0])
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    yield return token;
                }
                yield break;
            }

            // With loop detection on, the newest tokens are held back until they cannot complete a
            // repeated frame, so the repeat is never yielded. That delays output by six tokens.
            var loopDetector = options.DetectRepetitionLoops ? new Maya1RepetitionDetector() : null;
            var pending = loopDetector is null ? null : new Queue<long>(Maya1RepetitionDetector.FrameTokens);
            int sequenceLength = generator.GetSequence(0).Length;

            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();

                // GenerateNextToken blocks for a full model step. Yielding first keeps each step
                // off the caller's synchronization context.
                await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
                generator.GenerateNextToken();

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long token))
                    continue;

                if (loopDetector is null)
                {
                    yield return token;
                    continue;
                }

                // The held-back tokens and this one are the repeated copy.
                if (loopDetector.Add(token))
                    yield break;

                pending!.Enqueue(token);
                if (pending.Count == Maya1RepetitionDetector.FrameTokens)
                    yield return pending.Dequeue();
            }

            while (pending?.Count > 0)
                yield return pending.Dequeue();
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
    internal long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Maya1TokenConverter.ExtractAudioTokens(allTokens, Maya1Config.SpecialTokens.CodeEnd);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal long[] ExtractAudioTokens(long[] allTokens)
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
    /// <param name="cancellationToken">Checked between tokens.</param>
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
    public float[] GenerateSpeech(string text, Maya1Config.GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= Maya1Config.GenerationOptions.Default;

        try
        {
            return DecodeAudioTokens(GenerateTokens(text, options, cancellationToken));
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not OperationCanceledException)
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
    /// Decodes one generated token sequence to audio, as
    /// <see cref="GenerateSpeech(string, Maya1Config.GenerationOptions?, CancellationToken)"/> does, including the
    /// warmup trim.
    /// </summary>
    /// <param name="tokens">Tokens from <see cref="GenerateTokenSequences"/> or GenerateTokens.</param>
    /// <returns>Audio samples, empty when the tokens hold no audio.</returns>
    public float[] DecodeAudioTokens(ReadOnlySpan<long> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var audioTokens = ExtractAudioTokens(tokens);
        if (audioTokens.Length == 0)
        {
            Trace.TraceWarning("Maya1 generated no audio tokens.");
            return [];
        }

        var snacCodes = Maya1TokenConverter.ConvertTokensToSnacCodes(audioTokens.AsSpan(), Maya1Config.SpecialTokens.CodeEnd);
        var audio = DecodeAndDispose(snacCodes);
        return audio.Length > WarmupSamples ? audio[WarmupSamples..] : audio;
    }

    /// <summary>
    /// Generates audio samples for the given text asynchronously, yielding audio chunks as they are generated.
    /// </summary>
    /// <param name="text">The text to synthesize into speech.</param>
    /// <param name="options">
    /// Generation options including description and other synthesis parameters. Uses defaults if null.
    /// </param>
    /// <param name="chunkSize">
    /// The number of audio tokens per decoded chunk, rounded down to whole 7-token SNAC frames
    /// (at least one). If 0 or less, generates entire audio at once.
    /// </param>
    /// <param name="cancellationToken">A cancellation token to stop generation.</param>
    /// <returns>An async enumerable that yields audio chunks as they are generated.</returns>
    /// <remarks>
    /// Each chunk is decoded with four SNAC frames of context on both sides, so the joined chunks
    /// match <see cref="GenerateSpeech(string, Maya1Config.GenerationOptions?, CancellationToken)"/> without clicks at
    /// the joins. A chunk is decoded once the four frames after it have been generated. With beam
    /// search the first chunk is yielded after generation ends.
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

        int framesPerChunk = Math.Max(1, chunkSize / SnacTokensPerFrame);
        var stream = new SnacStreamDecoder(_decoder);
        var frameCodes = new long[SnacTokensPerFrame];
        int filled = 0;
        int warmupRemaining = WarmupSamples;

        await foreach (var token in GenerateTokensAsync(text, options, cancellationToken).ConfigureAwait(false))
        {
            if (token == Maya1Config.SpecialTokens.CodeEnd)
                break;

            if (token < Maya1TokenConverter.SNAC_MIN_ID || token > Maya1TokenConverter.SNAC_MAX_ID)
                continue;

            frameCodes[filled++] = Maya1TokenConverter.ToCode(token);
            if (filled < SnacTokensPerFrame)
                continue;

            filled = 0;
            stream.AddFrame(frameCodes);

            if (stream.TryDecodeChunk(framesPerChunk) is { } chunk)
            {
                var audioChunk = TrimWarmup(chunk, ref warmupRemaining);
                if (audioChunk.Length > 0)
                    yield return audioChunk;
            }
        }

        // GenerateSpeech decodes no audio when no frame is complete, so neither does the stream.
        var rest = TrimWarmup(stream.Flush(), ref warmupRemaining);
        if (rest.Length > 0)
            yield return rest;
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
        var resolved = CheckRequest(text, options);
        return new(GenerateSpeech(text, resolved, cancellationToken), SampleRate);
    }

    /// <summary>
    /// Streams audio every <see cref="StreamChunkTokens"/> generated tokens.
    /// Each chunk contains 24 SNAC frames and lasts about 2 seconds.
    /// The voice is described by <see cref="Maya1Config.GenerationOptions.Description"/>.
    /// </summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(
        string text, Maya1Config.GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var resolved = CheckRequest(text, options);
        return StreamResults(text, resolved, cancellationToken);
    }

    private async IAsyncEnumerable<AudioResult> StreamResults(
        string text, Maya1Config.GenerationOptions options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await foreach (var chunk in GenerateSpeechAsync(text, options, StreamChunkTokens, cancellationToken).ConfigureAwait(false))
        {
            if (chunk.Length > 0)
                yield return new AudioResult(chunk, SampleRate);
        }
    }

    /// <summary>
    /// Checks the arguments of a synthesis call before any work starts, so the streaming call
    /// reports them when it is called rather than when it is first enumerated.
    /// </summary>
    private Maya1Config.GenerationOptions CheckRequest(string text, Maya1Config.GenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        options ??= Maya1Config.GenerationOptions.Default;
        options.Validate();
        RequireSingleSequence(options);
        CheckDescription(options.Description, nameof(options));
        return options;
    }

    /// <summary>
    /// Tokens decoded per streamed chunk: 24 frames of 7 SNAC tokens.
    /// </summary>
    public const int StreamChunkTokens = 7 * 24;

    #endregion ITextToSpeech

    /// <summary>
    /// Drops the first <see cref="WarmupSamples"/> samples of the stream, as
    /// <see cref="GenerateSpeech(string, Maya1Config.GenerationOptions?, CancellationToken)"/> does.
    /// </summary>
    private static float[] TrimWarmup(float[] audio, ref int warmupRemaining)
    {
        int trim = Math.Min(warmupRemaining, audio.Length);
        warmupRemaining -= trim;
        return trim == 0 ? audio : audio[trim..];
    }

    #endregion Speech Generation

    #region Private Methods

    private static void UpdateGeneratorParamsFromOptions(GeneratorParams generatorParams, Maya1Config.GenerationOptions options, int promptLength)
    {
        GenAiSearchOptions.ApplyLengthAndBeams(
            generatorParams, promptLength, options.MaxLength, options.MinLength, options.EarlyStopping, options.LengthPenalty,
            options.NumBeams, options.NumReturnSequences, options.PastPresentShareBuffer);
        GenAiSearchOptions.ApplySampling(generatorParams, options);
    }

    private const int SnacTokensPerFrame = SnacFrames.CodesPerFrame;
    private const int WarmupSamples = 2048;

    private float[] DecodeAndDispose(IReadOnlyCollection<Microsoft.ML.OnnxRuntime.OrtValue> codes)
    {
        try
        {
            return _decoder.DecodeOrt(codes);
        }
        finally
        {
            foreach (var value in codes)
                value.Dispose();
        }
    }

    #endregion Private Methods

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