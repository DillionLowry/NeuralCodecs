using Microsoft.ML.OnnxRuntimeGenAI;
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
/// Thread safety: an instance is safe for concurrent use. Each call creates its own generator, and
/// the model, tokenizer and decoder are shared. <see cref="Dispose()"/> waits for running calls,
/// and calls that start afterwards throw <see cref="ObjectDisposedException"/>. An open stream
/// keeps the model alive until it is disposed, and its next step throws <see cref="ObjectDisposedException"/>.
/// </para>
/// </remarks>
public sealed class Maya1 : ITextToSpeech<Maya1GenerationOptions>
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly int[] _endTokenIds;
    private readonly SNAC _decoder;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private readonly LifetimeGuard _lifetime = new(typeof(Maya1));

    /// <summary>
    /// The values used for options left unset: temperature 0.4, top-k 50, top-p 0.9, repetition
    /// penalty 1.1, sampling on, a friendly young female voice and at most 1000 new tokens.
    /// </summary>
    public Maya1GenerationOptions DefaultOptions => Maya1GenerationOptions.ModelDefaults;

    /// <summary>
    /// Initializes a new instance of the <see cref="Maya1"/> class from a model directory path.
    /// </summary>
    /// <param name="modelPath">The directory path containing the ONNX model files.</param>
    /// <param name="snacDecoderPath">The path to the SNAC decoder model.</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The language model and the SNAC decoder run on CPU by default.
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

        _ownsModel = true;
        _ownsDecoder = true;

        try
        {
            _model = GenAiModelLoader.Load(modelPath, runtimeOptions);
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            _decoder = new SNAC(snacDecoderPath, SNACConfig.SNAC24kHz, runtimeOptions);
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
    /// ONNX Runtime settings for the SNAC decoder. Unset values use this model's defaults. The SNAC decoder runs on CPU by default.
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

        _ownsModel = ownsModel;
        _ownsDecoder = true;
        _model = model;

        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            _decoder = new SNAC(snacDecoderPath, SNACConfig.SNAC24kHz, runtimeOptions);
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
    /// <param name="text">The text to speak.</param>
    /// <param name="description">The voice description or style to apply.</param>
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

    internal static void CheckDescription(string description, string paramName)
    {
        if (string.IsNullOrEmpty(description))
            throw new ArgumentException("Description cannot be null or empty", paramName);

        if (description.Contains('"'))
            throw new ArgumentException("Description cannot contain a double quote (\"), because the prompt puts it inside description=\"...\".", paramName);
    }

    /// <summary>
    /// Creates the prompt token sequence, including Maya1 control and audio start tokens.
    /// </summary>
    /// <param name="text">The text to speak.</param>
    /// <param name="description">The voice description or style to apply.</param>
    /// <returns>An array of integer tokens representing the formatted prompt.</returns>
    /// <remarks>
    /// This method creates a prompt structure with special tokens (BOS, SOH, TextEOT, EOH, SOA,
    /// CodeStart) that are required by the Maya1 model architecture.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="text"/> is null, empty or whitespace, when
    /// <paramref name="description"/> is null or empty, or when <paramref name="description"/>
    /// contains a double quote.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int[] BuildPromptTokens(string text, string description)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);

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

        promptTokens[writeIndex++] = Maya1SpecialTokens.BOS;
        promptTokens[writeIndex++] = Maya1SpecialTokens.SOH;
        promptTokens[writeIndex++] = Maya1SpecialTokens.BOS;

        if (textTokenCount > 0)
        {
            var sequence = textTokenSequences[0];
            for (int i = 0; i < textTokenCount; i++)
            {
                promptTokens[writeIndex++] = sequence[i];
            }
        }

        promptTokens[writeIndex++] = Maya1SpecialTokens.TextEOT;
        promptTokens[writeIndex++] = Maya1SpecialTokens.EOH;
        promptTokens[writeIndex++] = Maya1SpecialTokens.SOA;
        promptTokens[writeIndex] = Maya1SpecialTokens.CodeStart;

        return promptTokens;
    }

    #endregion Prompt Building

    #region Token Generation

    /// <summary>
    /// Merges <paramref name="options"/> over <see cref="DefaultOptions"/> and checks the result.
    /// </summary>
    private Maya1GenerationOptions Resolve(Maya1GenerationOptions? options)
    {
        var resolved = (options ?? new Maya1GenerationOptions()).WithDefaults(DefaultOptions);
        resolved.Validate();
        return resolved;
    }

    /// <summary>
    /// Generates the token sequence for text synchronously.
    /// </summary>
    /// <param name="text">The text to generate tokens for.</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between tokens.</param>
    /// <returns>
    /// The generated tokens, without the prompt and without the end token (genai_config.json
    /// <c>eos_token_id</c>) that stopped generation.
    /// </returns>
    /// <remarks>
    /// Generation runs until an end token or <see cref="Maya1GenerationOptions.MaxNewTokens"/>. If
    /// <see cref="Maya1GenerationOptions.DetectRepetitionLoops"/> is enabled, it also stops
    /// when the last 14 tokens are the same 7 tokens twice, and the repeat is not returned.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// The text is null, empty or whitespace, the description is invalid, or
    /// <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] GenerateTokens(string text, Maya1GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var resolved = CheckRequest(text, options);
        return GenerateSequences(text, resolved, cancellationToken)[0];
    }

    /// <summary>
    /// Generates <see cref="BeamSearchOptions.NumReturnSequences"/> candidate token sequences,
    /// best first, with <see cref="Maya1GenerationOptions.Beams"/>. Without beam search it
    /// returns one sequence. Decode a sequence with <see cref="DecodeAudioTokens"/>.
    /// </summary>
    /// <param name="text">The text to generate tokens for.</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between model steps.</param>
    /// <remarks>
    /// With <see cref="Maya1GenerationOptions.DetectRepetitionLoops"/>, each beam search
    /// result is cut before its first repeated frame after the search, which does not stop it early.
    /// </remarks>
    /// <exception cref="ArgumentException">The text is null, empty or whitespace, or the description is invalid.</exception>
    public IReadOnlyList<long[]> GenerateTokenSequences(
        string text, Maya1GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        return GenerateSequences(text, Resolve(options), cancellationToken);
    }

    private static void RequireSingleSequence(Maya1GenerationOptions options)
    {
        if (options.Beams is { NumReturnSequences: > 1 } beams)
        {
            throw new ArgumentException(
                $"{nameof(beams.NumReturnSequences)} is {beams.NumReturnSequences}, but this method returns " +
                $"one result. Use {nameof(GenerateTokenSequences)} and {nameof(DecodeAudioTokens)}.",
                nameof(options));
        }
    }

    // outcome receives whether the first sequence reached the length limit.
    private long[][] GenerateSequences(
        string text, Maya1GenerationOptions options, CancellationToken cancellationToken, GenerationOutcome? outcome = null)
    {
        using var lifetime = _lifetime.Enter();
        cancellationToken.ThrowIfCancellationRequested();
        var promptTokens = BuildPromptTokens(text, options.Description!);

        using var generatorParams = new GeneratorParams(_model);
        UpdateGeneratorParamsFromOptions(generatorParams, options, promptTokens.Length);
        var generator = new Generator(_model, generatorParams);

        try
        {
            generator.AppendTokens(promptTokens);

            if (options.Beams is { NumBeams: > 1 })
            {
                // Sequences are read only after the search (see ReadBeamSequences).
                while (!generator.IsDone())
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    generator.GenerateNextToken();
                }
                var beamResults = ReadBeams(generator, options, promptTokens.Length);
                for (int i = 0; i < beamResults.Length; i++)
                {
                    bool reached = GenerationLimit.WarnIfReached("Maya1", beamResults[i], OptionChecks.Required(options.MaxNewTokens));
                    if (i == 0 && outcome is not null)
                        outcome.ReachedLengthLimit = reached;
                }
                return beamResults;
            }

            var tokenList = new List<long>();
            var loopDetector = options.DetectRepetitionLoops == true ? new Maya1RepetitionDetector() : null;
            int sequenceLength = generator.GetSequence(0).Length;

            // GenAI stops at max_length or on an end token. The token that fills max_length is
            // kept, end tokens are not returned.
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
                    WarnRepetitionStop(tokenList.Count);
                    break;
                }
            }

            // Removing a repeat leaves the list below the limit, so a loop stop is not reported.
            bool reachedLimit = GenerationLimit.WarnIfReached(
                "Maya1", CollectionsMarshal.AsSpan(tokenList), OptionChecks.Required(options.MaxNewTokens));
            if (outcome is not null)
                outcome.ReachedLengthLimit = reachedLimit;
            return [[.. tokenList]];
        }
        finally
        {
            generator.Dispose();
        }
    }

    private long[][] ReadBeams(Generator generator, Maya1GenerationOptions options, int promptLength)
    {
        // The end tokens of genai_config.json are Maya1's only stop tokens.
        var results = GenAiTokens.ReadBeamSequences(
            generator, options.Beams!.NumReturnSequences, promptLength, _endTokenIds, stopTokenId: null);
        if (options.DetectRepetitionLoops == true)
        {
            for (int i = 0; i < results.Length; i++)
            {
                var cut = Maya1RepetitionDetector.CutAtRepeat(results[i]);
                if (cut.Length != results[i].Length)
                    WarnRepetitionStop(cut.Length);
                results[i] = cut;
            }
        }
        return results;
    }

    /// <summary>
    /// Warns that <see cref="Maya1GenerationOptions.DetectRepetitionLoops"/> ended a sequence,
    /// which also happens when the speech needed the repeated frame.
    /// </summary>
    private static void WarnRepetitionStop(int keptTokens) =>
        Trace.TraceWarning(
            $"Maya1 stopped after {keptTokens} tokens because a SNAC frame repeated (DetectRepetitionLoops). " +
            "If the audio ends early, turn DetectRepetitionLoops off.");

    #endregion Token Generation

    #region Async Token Generation

    /// <summary>
    /// Generates the token sequence for text asynchronously and yields tokens as
    /// they are generated.
    /// </summary>
    /// <param name="text">The text to generate tokens for.</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">A cancellation token to stop generation.</param>
    /// <returns>
    /// The tokens <see cref="GenerateTokens"/> returns, yielded as they are generated.
    /// </returns>
    /// <remarks>
    /// If <see cref="Maya1GenerationOptions.DetectRepetitionLoops"/> is enabled, the newest
    /// six tokens are held back until they cannot be part of a repeated frame, so a repeat is
    /// never yielded. With beam search the beams change until the search ends, so the tokens of
    /// the best sequence are yielded after generation.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// The text is null, empty or whitespace, the description is invalid, or
    /// <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1.
    /// </exception>
    /// <exception cref="OperationCanceledException">
    /// Thrown when the cancellation token is signaled.
    /// </exception>
    public IAsyncEnumerable<long> GenerateTokensAsync(
        string text,
        Maya1GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var resolved = CheckRequest(text, options);
        return GenerateTokensCoreAsync(text, resolved, cancellationToken);
    }

    // outcome receives whether generation reached the length limit.
    private async IAsyncEnumerable<long> GenerateTokensCoreAsync(
        string text,
        Maya1GenerationOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken,
        GenerationOutcome? outcome = null)
    {
        var promptTokens = BuildPromptTokens(text, options.Description!);

        var guarded = GuardedGenerator.Create(
            _lifetime, _model, generatorParams => UpdateGeneratorParamsFromOptions(generatorParams, options, promptTokens.Length));
        var generator = guarded.Generator;

        try
        {
            guarded.AppendTokens(promptTokens);

            if (options.Beams is { NumBeams: > 1 })
            {
                while (!generator.IsDone())
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
                    guarded.GenerateNextToken();
                }

                var best = ReadBeams(generator, options, promptTokens.Length)[0];
                bool reached = GenerationLimit.WarnIfReached("Maya1", best, OptionChecks.Required(options.MaxNewTokens));
                if (outcome is not null)
                    outcome.ReachedLengthLimit = reached;
                foreach (var token in best)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    yield return token;
                }
                yield break;
            }

            // With loop detection on, the newest tokens are held back until they cannot complete a
            // repeated frame, so the repeat is never yielded. That delays output by six tokens.
            var loopDetector = options.DetectRepetitionLoops == true ? new Maya1RepetitionDetector() : null;
            var pending = loopDetector is null ? null : new Queue<long>(Maya1RepetitionDetector.FrameTokens);
            int sequenceLength = generator.GetSequence(0).Length;
            int maxNewTokens = OptionChecks.Required(options.MaxNewTokens);
            int newTokens = 0;

            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();

                // GenerateNextToken blocks for a full model step. Yielding first keeps each step
                // off the caller's synchronization context.
                await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
                guarded.GenerateNextToken();

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long token))
                    continue;

                // The held-back tokens and this one are the repeated copy.
                if (loopDetector?.Add(token) == true)
                {
                    WarnRepetitionStop(newTokens + 1 - Maya1RepetitionDetector.FrameTokens);
                    yield break;
                }

                // Reported before the token is yielded, so a caller that stops after the last
                // token still gets the warning.
                if (++newTokens == maxNewTokens)
                {
                    GenerationLimit.Warn("Maya1", maxNewTokens);
                    if (outcome is not null)
                        outcome.ReachedLengthLimit = true;
                }

                if (loopDetector is null)
                {
                    yield return token;
                    continue;
                }

                pending!.Enqueue(token);
                if (pending.Count == Maya1RepetitionDetector.FrameTokens)
                    yield return pending.Dequeue();
            }

            while (pending?.Count > 0)
                yield return pending.Dequeue();
        }
        finally
        {
            guarded.Dispose();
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
    /// Audio tokens are those that fall between the CodeStart and CodeEnd special tokens, which
    /// represent audio codes for the decoder.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        using var lifetime = _lifetime.Enter();
        return Maya1TokenConverter.ExtractAudioTokens(allTokens, Maya1SpecialTokens.CodeEnd);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal long[] ExtractAudioTokens(long[] allTokens)
    {
        using var lifetime = _lifetime.Enter();
        return ExtractAudioTokens(allTokens.AsSpan());
    }

    #endregion Audio Token Extraction

    #region Speech Generation

    /// <summary>
    /// Decodes one generated token sequence to audio, as <see cref="Generate"/> does, including
    /// the trim of the first 2048 warmup samples.
    /// </summary>
    /// <param name="tokens">Tokens from <see cref="GenerateTokenSequences"/> or <see cref="GenerateTokens"/>.</param>
    /// <returns>
    /// Audio samples, empty when the tokens hold no complete 7-token SNAC frame. The stream yields
    /// no audio in that case either.
    /// </returns>
    public float[] DecodeAudioTokens(ReadOnlySpan<long> tokens)
    {
        using var lifetime = _lifetime.Enter();
        var audioTokens = ExtractAudioTokens(tokens);
        if (audioTokens.Length < SnacTokensPerFrame)
        {
            Trace.TraceWarning(
                $"Maya1 generated {audioTokens.Length} audio tokens, fewer than one {SnacTokensPerFrame}-token frame.");
            return [];
        }

        var snacCodes = Maya1TokenConverter.ConvertTokensToSnacCodes(audioTokens.AsSpan(), Maya1SpecialTokens.CodeEnd);
        var audio = DecodeAndDispose(snacCodes);
        return audio.Length > WarmupSamples ? audio[WarmupSamples..] : audio;
    }

    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => _decoder.SampleRate;

    /// <summary>
    /// Generates speech in the voice of <see cref="Maya1GenerationOptions.Description"/>. The
    /// tokens are converted to SNAC codes and decoded, and the first 2048 samples (the decoder
    /// warmup) are dropped.
    /// </summary>
    /// <param name="text">The text to speak.</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between tokens.</param>
    /// <exception cref="ArgumentException">
    /// The text is null, empty or whitespace, the description is invalid, or
    /// <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1.
    /// </exception>
    /// <exception cref="CodecException">The generated tokens cannot be decoded.</exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public AudioResult Generate(string text, Maya1GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var resolved = CheckRequest(text, options);
        try
        {
            var outcome = new GenerationOutcome();
            var tokens = GenerateSequences(text, resolved, cancellationToken, outcome)[0];
            return new(DecodeAudioTokens(tokens), SampleRate) { ReachedLengthLimit = outcome.ReachedLengthLimit };
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not OperationCanceledException and not ObjectDisposedException)
        {
            throw new CodecException($"Failed to generate speech: {ex.Message}", "Maya1", CodecOperation.Decoding, text, ex);
        }
    }

    /// <summary>
    /// Streams audio in chunks of <see cref="Maya1GenerationOptions.StreamChunkFrames"/> SNAC
    /// frames. Each chunk is decoded with four SNAC frames of context on both sides, so the joined
    /// chunks match <see cref="Generate"/> without clicks at the joins. A chunk is decoded once the
    /// four frames after it have been generated. With beam search the first chunk is yielded after
    /// generation ends.
    /// </summary>
    /// <param name="text">The text to speak.</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">A cancellation token to stop generation.</param>
    /// <exception cref="ArgumentException">
    /// The text is null, empty or whitespace, the description is invalid, or
    /// <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1.
    /// </exception>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(
        string text, Maya1GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var resolved = CheckRequest(text, options);
        return StreamResults(text, resolved, cancellationToken);
    }

    private async IAsyncEnumerable<AudioResult> StreamResults(
        string text, Maya1GenerationOptions options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        int framesPerChunk = OptionChecks.Required(options.StreamChunkFrames);
        var stream = new SnacStreamDecoder(_decoder);
        var frameCodes = new long[SnacTokensPerFrame];
        int filled = 0;
        int warmupRemaining = WarmupSamples;
        var outcome = new GenerationOutcome();

        await foreach (var token in GenerateTokensCoreAsync(text, options, cancellationToken, outcome).ConfigureAwait(false))
        {
            // End tokens never reach this loop (GenAiTokens.TryReadNewToken drops them), so only
            // non-audio tokens need skipping.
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
                    yield return new AudioResult(audioChunk, SampleRate);
            }
        }

        // Generate decodes no audio when no frame is complete, so neither does the stream. The
        // last result carries the length limit flag, even when no audio is left.
        var rest = TrimWarmup(stream.Flush(), ref warmupRemaining);
        if (rest.Length > 0 || outcome.ReachedLengthLimit)
            yield return new AudioResult(rest, SampleRate) { ReachedLengthLimit = outcome.ReachedLengthLimit };
    }

    /// <summary>
    /// Checks the arguments of a generation call before any work starts, so the streaming call
    /// reports them when it is called rather than when it is first enumerated.
    /// </summary>
    private Maya1GenerationOptions CheckRequest(string text, Maya1GenerationOptions? options)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var resolved = Resolve(options);
        RequireSingleSequence(resolved);
        return resolved;
    }

    /// <summary>
    /// Drops the first <see cref="WarmupSamples"/> samples of the stream, as <see cref="Generate"/> does.
    /// </summary>
    private static float[] TrimWarmup(float[] audio, ref int warmupRemaining)
    {
        int trim = Math.Min(warmupRemaining, audio.Length);
        warmupRemaining -= trim;
        return trim == 0 ? audio : audio[trim..];
    }

    #endregion Speech Generation

    #region Private Methods

    private static void UpdateGeneratorParamsFromOptions(GeneratorParams generatorParams, Maya1GenerationOptions options, int promptLength)
    {
        GenAiSearchOptions.ApplyLengthAndBeams(
            generatorParams, promptLength, OptionChecks.Required(options.MaxNewTokens), OptionChecks.Required(options.MinNewTokens), contextLimit: null,
            options.Beams, options.PastPresentShareBuffer);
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
        // Open streams hold leases, so the release waits for the last one.
        if (disposing)
            _lifetime.TryDispose(ReleaseResources);
    }

    private void ReleaseResources()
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
    }

    /// <summary>
    /// Releases all resources used by the <see cref="Maya1"/> instance.
    /// </summary>
    /// <remarks>
    /// Waits for running calls, then releases the tokenizer, the decoder (if owned) and the model
    /// (if owned). An open stream delays the release until the stream is disposed.
    /// </remarks>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}