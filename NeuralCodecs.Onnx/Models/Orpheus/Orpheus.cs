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
using System.Text;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Orpheus text-to-speech model using ONNX Runtime GenAI. It generates SNAC audio codec tokens
/// from text and supports multiple voices and emotive tags.
/// </summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use. Each call creates its own generator, and
/// the model, tokenizer and decoder are shared. <see cref="Dispose()"/> waits for running calls,
/// and calls that start afterwards throw <see cref="ObjectDisposedException"/>. An open stream
/// keeps the model alive until it is disposed, and its next step throws <see cref="ObjectDisposedException"/>.
/// </remarks>
public sealed class Orpheus : ITextToSpeech<OrpheusGenerationOptions>
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly int[] _endTokenIds;
    private readonly SNAC _decoder;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private readonly LifetimeGuard _lifetime = new(typeof(Orpheus));

    /// <summary>
    /// The values used for options left unset: temperature 0.6, top-k 50, top-p 0.9, repetition
    /// penalty 1.15, sampling on, voice "tara" and at most 2048 new tokens.
    /// </summary>
    public OrpheusGenerationOptions DefaultOptions => OrpheusGenerationOptions.ModelDefaults;

    /// <summary>
    /// Initializes the Orpheus TTS model from a model path.
    /// </summary>
    /// <param name="modelPath">Path to the Orpheus ONNX model directory</param>
    /// <param name="snacDecoderPath">Path to the SNAC decoder ONNX model file</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The language model and the SNAC decoder run on CPU by default.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="modelPath"/> is null or empty.</exception>
    /// <exception cref="ArgumentException"><paramref name="snacDecoderPath"/> is null or empty.</exception>
    /// <exception cref="LoadException">
    /// The model directory does not exist, the model, tokenizer or SNAC decoder cannot be loaded,
    /// or the tokenizer does not encode the prompt template markers as single tokens.
    /// </exception>
    public Orpheus(string modelPath, string snacDecoderPath, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));
        ArgumentException.ThrowIfNullOrEmpty(snacDecoderPath);

        if (!Directory.Exists(modelPath))
            throw new LoadException($"Model directory not found: {modelPath}", "Orpheus", modelPath);

        _ownsModel = true;
        _ownsDecoder = true;
        try
        {
            _model = GenAiModelLoader.Load(modelPath, runtimeOptions);
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            CheckPromptTokens(_tokenizer);
            _decoder = new SNAC(snacDecoderPath, SNACConfig.SNAC24kHz, runtimeOptions);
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
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings for the SNAC decoder. Unset values use this model's defaults. The SNAC decoder runs on CPU by default.
    /// </param>
    /// <param name="ownsModel">
    /// Whether this instance disposes <paramref name="model"/>. Ownership passes only when the
    /// constructor succeeds: if it throws, the model is not disposed and the caller still owns it.
    /// </param>
    /// <exception cref="ArgumentNullException"><paramref name="model"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="snacDecoderPath"/> is null or empty.</exception>
    /// <exception cref="LoadException">
    /// The tokenizer or the SNAC decoder cannot be loaded, or the tokenizer does not encode the
    /// prompt template markers as single tokens.
    /// </exception>
    public Orpheus(Model model, string snacDecoderPath, OnnxRuntimeOptions? runtimeOptions = null, bool ownsModel = true)
    {
        if (model is null)
            throw new ArgumentNullException(nameof(model));
        ArgumentException.ThrowIfNullOrEmpty(snacDecoderPath);

        _ownsModel = ownsModel;
        _ownsDecoder = true;
        _model = model;
        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            CheckPromptTokens(_tokenizer);
            _decoder = new SNAC(snacDecoderPath, SNACConfig.SNAC24kHz, runtimeOptions);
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
    /// <param name="ownsModel">Whether this instance disposes <paramref name="model"/>.</param>
    /// <param name="ownsDecoder">Whether this instance disposes <paramref name="decoder"/>.</param>
    /// <remarks>
    /// Ownership passes only when the constructor succeeds: if it throws, neither the model nor
    /// the decoder is disposed, and the caller still owns both.
    /// </remarks>
    /// <exception cref="ArgumentNullException"><paramref name="model"/> or <paramref name="decoder"/> is null.</exception>
    /// <exception cref="LoadException">
    /// The tokenizer cannot be created from the model, or it does not encode the prompt template
    /// markers as single tokens.
    /// </exception>
    public Orpheus(Model model, SNAC decoder, bool ownsModel = true, bool ownsDecoder = true)
    {
        if (model is null)
            throw new ArgumentNullException(nameof(model));
        if (decoder is null)
            throw new ArgumentNullException(nameof(decoder));

        _ownsModel = ownsModel;
        _ownsDecoder = ownsDecoder;
        _model = model;
        _decoder = decoder;
        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            CheckPromptTokens(_tokenizer);
        }
        catch (Exception ex)
        {
            _tokenizer?.Dispose();
            if (ex is LoadException)
                throw;
            throw new LoadException($"Failed to initialize Orpheus model: {ex.Message}", ex, "Orpheus", "");
        }
    }

    #region Prompt Formatting

    /// <summary>
    /// Formats a text prompt with the Orpheus TTS template.
    /// Format: &lt;custom_token_3&gt;&lt;|begin_of_text|&gt;{voice}: {text}&lt;|eot_id|&gt;&lt;custom_token_4&gt;&lt;custom_token_5&gt;&lt;custom_token_1&gt;
    /// </summary>
    /// <param name="text">Text to speak</param>
    /// <param name="voice">Voice name from <see cref="OrpheusVoices"/>, ignoring case.</param>
    /// <param name="useSpecialTokens">Whether to add special tokens</param>
    /// <returns>Formatted prompt string</returns>
    /// <exception cref="ArgumentException">The text is null, empty or whitespace, or the voice is null or unknown.</exception>
    public string FormatPrompt(string text, string voice = OrpheusVoices.Tara, bool useSpecialTokens = true)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);

        if (!OrpheusVoices.IsValid(voice))
            throw new ArgumentException($"Invalid voice '{voice}'. Valid options: {string.Join(", ", OrpheusVoices.All)}", nameof(voice));

        voice = voice.ToLowerInvariant();

        string content = $"{voice}: {text}";
        return useSpecialTokens ? WrapInTemplate(content) : content;
    }

    private static string WrapInTemplate(string content) =>
        $"{PromptStart}{content}{PromptEnd}";

    private const string PromptStart = "<custom_token_3><|begin_of_text|>";
    private const string PromptEnd = "<|eot_id|><custom_token_4><custom_token_5><custom_token_1>";

    // Token ids of the template markers in the Orpheus tokenizer.
    private static readonly int[] PromptStartIds = [128259, 128000];
    private static readonly int[] PromptEndIds = [128009, 128260, 128261, 128257];
    private const int BeginOfTextId = 128000;

    /// <summary>
    /// Checks that the tokenizer encodes the template markers of <see cref="FormatPrompt"/> as the
    /// single tokens the model was trained on. A tokenizer without the Orpheus added tokens would
    /// split them into text and degrade the output without an error.
    /// </summary>
    /// <exception cref="LoadException">The tokenizer encodes a marker differently.</exception>
    internal static void CheckPromptTokens(Tokenizer tokenizer)
    {
        string prompt = WrapInTemplate($"{OrpheusVoices.Tara}: a");
        using var sequences = tokenizer.Encode(prompt);
        var ids = sequences[0];

        // The tokenizer may add its own <|begin_of_text|> before the prompt.
        int start = ids.Length > 0 && ids[0] == BeginOfTextId ? 1 : 0;
        bool matches = ids.Length >= start + PromptStartIds.Length + PromptEndIds.Length + 1
            && ids.Slice(start, PromptStartIds.Length).SequenceEqual(PromptStartIds)
            && ids[^PromptEndIds.Length..].SequenceEqual(PromptEndIds);
        if (!matches)
        {
            throw new LoadException(
                $"The tokenizer encodes '{prompt}' as [{string.Join(", ", ids.ToArray())}]. The prompt needs " +
                $"{PromptStart} as [{string.Join(", ", PromptStartIds)}] and {PromptEnd} as " +
                $"[{string.Join(", ", PromptEndIds)}]. Use the tokenizer files of the Orpheus model.",
                "Orpheus", "");
        }
    }

    /// <summary>
    /// Formats a prompt with emotive tags for expressive speech.
    /// </summary>
    /// <param name="text">Base text</param>
    /// <param name="emotiveTag">Emotive tag to insert, one of <see cref="OrpheusEmotiveTags.All"/>.</param>
    /// <param name="position">
    /// 0-based character index to insert the tag at, or -1 for the end. A tag at the end follows a
    /// space. A tag elsewhere is followed by a space.
    /// </param>
    /// <returns>Text with emotive tag inserted</returns>
    /// <exception cref="ArgumentNullException"><paramref name="text"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="emotiveTag"/> is not in <see cref="OrpheusEmotiveTags.All"/>.</exception>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="position"/> is below -1 or above the length of <paramref name="text"/>.
    /// </exception>
    public static string AddEmotiveTag(string text, string emotiveTag, int position = -1)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (emotiveTag is null || !OrpheusEmotiveTags.All.Contains(emotiveTag))
        {
            throw new ArgumentException(
                $"Unknown emotive tag '{emotiveTag}'. Valid tags: {string.Join(", ", OrpheusEmotiveTags.All)}", nameof(emotiveTag));
        }
        ArgumentOutOfRangeException.ThrowIfLessThan(position, -1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(position, text.Length);

        if (position == -1 || position == text.Length)
            return text + " " + emotiveTag;

        return text.Insert(position, emotiveTag + " ");
    }

    /// <summary>
    /// Number of prompt tokens <see cref="GenerateTokens"/> sends for these arguments.
    /// </summary>
    internal int CountPromptTokens(string text, OrpheusGenerationOptions? options = null)
    {
        var resolved = Resolve(options);
        using var sequences = _tokenizer.Encode(FormatPrompt(text, OptionChecks.Required(resolved.Voice), OptionChecks.Required(resolved.UseSpecialTokens)));
        return sequences[0].Length;
    }

    /// <summary>
    /// Merges <paramref name="options"/> over <see cref="DefaultOptions"/> and checks the result.
    /// </summary>
    private OrpheusGenerationOptions Resolve(OrpheusGenerationOptions? options)
    {
        var resolved = (options ?? new OrpheusGenerationOptions()).WithDefaults(DefaultOptions);
        resolved.Validate();
        return resolved;
    }

    #endregion Prompt Formatting

    #region Synchronous Token Generation

    /// <summary>
    /// Generates audio tokens from text using the Orpheus TTS model.
    /// </summary>
    /// <param name="text">Text to speak</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between tokens.</param>
    /// <returns>
    /// The generated tokens without the prompt. When <see cref="OrpheusGenerationOptions.StopTokenId"/>
    /// stopped generation, it is the last token. End tokens from genai_config.json
    /// <c>eos_token_id</c> are not returned. <see cref="DecodeAudioTokens"/> ignores non-audio tokens.
    /// </returns>
    /// <exception cref="ArgumentException">
    /// The text is null, empty or whitespace, or <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] GenerateTokens(string text, OrpheusGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var resolved = CheckRequest(text, options);
        return GenerateSequences(text, resolved, cancellationToken)[0];
    }

    /// <summary>
    /// Generates <see cref="BeamSearchOptions.NumReturnSequences"/> candidate token sequences,
    /// best first, with <see cref="OrpheusGenerationOptions.Beams"/>. Without beam search it
    /// returns one sequence. Decode a sequence with <see cref="DecodeAudioTokens"/>.
    /// </summary>
    /// <param name="text">Text to speak</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between model steps.</param>
    /// <remarks>
    /// Beam search scores whole sequences, including the tokens the model produces after
    /// <see cref="OrpheusGenerationOptions.StopTokenId"/>, which are then removed from the results.
    /// A sequence that reached the stop token keeps it as its last token, as in
    /// <see cref="GenerateTokens"/>.
    /// </remarks>
    /// <exception cref="ArgumentException">The text is null, empty or whitespace.</exception>
    public IReadOnlyList<long[]> GenerateTokenSequences(
        string text, OrpheusGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        return GenerateSequences(text, Resolve(options), cancellationToken);
    }

    private static void RequireSingleSequence(OrpheusGenerationOptions options)
    {
        if (options.Beams is { NumReturnSequences: > 1 } beams)
        {
            throw new ArgumentException(
                $"{nameof(beams.NumReturnSequences)} is {beams.NumReturnSequences}, but this method returns " +
                $"one result. Use {nameof(GenerateTokenSequences)} and {nameof(DecodeAudioTokens)}.",
                nameof(options));
        }
    }

    private static int? StopToken(OrpheusGenerationOptions options) =>
        options.StopTokenId is > 0 and var id ? id : null;

    // outcome receives whether the first sequence reached the length limit.
    private long[][] GenerateSequences(
        string text, OrpheusGenerationOptions options, CancellationToken cancellationToken, GenerationOutcome? outcome = null)
    {
        using var lifetime = _lifetime.Enter();
        cancellationToken.ThrowIfCancellationRequested();
        string prompt = FormatPrompt(text, OptionChecks.Required(options.Voice), OptionChecks.Required(options.UseSpecialTokens));
        var stopToken = StopToken(options);
        using var sequences = _tokenizer.Encode(prompt);

        using var generatorParams = new GeneratorParams(_model);
        UpdateGeneratorParamsFromOptions(generatorParams, options, sequences[0].Length);
        var generator = new Generator(_model, generatorParams);

        try
        {
            generator.AppendTokenSequences(sequences);

            if (options.Beams is { NumBeams: > 1 })
            {
                // Sequences are read only after the search (see ReadBeamSequences).
                while (!generator.IsDone())
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    generator.GenerateNextToken();
                }
                var beamResults = ReadBeams(generator, options, sequences[0].Length);
                for (int i = 0; i < beamResults.Length; i++)
                {
                    bool reached = GenerationLimit.WarnIfReached(
                        "Orpheus", beamResults[i], OptionChecks.Required(options.MaxNewTokens), stopToken);
                    if (i == 0 && outcome is not null)
                        outcome.ReachedLengthLimit = reached;
                }
                return beamResults;
            }

            var allTokens = new List<long>();
            int sequenceLength = generator.GetSequence(0).Length;

            // GenAI stops at max_length or on an end token. The token that fills max_length is
            // kept. End tokens are not returned.
            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                generator.GenerateNextToken();

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long lastToken))
                    continue;

                allTokens.Add(lastToken);

                // StopTokenId defaults to the end-of-speech token (128258). genai_config.json
                // lists only <|eot_id|>, which the model emits 16-45 tokens later, so stopping
                // here skips that tail instead of waiting for GenAI's own stop.
                if (lastToken == stopToken)
                    break;
            }

            bool reachedLimit = GenerationLimit.WarnIfReached(
                "Orpheus", CollectionsMarshal.AsSpan(allTokens), OptionChecks.Required(options.MaxNewTokens), stopToken);
            if (outcome is not null)
                outcome.ReachedLengthLimit = reachedLimit;
            return [[.. allTokens]];
        }
        finally
        {
            generator.Dispose();
        }
    }

    private long[][] ReadBeams(Generator generator, OrpheusGenerationOptions options, int promptLength) =>
        GenAiTokens.ReadBeamSequences(
            generator, options.Beams!.NumReturnSequences, promptLength, _endTokenIds, StopToken(options));

    #endregion Synchronous Token Generation

    #region Async Token Generation

    /// <summary>
    /// Yields each audio token as the model produces it.
    /// </summary>
    /// <param name="text">Text to speak</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>
    /// The tokens <see cref="GenerateTokens"/> returns, including a final
    /// <see cref="OrpheusGenerationOptions.StopTokenId"/>, yielded as they are generated.
    /// </returns>
    /// <remarks>
    /// With beam search the beams change until the search ends, so the tokens of the best
    /// sequence are yielded after generation.
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// The text is null, empty or whitespace, or <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1.
    /// </exception>
    public IAsyncEnumerable<long> GenerateTokensAsync(
        string text,
        OrpheusGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var resolved = CheckRequest(text, options);
        return GenerateTokensCoreAsync(text, resolved, cancellationToken);
    }

    // outcome receives whether generation reached the length limit.
    private async IAsyncEnumerable<long> GenerateTokensCoreAsync(
        string text,
        OrpheusGenerationOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken,
        GenerationOutcome? outcome = null)
    {
        string prompt = FormatPrompt(text, OptionChecks.Required(options.Voice), OptionChecks.Required(options.UseSpecialTokens));
        var stopToken = StopToken(options);
        using var sequences = EncodePrompt(prompt);

        var guarded = GuardedGenerator.Create(
            _lifetime, _model, generatorParams => UpdateGeneratorParamsFromOptions(generatorParams, options, sequences[0].Length));
        var generator = guarded.Generator;

        try
        {
            guarded.AppendTokenSequences(sequences);

            if (options.Beams is { NumBeams: > 1 })
            {
                while (!generator.IsDone())
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
                    guarded.GenerateNextToken();
                }

                var best = ReadBeams(generator, options, sequences[0].Length)[0];
                bool reached = GenerationLimit.WarnIfReached("Orpheus", best, OptionChecks.Required(options.MaxNewTokens), stopToken);
                if (outcome is not null)
                    outcome.ReachedLengthLimit = reached;
                foreach (var token in best)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    yield return token;
                }
                yield break;
            }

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

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long lastToken))
                    continue;

                // Reported before the token is yielded, so a caller that stops after the last
                // token still gets the warning.
                if (++newTokens == maxNewTokens && lastToken != stopToken)
                {
                    GenerationLimit.Warn("Orpheus", maxNewTokens);
                    if (outcome is not null)
                        outcome.ReachedLengthLimit = true;
                }

                yield return lastToken;

                if (lastToken == stopToken)
                    yield break;
            }
        }
        finally
        {
            guarded.Dispose();
        }
    }

    /// <summary>Tokenizes a prompt inside the lifetime guard, for code that cannot hold the guard.</summary>
    private Sequences EncodePrompt(string prompt)
    {
        using var lifetime = _lifetime.Enter();
        return _tokenizer.Encode(prompt);
    }

    #endregion Async Token Generation

    #region Audio Token Extraction

    /// <summary>
    /// Extracts only audio tokens from a sequence of tokens. Audio tokens are those &gt;= 128266 (OrpheusTokenConverter.CODE_TOKEN_OFFSET).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        using var lifetime = _lifetime.Enter();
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
    internal long[] ExtractAudioTokens(long[] allTokens)
    {
        using var lifetime = _lifetime.Enter();
        return ExtractAudioTokens(allTokens.AsSpan());
    }

    #endregion Audio Token Extraction

    #region Speech Generation

    /// <summary>
    /// Decodes one generated token sequence to audio, as <see cref="Generate"/> does.
    /// </summary>
    /// <param name="tokens">Tokens from <see cref="GenerateTokenSequences"/> or <see cref="GenerateTokens"/>.</param>
    /// <returns>
    /// Audio samples, empty when the tokens hold no complete audio frame with valid codes. The
    /// stream yields no audio in that case either.
    /// </returns>
    public float[] DecodeAudioTokens(ReadOnlySpan<long> tokens)
    {
        using var lifetime = _lifetime.Enter();
        var audioTokens = ExtractAudioTokens(tokens);
        if (!OrpheusTokenConverter.TryConvertTokensToSnacCodes(audioTokens, out var codes, out string? error))
        {
            Trace.TraceWarning($"Orpheus generated no decodable audio: {error}");
            return [];
        }

        return DecodeAndDispose(codes);
    }

    /// <inheritdoc/>
    public int SampleRate => _decoder.SampleRate;

    /// <summary>
    /// Generates speech in <see cref="OrpheusGenerationOptions.Voice"/>.
    /// </summary>
    /// <param name="text">Text to speak. It may hold <see cref="OrpheusEmotiveTags"/>.</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between tokens.</param>
    /// <exception cref="ArgumentException">
    /// The text is null, empty or whitespace, or <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1.
    /// </exception>
    /// <exception cref="CodecException">The generated tokens cannot be decoded.</exception>
    public AudioResult Generate(string text, OrpheusGenerationOptions? options = null, CancellationToken cancellationToken = default)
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
            throw new CodecException($"Failed to generate speech: {ex.Message}", "Orpheus", CodecOperation.Decoding, text, ex);
        }
    }

    /// <summary>
    /// Streams audio in chunks of <see cref="OrpheusGenerationOptions.StreamChunkFrames"/> SNAC
    /// frames. Each chunk is decoded with four SNAC frames of context on both sides, so the joined
    /// chunks match <see cref="Generate"/> without clicks at the joins. A chunk is decoded once
    /// the four frames after it have been generated. With beam search the first chunk is yielded
    /// after generation ends.
    /// </summary>
    /// <param name="text">Text to speak. It may hold <see cref="OrpheusEmotiveTags"/>.</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between tokens.</param>
    /// <exception cref="ArgumentException">
    /// The text is null, empty or whitespace, or <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1.
    /// </exception>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(
        string text, OrpheusGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var resolved = CheckRequest(text, options);
        return StreamResults(text, resolved, cancellationToken);
    }

    private async IAsyncEnumerable<AudioResult> StreamResults(
        string text, OrpheusGenerationOptions options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        const int SnacTokensPerFrame = SnacFrames.CodesPerFrame;
        int framesPerChunk = OptionChecks.Required(options.StreamChunkFrames);
        var stream = new SnacStreamDecoder(_decoder);
        var frameTokens = new long[SnacTokensPerFrame];
        var frameCodes = new long[SnacTokensPerFrame];
        int filled = 0;
        int skippedFrames = 0;
        var outcome = new GenerationOutcome();

        await foreach (var token in GenerateTokensCoreAsync(text, options, cancellationToken, outcome).ConfigureAwait(false))
        {
            if (token < OrpheusTokenConverter.CODE_TOKEN_OFFSET)
                continue;

            frameTokens[filled++] = token;
            if (filled < SnacTokensPerFrame)
                continue;

            filled = 0;

            // Same rule as ConvertTokensToSnacCodes: a frame with a wrong-slot token is skipped.
            if (!OrpheusTokenConverter.TryMapFrame(frameTokens, frameCodes))
            {
                skippedFrames++;
                continue;
            }

            stream.AddFrame(frameCodes);
            if (stream.TryDecodeChunk(framesPerChunk) is { Length: > 0 } audioChunk)
                yield return new AudioResult(audioChunk, SampleRate);
        }

        if (skippedFrames > 0)
            Trace.TraceWarning($"Orpheus: skipped {skippedFrames} frames that contain a token for the wrong slot.");

        // The last result carries the length limit flag, even when no audio is left.
        var rest = stream.Flush();
        if (rest.Length > 0 || outcome.ReachedLengthLimit)
            yield return new AudioResult(rest, SampleRate) { ReachedLengthLimit = outcome.ReachedLengthLimit };
    }

    /// <summary>
    /// Checks the arguments of a generation call before any work starts, so the streaming call
    /// reports them when it is called rather than when it is first enumerated.
    /// </summary>
    private OrpheusGenerationOptions CheckRequest(string text, OrpheusGenerationOptions? options)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var resolved = Resolve(options);
        RequireSingleSequence(resolved);
        return resolved;
    }

    #endregion Speech Generation

    #region Utility Methods

    /// <summary>
    /// Decodes token IDs back to text.
    /// </summary>
    internal string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        using var lifetime = _lifetime.Enter();
        using var tokenizerStream = _tokenizer.CreateStream();
        var sb = new StringBuilder();

        foreach (var token in tokens)
        {
            sb.Append(tokenizerStream.Decode((int)token));
        }

        return sb.ToString();
    }

    /// <summary>
    /// Returns a requested runtime service, or null if the service is unsupported.
    /// </summary>
    internal object? GetService(Type serviceType, object? serviceKey = null)
    {
        using var lifetime = _lifetime.Enter();
        return
            serviceKey is not null ? null :
            serviceType == typeof(Model) ? _model :
            serviceType == typeof(Tokenizer) ? _tokenizer :
            serviceType == typeof(SNAC) ? _decoder :
            serviceType?.IsInstanceOfType(this) is true ? this :
            null;
    }

    #endregion Utility Methods

    #region Private Methods

    private static void UpdateGeneratorParamsFromOptions(GeneratorParams generatorParams, OrpheusGenerationOptions options, int promptLength)
    {
        GenAiSearchOptions.ApplyLengthAndBeams(
            generatorParams, promptLength, OptionChecks.Required(options.MaxNewTokens), OptionChecks.Required(options.MinNewTokens), contextLimit: null,
            options.Beams, options.PastPresentShareBuffer);
        GenAiSearchOptions.ApplySampling(generatorParams, options);
    }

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
    /// Releases the tokenizer, and the model and SNAC decoder when this instance created them.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}
