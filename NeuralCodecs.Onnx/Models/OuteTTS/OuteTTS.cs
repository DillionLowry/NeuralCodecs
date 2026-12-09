using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Core.Audio;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using NeuralCodecs.Onnx.Utils;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// OuteTTS text-to-speech model based on OuteAI/Llama-OuteTTS-1.0-1B. It uses DAC (Descript Audio
/// Codec) for audio generation and supports voice cloning through speaker profiles.
/// </summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use. Each call creates its own generators, and
/// the model, tokenizer and DAC decoder are shared. <see cref="Dispose()"/> waits for running calls,
/// and calls that start afterwards throw <see cref="ObjectDisposedException"/>.
/// </remarks>
public class OuteTTS : ITextToSpeech<OuteTTSGenerationOptions>
{
    private readonly Model _model;
    private readonly Microsoft.ML.OnnxRuntimeGenAI.Tokenizer _tokenizer;
    private readonly int[] _endTokenIds;
    // Every token that ends generation, blocked by the C# sampler until MinNewTokens are generated.
    private readonly int[] _stopTokenIds;
    // Holds the decoder, and the encoder when one was given.
    private readonly DAC _dac;
    private readonly bool _hasEncoder;
    private readonly LifetimeGuard _lifetime = new(typeof(OuteTTS));

    /// <summary>
    /// The values used for options left unset: temperature 0.4, top-k 40, top-p 0.9, min-p 0.05,
    /// repetition penalty 1.1 over the last 64 tokens, sampling on, the model's own voice and at
    /// most 7000 new tokens.
    /// </summary>
    public OuteTTSGenerationOptions DefaultOptions => OuteTTSGenerationOptions.ModelDefaults;

    /// <inheritdoc/>
    public int SampleRate => _dac.SampleRate;

    /// <summary>
    /// Initializes the OuteTTS model with decoder only (for generation without voice cloning).
    /// </summary>
    /// <param name="modelPath">Path to the OuteTTS ONNX model directory</param>
    /// <param name="dacDecoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The language model and the DAC run on CPU by default.
    /// </param>
    public OuteTTS(string modelPath, string dacDecoderPath, OnnxRuntimeOptions? runtimeOptions = null)
        : this(modelPath, null, dacDecoderPath, runtimeOptions)
    {
    }

    /// <summary>
    /// Initializes the OuteTTS model with encoder and decoder (for voice cloning).
    /// </summary>
    /// <param name="modelPath">Path to the OuteTTS ONNX model directory</param>
    /// <param name="dacEncoderPath">
    /// Path to the DAC encoder ONNX model. Needed only by <see cref="CreateSpeakerProfile"/>.
    /// Speaking with an existing profile needs no encoder.
    /// </param>
    /// <param name="dacDecoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. The language model and the DAC run on CPU by default.
    /// </param>
    public OuteTTS(string modelPath, string? dacEncoderPath, string dacDecoderPath, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (string.IsNullOrEmpty(dacDecoderPath))
            throw new ArgumentNullException(nameof(dacDecoderPath));

        if (!Directory.Exists(modelPath))
            throw new LoadException($"Model directory not found: {modelPath}", "OuteTTS", modelPath);

        if (!File.Exists(dacDecoderPath))
            throw new LoadException($"DAC decoder not found: {dacDecoderPath}", "OuteTTS-DAC", dacDecoderPath);

        _hasEncoder = !string.IsNullOrEmpty(dacEncoderPath);
        if (_hasEncoder && !File.Exists(dacEncoderPath))
            throw new LoadException($"DAC encoder not found: {dacEncoderPath}", "OuteTTS-DAC", dacEncoderPath!);

        try
        {
            _model = GenAiModelLoader.Load(modelPath, runtimeOptions);
            _tokenizer = new Microsoft.ML.OnnxRuntimeGenAI.Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            _stopTokenIds = [.. _endTokenIds.Append(OuteTTSSpecialTokens.EosTokenId).Append(OuteTTSSpecialTokens.AudioEndTokenId).Distinct()];
            _dac = _hasEncoder
                ? new DAC(dacEncoderPath!, dacDecoderPath, config: DACConfig.DACSpeech, runtimeOptions: runtimeOptions)
                : new DAC(dacDecoderPath, config: DACConfig.DACSpeech, runtimeOptions: runtimeOptions);
        }
        catch (Exception ex)
        {
            _dac?.Dispose();
            _tokenizer?.Dispose();
            _model?.Dispose();

            if (ex is LoadException) throw;
            throw new LoadException($"Failed to load OuteTTS model: {ex.Message}", ex, "OuteTTS", modelPath);
        }
    }

    #region Prompt Formatting

    /// <summary>
    /// Formats a text prompt for OuteTTS generation. OuteTTS v1 format:
    /// &lt;|im_start|&gt;\n&lt;|text_start|&gt;{text}&lt;|text_end|&gt;\n&lt;|audio_start|&gt;\n
    /// When a speaker profile is provided, it includes speaker codes for voice cloning. OuteTTS
    /// 1.0 prompts have no language field, and the model takes the language from the text.
    /// </summary>
    /// <param name="text">Text to speak (normalized, readable text without newlines recommended)</param>
    /// <param name="speaker">Speaker profile for voice cloning - optional</param>
    /// <returns>Formatted prompt string</returns>
    /// <exception cref="ArgumentException">The profile fails <see cref="OuteTTSSpeakerProfile.Validate"/>.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public string FormatPrompt(string text, OuteTTSSpeakerProfile? speaker = null)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentException.ThrowIfNullOrEmpty(text);

        return PromptFormatter.GetCompletionPrompt(text, speaker);
    }

    /// <summary>
    /// Number of prompt tokens <see cref="GenerateTokens"/> sends for these arguments.
    /// </summary>
    internal int CountPromptTokens(string text, OuteTTSGenerationOptions? options = null)
    {
        var resolved = Resolve(options);
        using var sequences = _tokenizer.Encode(FormatPrompt(text, ActiveSpeaker(resolved)));
        return sequences[0].Length;
    }

    /// <summary>
    /// Merges <paramref name="options"/> over <see cref="DefaultOptions"/> and checks the result.
    /// </summary>
    private OuteTTSGenerationOptions Resolve(OuteTTSGenerationOptions? options)
    {
        var resolved = (options ?? new OuteTTSGenerationOptions()).WithDefaults(DefaultOptions);
        resolved.Validate();
        return resolved;
    }

    /// <summary>
    /// The profile to speak with, or null for the model's own voice, which a null or empty
    /// profile selects.
    /// </summary>
    internal static OuteTTSSpeakerProfile? ActiveSpeaker(OuteTTSGenerationOptions options) =>
        options.Speaker is { Words.Count: > 0 } speaker ? speaker : null;

    private static void RequireSingleSequence(OuteTTSGenerationOptions options)
    {
        if (options.Beams is { NumReturnSequences: > 1 } beams)
        {
            throw new ArgumentException(
                $"{nameof(beams.NumReturnSequences)} is {beams.NumReturnSequences}, but this method " +
                $"returns one result. Use {nameof(GenerateTokenSequences)} and {nameof(DecodeAudioTokens)}.",
                nameof(options));
        }
    }

    #endregion Prompt Formatting

    #region Token Generation - Primary API

    /// <summary>
    /// Generates audio tokens from text using the OuteTTS model.
    /// </summary>
    /// <param name="text">Text to speak</param>
    /// <param name="options">
    /// Generation options. Unset values use <see cref="DefaultOptions"/>. The voice is
    /// <see cref="OuteTTSGenerationOptions.Speaker"/>.
    /// </param>
    /// <param name="cancellationToken">Checked before the prompt run and between tokens.</param>
    /// <returns>ReadOnlyMemory containing generated tokens</returns>
    /// <exception cref="ArgumentException">
    /// <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1, the speaker profile is
    /// invalid, or the prompt fills the model's context.
    /// </exception>
    public ReadOnlyMemory<long> GenerateTokens(
        string text, OuteTTSGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var resolved = Resolve(options);
        RequireSingleSequence(resolved);
        return GenerateSequences(text, resolved, cancellationToken)[0];
    }

    /// <summary>
    /// Generates <see cref="BeamSearchOptions.NumReturnSequences"/> candidate token sequences, best
    /// first, with <see cref="OuteTTSGenerationOptions.Beams"/>, which needs <see
    /// cref="OuteTTSGenerationOptions.MinP"/> and <see
    /// cref="OuteTTSGenerationOptions.RepetitionPenaltyRange"/> set to 0. Without beam search it
    /// returns one sequence. Decode a sequence with <see cref="DecodeAudioTokens"/>.
    /// </summary>
    /// <inheritdoc cref="GenerateTokens" path="/param"/>
    public IReadOnlyList<ReadOnlyMemory<long>> GenerateTokenSequences(
        string text, OuteTTSGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        return GenerateSequences(text, Resolve(options), cancellationToken);
    }

    // outcome is set when the first sequence reaches the length limit and never cleared, so one
    // instance can collect several chunks.
    private ReadOnlyMemory<long>[] GenerateSequences(
        string text, OuteTTSGenerationOptions options, CancellationToken cancellationToken, GenerationOutcome? outcome = null)
    {
        using var lifetime = _lifetime.Enter();
        cancellationToken.ThrowIfCancellationRequested();
        string prompt = FormatPrompt(text, ActiveSpeaker(options));

        using var sequences = _tokenizer.Encode(prompt);
        int promptLength = sequences[0].Length;

        using var generatorParams = new GeneratorParams(_model);
        var maxLength = ConfigureGeneratorParams(generatorParams, options, promptLength);

        using var generator = new Generator(_model, generatorParams);
        generator.AppendTokenSequences(sequences);

        ReadOnlyMemory<long>[] results;
        if (options.NeedsSampler)
            results = [GenerateTokensWithSampler(generator, options, maxLength, cancellationToken)];
        else if (options.Beams is { NumBeams: > 1 } beams)
            results = GenerateTokensWithBeams(generator, beams.NumReturnSequences, promptLength, cancellationToken);
        else
            results = [GenerateTokensOptimized(generator, cancellationToken)];

        for (int i = 0; i < results.Length; i++)
        {
            bool reached = GenerationLimit.WarnIfReached(
                "OuteTTS", results[i].Span, maxLength - promptLength, OuteTTSSpecialTokens.AudioEndTokenId);
            if (reached && i == 0 && outcome is not null)
                outcome.ReachedLengthLimit = true;
        }
        return results;
    }

    /// <summary>
    /// Beam search. Beams are reordered while they grow, and reading a sequence finalizes the
    /// search, so the sequences are read only after generation is done.
    /// </summary>
    private ReadOnlyMemory<long>[] GenerateTokensWithBeams(
        Generator generator, int count, int promptLength, CancellationToken cancellationToken)
    {
        while (!generator.IsDone())
        {
            cancellationToken.ThrowIfCancellationRequested();
            generator.GenerateNextToken();
        }

        var results = new ReadOnlyMemory<long>[count];
        for (int i = 0; i < count; i++)
            results[i] = TrimSequence(generator.GetSequence((ulong)i), promptLength, _endTokenIds);
        return results;
    }

    /// <summary>
    /// The generated part of a finished sequence. It stops before an end token (finished beams are
    /// padded after it) and after the audio end token, as the step by step loops do.
    /// </summary>
    internal static long[] TrimSequence(ReadOnlySpan<int> sequence, int promptLength, int[] endTokenIds)
    {
        var tokens = new List<long>(Math.Max(0, sequence.Length - promptLength));
        for (int i = promptLength; i < sequence.Length; i++)
        {
            int token = sequence[i];
            if (token == OuteTTSSpecialTokens.EosTokenId || Array.IndexOf(endTokenIds, token) >= 0)
                break;

            tokens.Add(token);
            if (token == OuteTTSSpecialTokens.AudioEndTokenId)
                break;
        }
        return [.. tokens];
    }

    /// <summary>
    /// Generation loop that samples each token in C# with <see cref="OuteTTSSampler"/>, so min-p
    /// and the windowed repetition penalty apply. Each step reads the logits, picks a token, and
    /// appends it, which runs the model for the next step. End tokens cannot be picked until
    /// <see cref="OuteTTSGenerationOptions.MinNewTokens"/> tokens exist.
    /// </summary>
    /// <param name="generator">Generator with the prompt appended.</param>
    /// <param name="options">Merged options.</param>
    /// <param name="maxLength">Sequence length, prompt included, at which generation stops.</param>
    /// <param name="cancellationToken">Checked between tokens.</param>
    private ReadOnlyMemory<long> GenerateTokensWithSampler(
        Generator generator, OuteTTSGenerationOptions options, int maxLength, CancellationToken cancellationToken)
    {
        var sampler = new OuteTTSSampler(options);
        var minNewTokens = OptionChecks.Required(options.MinNewTokens);
        var tokens = new List<long>(4096);
        Span<int> next = stackalloc int[1];

        while ((int)generator.TokenCount() < maxLength)
        {
            cancellationToken.ThrowIfCancellationRequested();

            int token;
            using (var logits = generator.GetOutput("logits"))
                token = sampler.Next(logits, generator.GetSequence(0),
                    tokens.Count < minNewTokens ? _stopTokenIds : default);

            // End tokens are not returned, as in GenerateTokensOptimized.
            if (token == OuteTTSSpecialTokens.EosTokenId || Array.IndexOf(_endTokenIds, token) >= 0)
                break;

            tokens.Add(token);
            if (token == OuteTTSSpecialTokens.AudioEndTokenId)
                break;

            // The last token that fits needs no model run.
            if ((int)generator.TokenCount() + 1 >= maxLength)
                break;

            next[0] = token;
            generator.AppendTokens(next);
        }

        return tokens.ToArray();
    }

    /// <summary>Applies the merged options and returns GenAI's <c>max_length</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ConfigureGeneratorParams(GeneratorParams generatorParams, OuteTTSGenerationOptions options, int promptLength)
    {
        GenAiSearchOptions.ApplyLengthAndBeams(
            generatorParams, promptLength, OptionChecks.Required(options.MaxNewTokens), OptionChecks.Required(options.MinNewTokens),
            OuteTTSSpecialTokens.TrainedContextLength, options.Beams, options.PastPresentShareBuffer);
        GenAiSearchOptions.ApplySampling(generatorParams, options);
        return GenAiSearchOptions.MaxLength(promptLength, OptionChecks.Required(options.MaxNewTokens), OuteTTSSpecialTokens.TrainedContextLength);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private ReadOnlyMemory<long> GenerateTokensOptimized(Generator generator, CancellationToken cancellationToken)
    {
        const int InitialCapacity = 4096;
        long[] buffer = ArrayPool<long>.Shared.Rent(InitialCapacity);
        int count = 0;

        try
        {
            int sequenceLength = generator.GetSequence(0).Length;

            // GenAI stops at max_length (prompt included) or on an end token. The token that
            // fills max_length is kept. End tokens are not returned.
            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                generator.GenerateNextToken();

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long newToken))
                    continue;

                if (newToken == OuteTTSSpecialTokens.EosTokenId)
                    break;

                if (count >= buffer.Length)
                {
                    GrowBuffer(ref buffer, count + 1);
                }

                buffer[count++] = newToken;

                if (newToken == OuteTTSSpecialTokens.AudioEndTokenId)
                    break;
            }

            var result = new long[count];
            Array.Copy(buffer, 0, result, 0, count);
            return result;
        }
        finally
        {
            ArrayPool<long>.Shared.Return(buffer);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GrowBuffer(ref long[] buffer, int requiredSize)
    {
        int newCapacity = Math.Max(buffer.Length * 2, requiredSize + (requiredSize / 4));
        long[] newBuffer = ArrayPool<long>.Shared.Rent(newCapacity);
        Array.Copy(buffer, 0, newBuffer, 0, Math.Min(buffer.Length, requiredSize));
        ArrayPool<long>.Shared.Return(buffer);
        buffer = newBuffer;
    }

    #endregion Token Generation - Primary API

    #region Audio Token Extraction

    /// <summary>
    /// Extracts only audio tokens from a sequence of tokens: c1 tokens 128256-129279 and c2 tokens
    /// 129281-130304.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal ReadOnlyMemory<long> ExtractAudioTokens(ReadOnlyMemory<long> allTokens)
    {
        using var lifetime = _lifetime.Enter();
        return OuteTTSTokenConverter.ExtractAudioTokens(allTokens.Span);
    }

    #endregion Audio Token Extraction

    #region Speech Generation

    /// <summary>
    /// Generates speech in the voice of <see cref="OuteTTSGenerationOptions.Speaker"/>. An empty
    /// profile, such as <see cref="OuteTTSSpeakerProfile.None"/>, uses the model's own voice. <see
    /// cref="OuteTTSGenerationOptions.GenerationType"/> selects regular, chunked or batch generation.
    /// </summary>
    /// <param name="text">Text to speak</param>
    /// <param name="options">Generation options. Unset values use <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between chunks and tokens.</param>
    /// <exception cref="ArgumentException">
    /// <see cref="BeamSearchOptions.NumReturnSequences"/> is above 1, or the speaker profile is invalid.
    /// </exception>
    /// <exception cref="CodecException">No audio was generated, or decoding failed.</exception>
    public AudioResult Generate(string text, OuteTTSGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        // Held while the batch path waits for its chunks, so Dispose waits for them too.
        using var lifetime = _lifetime.Enter();
        var resolved = CheckRequest(text, options);

        switch (OptionChecks.Required(resolved.GenerationType))
        {
            case OuteTTSGenerationType.Batch:
                return Task.Run(() => GenerateBatchedCoreAsync(text, resolved, cancellationToken), cancellationToken)
                    .GetAwaiter().GetResult();

            case OuteTTSGenerationType.Chunked:
                return GenerateChunked(text, resolved, cancellationToken);

            default:
                return GenerateChunk(text, resolved, cancellationToken);
        }
    }

    /// <summary>
    /// Generates the sentence groups one after another and decodes their codes together, as the
    /// chunked generation of outetts does.
    /// </summary>
    private AudioResult GenerateChunked(string text, OuteTTSGenerationOptions options, CancellationToken cancellationToken)
    {
        try
        {
            var outcome = new GenerationOutcome();
            var chunkCodes = TextChunker.ChunkText(text)
                .Select(chunk => OuteTTSTokenConverter.PairCodes(GenerateSequences(chunk, options, cancellationToken, outcome)[0].Span))
                .ToArray();
            var (allC1, allC2) = JoinBatchCodes(chunkCodes);
            var audio = DecodeCodes(CollectionsMarshal.AsSpan(allC1), CollectionsMarshal.AsSpan(allC2), options);
            return new AudioResult(audio, SampleRate) { ReachedLengthLimit = outcome.ReachedLengthLimit };
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not OperationCanceledException)
        {
            throw new CodecException($"Error generating speech: {ex.Message}", "OuteTTS", CodecOperation.Encoding, innerException: ex);
        }
    }

    /// <summary>
    /// Streams one result per sentence group. OuteTTS decodes whole utterances through DAC, so each
    /// group is generated and decoded separately. The voice is chosen as in <see cref="Generate"/>.
    /// </summary>
    /// <inheritdoc cref="Generate" path="/param"/>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(
        string text, OuteTTSGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var resolved = CheckRequest(text, options);
        return TtsStreaming.PerChunk(
            TextChunker.ChunkText(text, StreamChunkCharacters),
            (chunk, token) => GenerateChunk(chunk, resolved, token),
            cancellationToken);
    }

    /// <summary>
    /// Splits the text into sentence groups and generates up to
    /// <see cref="OuteTTSGenerationOptions.MaxBatchSize"/> of them at the same time, as <see
    /// cref="OuteTTSGenerationType.Batch"/> does, without blocking the calling thread.
    /// </summary>
    /// <inheritdoc cref="Generate" path="/param"/>
    public async Task<AudioResult> GenerateBatchedAsync(
        string text, OuteTTSGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var resolved = CheckRequest(text, options);
        return await GenerateBatchedCoreAsync(text, resolved, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Decodes the audio tokens of a generated sequence to audio.
    /// </summary>
    /// <param name="tokens">Tokens from <see cref="GenerateTokens"/> or <see cref="GenerateTokenSequences"/>.</param>
    /// <param name="applyPostProcessing">
    /// Whether to fade and normalize the audio as <see cref="Generate"/> does by default. See
    /// <see cref="OuteTTSGenerationOptions.ApplyPostProcessing"/>.
    /// </param>
    /// <exception cref="CodecException">The tokens hold no audio frame, or decoding failed.</exception>
    public float[] DecodeAudioTokens(ReadOnlySpan<long> tokens, bool applyPostProcessing = true)
    {
        using var lifetime = _lifetime.Enter();
        return DecodeTokensToAudio(tokens, applyPostProcessing);
    }

    /// <summary>
    /// Checks the arguments of a generation call before any work starts, so the streaming call
    /// reports them when it is called rather than when it is first enumerated.
    /// </summary>
    private OuteTTSGenerationOptions CheckRequest(string text, OuteTTSGenerationOptions? options)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var resolved = Resolve(options);
        RequireSingleSequence(resolved);
        return resolved;
    }

    // This limit keeps the first chunk short enough to reduce initial latency.
    private const int StreamChunkCharacters = 300;

    private AudioResult GenerateChunk(string text, OuteTTSGenerationOptions options, CancellationToken cancellationToken)
    {
        try
        {
            var outcome = new GenerationOutcome();
            var tokens = GenerateSequences(text, options, cancellationToken, outcome)[0];
            var audio = DecodeTokensToAudio(tokens.Span, OptionChecks.Required(options.ApplyPostProcessing));
            return new AudioResult(audio, SampleRate) { ReachedLengthLimit = outcome.ReachedLengthLimit };
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not OperationCanceledException)
        {
            throw new CodecException($"Error generating speech: {ex.Message}", "OuteTTS", CodecOperation.Encoding, innerException: ex);
        }
    }

    private float[] DecodeTokensToAudio(ReadOnlySpan<long> allTokens, bool applyPostProcessing)
    {
        var (c1, c2) = OuteTTSTokenConverter.PairCodes(allTokens);
        if (c1.Length == 0)
        {
            throw new CodecException(
                "No audio tokens were generated",
                "OuteTTS",
                CodecOperation.Encoding);
        }

        return DecodeCodes(c1, c2, applyPostProcessing);
    }

    private float[] DecodeCodes(ReadOnlySpan<int> c1, ReadOnlySpan<int> c2, OuteTTSGenerationOptions options) =>
        DecodeCodes(c1, c2, OptionChecks.Required(options.ApplyPostProcessing));

    /// <summary>
    /// Decodes DAC frames. With post-processing, the frames are decoded in pieces of <see
    /// cref="OuteTTSAudio.DecodingChunkFrames"/>, each piece is faded, and the joined audio is
    /// normalized, as <c>DacInterface.decode</c> does.
    /// </summary>
    private float[] DecodeCodes(ReadOnlySpan<int> c1, ReadOnlySpan<int> c2, bool applyPostProcessing)
    {
        if (!applyPostProcessing)
            return DecodeFrames(c1, c2);

        var pieces = new List<float[]>((c1.Length + OuteTTSAudio.DecodingChunkFrames - 1) / OuteTTSAudio.DecodingChunkFrames);
        for (int start = 0; start < c1.Length; start += OuteTTSAudio.DecodingChunkFrames)
        {
            int count = Math.Min(OuteTTSAudio.DecodingChunkFrames, c1.Length - start);
            var piece = DecodeFrames(c1.Slice(start, count), c2.Slice(start, count));
            OuteTTSAudio.ApplyFade(piece);
            pieces.Add(piece);
        }
        return OuteTTSAudio.Normalize(ConcatenateAudio([.. pieces]));
    }

    private float[] DecodeFrames(ReadOnlySpan<int> c1, ReadOnlySpan<int> c2)
    {
        var dacCodes = OuteTTSTokenConverter.ConvertSeparatedCodebooksToDacCodes(c1, c2);
        try
        {
            return _dac.DecodeOrt(dacCodes);
        }
        finally
        {
            foreach (var ortValue in dacCodes)
            {
                ortValue.Dispose();
            }
        }
    }

    #endregion Speech Generation

    #region Speaker Profiles

    /// <summary>
    /// Creates a speaker profile for voice cloning from reference audio and the time of each word
    /// in it, as <c>create_speaker</c> of outetts does with its Whisper transcription. The word
    /// times can come from any speech recognizer or aligner, such as the words of a Parakeet
    /// transcription with timestamps.
    /// </summary>
    /// <param name="audio">Mono samples of one speaker, at most 20 s. Up to 15 s works best.</param>
    /// <param name="sampleRate">Sample rate of <paramref name="audio"/> in Hz.</param>
    /// <param name="words">The words spoken in the audio, in order.</param>
    /// <param name="transcript">The transcript. Null joins the words with spaces.</param>
    /// <param name="cancellationToken">Checked between encoder windows and words.</param>
    /// <exception cref="CodecException">The model was created without a DAC encoder.</exception>
    /// <exception cref="ArgumentException">The audio or a word time is invalid.</exception>
    public OuteTTSSpeakerProfile CreateSpeakerProfile(
        ReadOnlyMemory<float> audio,
        int sampleRate,
        IReadOnlyList<OuteTTSSpeakerWord> words,
        string? transcript = null,
        CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentNullException.ThrowIfNull(words);
        if (!_hasEncoder)
        {
            throw new CodecException(
                "Creating a speaker profile needs the DAC encoder. Pass dacEncoderPath to the constructor.",
                "OuteTTS",
                CodecOperation.Encoding);
        }

        if (sampleRate != SpeakerProfileBuilder.SampleRate)
            audio = AudioResampler.Resample(audio.ToArray(), sampleRate, SpeakerProfileBuilder.SampleRate);

        return SpeakerProfileBuilder.Build(audio, words, transcript, _dac.Encode, cancellationToken);
    }

    /// <summary>
    /// Reads an audio file and creates a speaker profile from it. See <see
    /// cref="CreateSpeakerProfile"/>.
    /// </summary>
    /// <param name="audioPath">A WAV file, or another format <see cref="AudioFile.Load"/> reads.</param>
    /// <param name="words">The words spoken in the audio, in order.</param>
    /// <param name="transcript">The transcript. Null joins the words with spaces.</param>
    /// <param name="cancellationToken">Checked between encoder windows and words.</param>
    public Task<OuteTTSSpeakerProfile> CreateSpeakerProfileAsync(
        string audioPath,
        IReadOnlyList<OuteTTSSpeakerWord> words,
        string? transcript = null,
        CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrEmpty(audioPath);
        if (!File.Exists(audioPath))
            throw new FileNotFoundException($"Audio file not found: {audioPath}", audioPath);

        return Task.Run(() =>
        {
            // WAV files use the resampler that matches torchaudio, which upstream loads audio with.
            var samples = Path.GetExtension(audioPath).Equals(".wav", StringComparison.OrdinalIgnoreCase)
                ? AudioFile.ReadWavMono(audioPath, SpeakerProfileBuilder.SampleRate)
                : AudioFile.Load(audioPath, SpeakerProfileBuilder.SampleRate);
            return CreateSpeakerProfile(samples, SpeakerProfileBuilder.SampleRate, words, transcript, cancellationToken);
        }, cancellationToken);
    }

    #endregion Speaker Profiles

    #region Batch Generation (Async)

    private async Task<AudioResult> GenerateBatchedCoreAsync(
        string text, OuteTTSGenerationOptions options, CancellationToken cancellationToken)
    {
        try
        {
            var textChunks = TextChunker.ChunkText(text);

            if (textChunks.Length == 0)
                throw new ArgumentException("Text produced no valid chunks", nameof(text));

            // Chunks run concurrently and only ever set the flag, which GenerationOutcome keeps
            // in a volatile field.
            var outcome = new GenerationOutcome();
            using var batchGenerator = new OuteTTSBatchGenerator(this, options, outcome);

            var results = await batchGenerator.GenerateBatchAsync(textChunks, cancellationToken).ConfigureAwait(false);

            var (allC1, allC2) = JoinBatchCodes([.. results.OrderBy(r => r.Id).Select(r => r.Output)]);

            var audio = DecodeCodes(CollectionsMarshal.AsSpan(allC1), CollectionsMarshal.AsSpan(allC2), options);
            return new AudioResult(audio, SampleRate) { ReachedLengthLimit = outcome.ReachedLengthLimit };
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not OperationCanceledException)
        {
            throw new CodecException(
                $"Error in batch speech generation: {ex.Message}",
                "OuteTTS",
                CodecOperation.Encoding,
                innerException: ex);
        }
    }

    /// <summary>
    /// Concatenates the codes of every text chunk in order. A chunk without codes fails the whole
    /// request, because leaving it out would drop its text from the audio.
    /// </summary>
    /// <exception cref="CodecException">A chunk has no audio codes.</exception>
    internal static (List<int> C1, List<int> C2) JoinBatchCodes(IReadOnlyList<(int[] C1, int[] C2)> chunks)
    {
        var allC1 = new List<int>();
        var allC2 = new List<int>();

        for (int i = 0; i < chunks.Count; i++)
        {
            var (c1, c2) = chunks[i];

            if (c1.Length == 0 || c2.Length == 0)
            {
                throw new CodecException(
                    $"No audio tokens were generated for text chunk {i + 1} of {chunks.Count}",
                    "OuteTTS",
                    CodecOperation.Encoding);
            }

            allC1.AddRange(c1);
            allC2.AddRange(c2);
        }

        return (allC1, allC2);
    }

    private sealed class OuteTTSBatchGenerator : AsyncBatchGenerator<string, (int[] c1, int[] c2)>
    {
        private readonly OuteTTS _parent;
        private readonly OuteTTSGenerationOptions _options;
        private readonly GenerationOutcome _outcome;

        public OuteTTSBatchGenerator(OuteTTS parent, OuteTTSGenerationOptions options, GenerationOutcome outcome)
            : base(OptionChecks.Required(options.MaxBatchSize))
        {
            _parent = parent;
            _options = options;
            _outcome = outcome;
        }

        protected override async Task<(int[] c1, int[] c2)> GenerateSingleAsync(string textChunk, int id, CancellationToken cancellationToken)
        {
            return await Task.Run(() =>
            {
                var tokens = _parent.GenerateSequences(textChunk, _options, cancellationToken, _outcome)[0];
                var (c1, c2) = OuteTTSTokenConverter.PairCodes(tokens.Span);
                return (c1, c2);
            }, cancellationToken).ConfigureAwait(false);
        }
    }

    #endregion Batch Generation (Async)

    #region Utility Methods

    /// <summary>
    /// Decodes token IDs to text with the model tokenizer.
    /// </summary>
    internal string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        using var lifetime = _lifetime.Enter();
        if (tokens.IsEmpty)
            return string.Empty;

        using var tokenizerStream = _tokenizer.CreateStream();

        var vsb = new ValueStringBuilder(stackalloc char[256]);
        try
        {
            foreach (var token in tokens)
            {
                var decodedPart = tokenizerStream.Decode((int)token);
                vsb.Append(decodedPart);
            }

            return vsb.ToString();
        }
        finally
        {
            vsb.Dispose();
        }
    }

    /// <summary>
    /// Counts the tokens, the audio code tokens among them, and the audio frames they make (two
    /// codes per frame).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal (int totalTokens, int audioTokens, int timeSteps) GetTokenStats(ReadOnlySpan<long> tokens)
    {
        using var lifetime = _lifetime.Enter();
        return OuteTTSTokenConverter.GetTokenStats(tokens);
    }

    /// <summary>
    /// Returns the DAC codebook count and size, and the first token ID of each codebook.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static (int numCodebooks, int codebookSize, int c1Start, int c2Start) GetDacInfo()
    {
        return OuteTTSTokenConverter.GetDacInfo();
    }

    private static float[] ConcatenateAudio(float[][] audioChunks)
    {
        int totalLength = audioChunks.Sum(chunk => chunk.Length);
        var result = new float[totalLength];
        int offset = 0;

        foreach (var chunk in audioChunks)
        {
            Array.Copy(chunk, 0, result, offset, chunk.Length);
            offset += chunk.Length;
        }

        return result;
    }

    #endregion Utility Methods

    #region IDisposable

    /// <summary>
    /// Releases the managed resources when <paramref name="disposing"/> is true.
    /// </summary>
    /// <param name="disposing">True when called from <see cref="Dispose()"/>.</param>
    protected virtual void Dispose(bool disposing)
    {
        if (disposing && _lifetime.TryDispose())
        {
            _model?.Dispose();
            _tokenizer?.Dispose();
            _dac?.Dispose();
        }
    }

    /// <summary>
    /// Releases the model, tokenizer and DAC sessions.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}

internal ref struct ValueStringBuilder
{
    private char[]? _arrayToReturnToPool;
    private Span<char> _chars;
    private int _pos;

    public ValueStringBuilder(Span<char> initialBuffer)
    {
        _arrayToReturnToPool = null;
        _chars = initialBuffer;
        _pos = 0;
    }

    public int Length => _pos;

    public void Append(string? value)
    {
        if (string.IsNullOrEmpty(value))
            return;

        Append(value.AsSpan());
    }

    public void Append(ReadOnlySpan<char> value)
    {
        if (value.IsEmpty)
            return;

        int newPos = _pos + value.Length;
        if (newPos > _chars.Length)
        {
            Grow(value.Length);
        }

        value.CopyTo(_chars[_pos..]);
        _pos = newPos;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void Grow(int additionalCapacityRequired)
    {
        const int ArrayMaxLength = 0x7FFFFFC7;
        int newCapacity = Math.Max(_chars.Length * 2, _chars.Length + additionalCapacityRequired);

        if ((uint)newCapacity > ArrayMaxLength)
            newCapacity = Math.Max(_chars.Length + additionalCapacityRequired, ArrayMaxLength);

        char[] poolArray = ArrayPool<char>.Shared.Rent(newCapacity);
        _chars[.._pos].CopyTo(poolArray);

        char[]? toReturn = _arrayToReturnToPool;
        _chars = _arrayToReturnToPool = poolArray;

        if (toReturn != null)
        {
            ArrayPool<char>.Shared.Return(toReturn);
        }
    }

    public override string ToString()
    {
        return _chars[.._pos].ToString();
    }

    public void Dispose()
    {
        char[]? toReturn = _arrayToReturnToPool;
        if (toReturn != null)
        {
            _arrayToReturnToPool = null;
            ArrayPool<char>.Shared.Return(toReturn);
        }
    }
}