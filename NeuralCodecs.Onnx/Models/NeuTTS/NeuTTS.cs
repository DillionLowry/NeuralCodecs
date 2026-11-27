using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models.NeuCodec;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed partial class NeuTTS : ITextToSpeech<NeuTTS.GenerationOptions>
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly int[] _endTokenIds;
    private readonly NeuTTSPhonemizer _phonemizer;
    private readonly NeuCodecDecoder? _neuCodecDecoder;
    private readonly string _modelPath;
    private readonly string? _codecModelPath;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private bool _disposed;

    private const string TEXT_PROMPT_START_TAG = "<|TEXT_PROMPT_START|>";
    private const string TEXT_PROMPT_END_TAG = "<|TEXT_PROMPT_END|>";
    private const string SPEECH_GENERATION_START_TAG = "<|SPEECH_GENERATION_START|>";

    /// <summary>
    /// Whether a NeuCodec decoder was loaded. Methods that return audio need one.
    /// </summary>
    public bool HasDecoder => _neuCodecDecoder != null;

    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => NeuCodecDecoder.SampleRate;

    /// <summary>
    /// Loads NeuTTS from a GenAI model directory and a NeuCodec decoder file.
    /// </summary>
    /// <param name="modelPath">GenAI model directory (with genai_config.json). Use an FP32 export.</param>
    /// <param name="codecModelPath">NeuCodec ONNX decoder file.</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults (CUDA for the language model).
    /// The codec decoder takes the other settings but keeps its own device, CPU, where it is about
    /// 12x faster than on CUDA.
    /// </param>
    /// <param name="espeakConfig">espeak-ng settings for the phonemizer. Null uses the defaults.</param>
    /// <exception cref="ArgumentException">A path is null or empty.</exception>
    /// <exception cref="DirectoryNotFoundException">The model directory does not exist.</exception>
    /// <exception cref="FileNotFoundException">The codec file does not exist.</exception>
    /// <exception cref="LoadException">The model, tokenizer, phonemizer or codec cannot be loaded.</exception>
    public NeuTTS(string modelPath, string codecModelPath, OnnxRuntimeOptions? runtimeOptions = null, EspeakConfig? espeakConfig = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        if (!Directory.Exists(modelPath))
            throw new DirectoryNotFoundException($"Model directory not found: {modelPath}");
        ThrowIfCodecMissing(codecModelPath);

        _modelPath = modelPath;
        _codecModelPath = codecModelPath;

        _ownsModel = true;
        _ownsDecoder = true;
        _model = global::NeuralCodecs.Onnx.Runtime.GenAiModelLoader.Load(modelPath, runtimeOptions, DeviceConfiguration.CUDA());
        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            VerifySpeechTokenLayout(_tokenizer);
            _phonemizer = CreatePhonemizer(espeakConfig);
            // The codec keeps its own device (NeuCodecConfig.Device, CPU), where it is about 12x
            // faster than on CUDA but the other runtime settings carry over.
            _neuCodecDecoder = new NeuCodecDecoder(codecModelPath,
                runtimeOptions: runtimeOptions is null ? null : runtimeOptions with { Device = null, ExecutionProviderName = null });
        }
        catch (Exception ex)
        {
            _phonemizer?.Dispose();
            _tokenizer?.Dispose();
            _model.Dispose();
            if (ex is LoadException)
                throw;
            throw new LoadException($"Failed to initialize NeuTTS: {ex.Message}", ex, "NeuTTS", modelPath);
        }
    }

    /// <summary>
    /// Creates NeuTTS from a loaded GenAI model and a NeuCodec decoder file.
    /// </summary>
    /// <param name="model">The GenAI model. Use an FP32 export.</param>
    /// <param name="codecModelPath">NeuCodec ONNX decoder file. The decoder runs on CPU.</param>
    /// <param name="ownsModel">
    /// Whether this instance disposes <paramref name="model"/>. Ownership passes only when the
    /// constructor succeeds: if it throws, the model is not disposed and the caller still owns it.
    /// </param>
    /// <param name="espeakConfig">espeak-ng settings for the phonemizer. Null uses the defaults.</param>
    /// <param name="codecRuntimeOptions">
    /// ONNX Runtime settings for the codec decoder. Unset values use the decoder's defaults. The
    /// decoder keeps its own device (CPU) and ignores <see cref="OnnxRuntimeOptions.Device"/>, so
    /// to choose it, create a <see cref="NeuCodecDecoder"/> with a <see cref="NeuCodecConfig"/>
    /// and use the constructor that takes one.
    /// </param>
    /// <exception cref="ArgumentException">The codec path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">The codec file does not exist.</exception>
    /// <exception cref="LoadException">The tokenizer, phonemizer or codec cannot be loaded.</exception>
    public NeuTTS(Model model, string codecModelPath, bool ownsModel = true, EspeakConfig? espeakConfig = null, OnnxRuntimeOptions? codecRuntimeOptions = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ThrowIfCodecMissing(codecModelPath);

        _modelPath = string.Empty;
        _codecModelPath = codecModelPath;

        _ownsModel = ownsModel;
        _ownsDecoder = true;
        _model = model;
        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            VerifySpeechTokenLayout(_tokenizer);
            _phonemizer = CreatePhonemizer(espeakConfig);
            _neuCodecDecoder = new NeuCodecDecoder(codecModelPath, runtimeOptions: codecRuntimeOptions);
        }
        catch (Exception ex)
        {
            // The caller keeps ownership of the model when construction fails.
            _phonemizer?.Dispose();
            _tokenizer?.Dispose();
            if (ex is LoadException)
                throw;
            throw new LoadException($"Failed to initialize NeuTTS: {ex.Message}", ex, "NeuTTS", "");
        }
    }

    /// <summary>
    /// Creates NeuTTS from a loaded GenAI model and NeuCodec decoder.
    /// </summary>
    /// <param name="model">The GenAI model. Use an FP32 export.</param>
    /// <param name="decoder">The NeuCodec decoder.</param>
    /// <param name="ownsModel">Whether this instance disposes <paramref name="model"/>.</param>
    /// <param name="ownsDecoder">Whether this instance disposes <paramref name="decoder"/>.</param>
    /// <param name="espeakConfig">espeak-ng settings for the phonemizer. Null uses the defaults.</param>
    /// <remarks>
    /// Ownership passes only when the constructor succeeds: if it throws, neither the model nor
    /// the decoder is disposed, and the caller still owns both.
    /// </remarks>
    /// <exception cref="LoadException">The tokenizer or phonemizer cannot be created.</exception>
    public NeuTTS(Model model, NeuCodecDecoder decoder, bool ownsModel = true, bool ownsDecoder = true, EspeakConfig? espeakConfig = null)
    {
        if (model is null)
            throw new ArgumentNullException(nameof(model));
        if (decoder is null)
            throw new ArgumentNullException(nameof(decoder));

        _modelPath = string.Empty;
        _codecModelPath = null;

        _ownsModel = ownsModel;
        _ownsDecoder = ownsDecoder;
        _model = model;
        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            VerifySpeechTokenLayout(_tokenizer);
            _phonemizer = CreatePhonemizer(espeakConfig);
        }
        catch (Exception ex)
        {
            _tokenizer?.Dispose();
            if (ex is LoadException)
                throw;
            throw new LoadException($"Failed to initialize NeuTTS: {ex.Message}", ex, "NeuTTS", "");
        }
        _neuCodecDecoder = decoder;
    }

    private static void ThrowIfCodecMissing(string codecModelPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(codecModelPath);
        if (!File.Exists(codecModelPath))
            throw new FileNotFoundException($"Codec model file not found: {codecModelPath}", codecModelPath);
    }

    private static NeuTTSPhonemizer CreatePhonemizer(EspeakConfig? espeakConfig)
    {
        var phonemizer = new NeuTTSPhonemizer(espeakConfig);
        if (!phonemizer.ValidateEspeakInstallation())
            Trace.TraceWarning("espeak-ng could not phonemize English text. Phonemization may not work correctly.");
        return phonemizer;
    }

    private void EnsureDecoderInitialized()
    {
        if (_neuCodecDecoder == null)
            throw new InvalidOperationException(
                "NeuCodec decoder is not initialized. Provide a codecModelPath in the constructor to enable audio synthesis.");
    }

    private string ToPhones(string text) => _phonemizer.Phonemize(text, "en-us");

    private string ApplyChatTemplate(ReadOnlySpan<long> refCodes, string refText, string inputText) =>
        BuildPrompt(FormatSpeechCodes(refCodes), ToPhones(refText), ToPhones(inputText));

    private static string FormatSpeechCodes(ReadOnlySpan<long> codes)
    {
        var sb = new StringBuilder(codes.Length * 16);
        foreach (var code in codes)
        {
            sb.Append("<|speech_");
            sb.Append(code);
            sb.Append("|>");
        }
        return sb.ToString();
    }

    private static string BuildPrompt(string referenceCodes, string referencePhones, string inputPhones) =>
        $"user: Convert the text to speech:{TEXT_PROMPT_START_TAG}{referencePhones} {inputPhones}{TEXT_PROMPT_END_TAG}\n" +
        $"assistant:{SPEECH_GENERATION_START_TAG}{referenceCodes}";

    private int CountTokens(string prompt)
    {
        using var sequences = _tokenizer.Encode(prompt);
        return sequences[0].Length;
    }

    /// <summary>
    /// Number of prompt tokens generation sends for these arguments.
    /// <see cref="GenerationOptions.MaxLength"/> must be larger.
    /// </summary>
    internal int CountPromptTokens(string text, ReadOnlySpan<long> refCodes, string refText) =>
        CountTokens(ApplyChatTemplate(refCodes, refText, text));

    /// <summary>
    /// Upper bound on the speech codes generated per character of phonemized input. The FP32
    /// export generated 2.0 to 3.5 across sampled texts and seeds.
    /// </summary>
    private const int SpeechCodesPerPhoneme = 4;

    /// <summary>
    /// Splits <paramref name="text"/> into parts whose prompt plus an upper estimate of their
    /// speech codes fits <see cref="GenerationOptions.MaxLength"/>, at sentence, then clause, then
    /// word boundaries (see <see cref="TextChunker.ChunkText"/>). Text that fits is returned
    /// unchanged as one part, as is any text when <see cref="GenerationOptions.SplitLongText"/> is
    /// false or the reference prompt alone fills <see cref="GenerationOptions.MaxLength"/>.
    /// </summary>
    internal string[] SplitToFit(string text, ReadOnlySpan<long> refCodes, string refText, GenerationOptions options)
    {
        if (!options.SplitLongText)
            return [text];

        var codes = FormatSpeechCodes(refCodes);
        var referencePhones = ToPhones(refText);

        int Estimate(string part)
        {
            var phones = ToPhones(part);
            return CountTokens(BuildPrompt(codes, referencePhones, phones)) + SpeechCodesPerPhoneme * phones.Length;
        }

        var whole = Estimate(text);
        if (whole <= options.MaxLength)
            return [text];

        // Generation reports a reference prompt that leaves no room.
        var fixedLength = CountTokens(BuildPrompt(codes, referencePhones, ""));
        var budget = options.MaxLength - fixedLength;
        if (budget <= 0)
            return [text];

        // Start from the average cost per character, then halve any part that still does not fit.
        var maxCharacters = (int)Math.Clamp((long)text.Length * budget / (whole - fixedLength), 1, text.Length);
        var parts = new List<string>();
        var pending = new Stack<string>(TextChunker.ChunkText(text, maxCharacters).Reverse());
        while (pending.TryPop(out var part))
        {
            if (Estimate(part) <= options.MaxLength)
            {
                parts.Add(part);
                continue;
            }

            var pieces = TextChunker.ChunkText(part, Math.Max(1, part.Length / 2));
            if (pieces.Length <= 1)
            {
                // A single character cannot be split. Generation warns if its speech is cut off.
                parts.Add(part);
                continue;
            }
            for (var i = pieces.Length - 1; i >= 0; i--)
                pending.Push(pieces[i]);
        }

        return [.. parts];
    }

    private const int FirstSpeechTokenId = 151671;
    private const int LastSpeechTokenId = 217206;
    private const int MaxLeadingNonSpeechTokens = 32;

    // In Fp16Mode, this many consecutive repeats of one token is treated as mode collapse and
    // ends generation. Shared by the batch and streaming paths so both stop at the same point.
    private const int MaxConsecutiveDuplicates = 20;

    private static bool IsSpeechToken(long token) => token is >= FirstSpeechTokenId and <= LastSpeechTokenId;

    /// <summary>
    /// Speech code <c>n</c> is token <c>&lt;|speech_n|&gt;</c>, and the 65536 speech tokens have
    /// consecutive ids, so codes are read from token ids without detokenizing. Checks that the
    /// export's tokenizer has that layout.
    /// </summary>
    /// <exception cref="LoadException">The tokenizer has a different speech token layout.</exception>
    private static void VerifySpeechTokenLayout(Tokenizer tokenizer)
    {
        foreach (var (id, expected) in new[] { (FirstSpeechTokenId, "<|speech_0|>"), (LastSpeechTokenId, "<|speech_65535|>") })
        {
            using var stream = tokenizer.CreateStream();
            var actual = stream.Decode(id);
            if (actual != expected)
                throw new LoadException(
                    $"Token {id} decodes to '{actual}', not '{expected}'. This tokenizer does not match NeuTTS Air.",
                    "NeuTTS", "");
        }
    }

    /// <summary>
    /// Generation stopped at <see cref="GenerationOptions.MaxLength"/>, which cuts the speech off
    /// before its end.
    /// </summary>
    private static void WarnTruncated(int promptLength, GenerationOptions options) =>
        Trace.TraceWarning(
            $"NeuTTS reached MaxLength ({options.MaxLength} tokens, {promptLength} of them prompt) before the end of speech, so the audio is cut off. " +
            "Increase MaxLength or shorten the text.");

    // genai_config.json lists this as an end token, so GenAI stops on it. The loops also stop on
    // it in case an export does not list it.
    private const int SpeechGenerationEndTokenId = NeuTTSPhonemizer.SPEECH_GENERATION_END_TOKEN_ID;

    /// <summary>
    /// A healthy model begins emitting speech immediately. Exports that produce NaN logits instead
    /// sample arbitrary non-speech tokens until the context is exhausted, so fail early and clearly.
    /// </summary>
    private void ThrowIfSpeechNeverStarted(List<long> tokens)
    {
        if (tokens.Count != MaxLeadingNonSpeechTokens || tokens.Exists(IsSpeechToken))
            return;

        throw new InvalidOperationException(
            $"The model generated {MaxLeadingNonSpeechTokens} tokens without any speech codes. " +
            $"The export at '{_modelPath}' is likely producing invalid (NaN) logits, as the local FP16 NeuTTS exports do. " +
            "Use an FP32 export, such as one built with the GenAI model builder using -p fp32 -e cuda.");
    }

    #region Token Generation

    /// <summary>
    /// Checks the arguments shared by every generation method and returns the options to use.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The instance was disposed.</exception>
    /// <exception cref="ArgumentException">The text, reference codes or reference text are empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A reference code is outside 0 to 65535, or an option is out of range.</exception>
    private GenerationOptions CheckGeneration(string text, ReadOnlySpan<long> refCodes, string refText, GenerationOptions? options,
        string codesName, string referenceTextName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text, nameof(text));
        if (refCodes.Length == 0)
            throw new ArgumentException("Reference codes cannot be empty.", codesName);
        foreach (var code in refCodes)
        {
            if (code is < 0 or > MaxSpeechCode)
                throw new ArgumentOutOfRangeException(codesName, code, $"Reference code {code} is outside the valid range 0 to {MaxSpeechCode}.");
        }
        ArgumentException.ThrowIfNullOrWhiteSpace(refText, referenceTextName);
        options ??= GenerationOptions.Default;
        options.Validate();
        return options;
    }

    private const long MaxSpeechCode = LastSpeechTokenId - FirstSpeechTokenId;

    /// <summary>
    /// Wraps an ONNX Runtime or GenAI failure in <see cref="CodecException"/>. The exceptions this
    /// class throws on purpose pass through.
    /// </summary>
    private static bool IsRuntimeFailure(Exception ex) =>
        ex is not (CodecException or ArgumentException or InvalidOperationException or OperationCanceledException);

    private static CodecException RuntimeFailure(string step, Exception ex, string text) =>
        new($"NeuTTS {step} failed: {ex.Message}", "NeuTTS", CodecOperation.Decoding, text, ex);

    /// <summary>
    /// Generates tokens for <paramref name="text"/> in the voice of the reference codes and
    /// transcript. Returns every generated token ID, so use <see
    /// cref="ExtractSpeechCodes(long[])"/> to get the speech codes.
    /// </summary>
    /// <remarks>
    /// The text is sent as one prompt, so speech that does not fit
    /// <see cref="GenerationOptions.MaxLength"/> is cut off. <see cref="Synthesize(string,
    /// ReadOnlySpan{long}, string, GenerationOptions?)"/> splits long text instead.
    /// </remarks>
    /// <exception cref="ArgumentException">The text, reference codes or reference text are empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A reference code or an option is out of range.</exception>
    /// <exception cref="InvalidOperationException">The model generated no speech, which an FP16 export with NaN logits does.</exception>
    /// <exception cref="CodecException">ONNX Runtime GenAI failed.</exception>
    public long[] GenerateSpeechCodes(string text, long[] refCodes, string refText, GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GenerateSpeechCodes(text, refCodes.AsSpan(), refText, options);
    }

    /// <summary>
    /// Generates tokens for <paramref name="text"/> in the voice of the reference codes and
    /// transcript. Returns every generated token ID, so use <see
    /// cref="ExtractSpeechCodes(ReadOnlySpan{long})"/> to get the speech codes.
    /// </summary>
    /// <remarks>See <see cref="GenerateSpeechCodes(string, long[], string, GenerationOptions?)"/>.</remarks>
    public long[] GenerateSpeechCodes(string text, ReadOnlySpan<long> refCodes, string refText, GenerationOptions? options = null)
    {
        options = CheckGeneration(text, refCodes, refText, options, nameof(refCodes), nameof(refText));
        try
        {
            return GenerateSpeechCodes(text, refCodes, refText, options, CancellationToken.None);
        }
        catch (Exception ex) when (IsRuntimeFailure(ex))
        {
            throw RuntimeFailure("generation", ex, text);
        }
    }

    private long[] GenerateSpeechCodes(string text, ReadOnlySpan<long> refCodes, string refText, GenerationOptions options, CancellationToken cancellationToken)
    {
        var promptText = ApplyChatTemplate(refCodes, refText, text);
        using var sequences = _tokenizer.Encode(promptText);

        using var generatorParams = new GeneratorParams(_model);
        ConfigureGeneratorParams(generatorParams, options, sequences[0].Length);
        var generator = new Generator(_model, generatorParams);

        const long eosTokenId = SpeechGenerationEndTokenId;

        try
        {
            generator.AppendTokenSequences(sequences);

            int promptLength = generator.GetSequence(0).Length;
            int sequenceLength = promptLength;
            bool reachedMaxLength = false;
            var tokenList = new List<long>(options.MaxLength - promptLength);

            long lastToken = -1;
            int duplicateCount = 0;

            // GenAI stops at max_length (prompt included) or on an end token. The token that
            // fills max_length is kept, end tokens are not returned.
            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                generator.GenerateNextToken();

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long currentToken))
                    continue;

                // A real token that leaves the generator done filled MaxLength.
                reachedMaxLength = generator.IsDone();

                if (currentToken == lastToken)
                {
                    duplicateCount++;
                    if (duplicateCount >= MaxConsecutiveDuplicates && options.Fp16Mode)
                    {
                        Trace.TraceWarning($"NeuTTS mode collapse: {duplicateCount} consecutive duplicates of token {currentToken}.");
                        break;
                    }
                }
                else
                {
                    duplicateCount = 0;
                    lastToken = currentToken;
                }

                tokenList.Add(currentToken);
                ThrowIfSpeechNeverStarted(tokenList);

                if (currentToken == eosTokenId)
                    break;
            }

            if (reachedMaxLength)
                WarnTruncated(promptLength, options);

            if (tokenList.Count < 5)
                Trace.TraceWarning($"NeuTTS generated only {tokenList.Count} tokens (prompt {promptLength} tokens), which usually means fp16 numerical problems.");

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
    /// Yields each speech code as it is generated, in the voice of the reference codes and
    /// transcript. Other generated tokens are skipped. The arguments are checked when this is
    /// called. The text is sent as one prompt, as in <see cref="GenerateSpeechCodes(string,
    /// long[], string, GenerationOptions?)"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The text, reference codes or reference text are empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A reference code or an option is out of range.</exception>
    public IAsyncEnumerable<long> GenerateSpeechCodesStreamAsync(
        string text,
        ReadOnlyMemory<long> refCodes,
        string refText,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        options = CheckGeneration(text, refCodes.Span, refText, options, nameof(refCodes), nameof(refText));
        return StreamSpeechCodes(text, refCodes, refText, options, cancellationToken);
    }

    private async IAsyncEnumerable<long> StreamSpeechCodes(
        string text,
        ReadOnlyMemory<long> refCodes,
        string refText,
        GenerationOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var promptText = ApplyChatTemplate(refCodes.Span, refText, text);
        using var sequences = _tokenizer.Encode(promptText);

        using var generatorParams = new GeneratorParams(_model);
        ConfigureGeneratorParams(generatorParams, options, sequences[0].Length);
        var generator = new Generator(_model, generatorParams);

        const long eosTokenId = SpeechGenerationEndTokenId;

        try
        {
            generator.AppendTokenSequences(sequences);

            int promptLength = generator.GetSequence(0).Length;
            int sequenceLength = promptLength;
            bool reachedMaxLength = false;
            var tokenList = new List<long>(options.MaxLength - promptLength);
            int streamedCount = 0;

            long lastToken = -1;
            int duplicateCount = 0;

            // Same loop as GenerateSpeechCodes. Each speech token is yielded as its code as soon
            // as it is generated.
            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();

                // GenerateNextToken blocks for a full model step. Yielding first keeps each step
                // off the caller's synchronization context.
                await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
                generator.GenerateNextToken();

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long currentToken))
                    continue;

                // A real token that leaves the generator done filled MaxLength.
                reachedMaxLength = generator.IsDone();

                if (currentToken == lastToken)
                {
                    duplicateCount++;
                    if (duplicateCount >= MaxConsecutiveDuplicates && options.Fp16Mode)
                    {
                        Trace.TraceWarning($"NeuTTS mode collapse at token {tokenList.Count}.");
                        break;
                    }
                }
                else
                {
                    duplicateCount = 0;
                    lastToken = currentToken;
                }

                tokenList.Add(currentToken);
                ThrowIfSpeechNeverStarted(tokenList);

                if (IsSpeechToken(currentToken))
                {
                    streamedCount++;
                    yield return currentToken - FirstSpeechTokenId;
                }

                if (currentToken == eosTokenId)
                    break;
            }

            if (reachedMaxLength)
                WarnTruncated(promptLength, options);

            if (streamedCount == 0)
                Trace.TraceWarning($"NeuTTS streamed no speech codes from {tokenList.Count} tokens, which usually means fp16 numerical problems.");
        }
        finally
        {
            generator.Dispose();
        }
    }

    /// <summary>
    /// Yields each speech code as it is generated. See <see
    /// cref="GenerateSpeechCodesStreamAsync(string, ReadOnlyMemory{long}, string,
    /// GenerationOptions?, CancellationToken)"/>.
    /// </summary>
    public IAsyncEnumerable<long> GenerateSpeechCodesStreamAsync(
        string text,
        long[] refCodes,
        string refText,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default) =>
        GenerateSpeechCodesStreamAsync(text, refCodes.AsMemory(), refText, options, cancellationToken);

    /// <summary>
    /// Yields audio as it is generated. See <see cref="GenerateAudioStreamAsync(string,
    /// ReadOnlyMemory{long}, string, GenerationOptions?, CancellationToken)"/>.
    /// </summary>
    public IAsyncEnumerable<float[]> GenerateAudioStreamAsync(
        string text,
        long[] refCodes,
        string refText,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default) =>
        GenerateAudioStreamAsync(text, refCodes.AsMemory(), refText, options, cancellationToken);

    /// <summary>
    /// Yields audio in chunks of 25 speech codes (0.5 s) as they are generated. Each chunk is decoded
    /// with the codes around it and crossfaded into the next, and post-processing is on unless
    /// <see cref="GenerationOptions.ApplyPostProcessing"/> is false. Text too long for
    /// <see cref="GenerationOptions.MaxLength"/> is generated in parts, as in <see
    /// cref="Synthesize(string, ReadOnlySpan{long}, string, GenerationOptions?)"/>, and the parts
    /// stream as one continuous signal. The arguments are checked when this is called.
    /// </summary>
    /// <exception cref="ArgumentException">The text, reference codes or reference text are empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A reference code or an option is out of range.</exception>
    /// <exception cref="InvalidOperationException">
    /// No decoder was loaded, a generated code is out of range, or the model generated no speech.
    /// </exception>
    public IAsyncEnumerable<float[]> GenerateAudioStreamAsync(
        string text,
        ReadOnlyMemory<long> refCodes,
        string refText,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        EnsureDecoderInitialized();
        options = CheckGeneration(text, refCodes.Span, refText, options, nameof(refCodes), nameof(refText));
        return StreamAudio(text, refCodes, refText, options, cancellationToken);
    }

    private async IAsyncEnumerable<float[]> StreamAudio(
        string text,
        ReadOnlyMemory<long> refCodes,
        string refText,
        GenerationOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        // The reference codes are decoded as lookback context. CheckGeneration has checked them.
        var stream = new NeuTTSStreamDecoder(_neuCodecDecoder!, refCodes.Span);

        foreach (var part in SplitToFit(text, refCodes.Span, refText, options))
        {
            await foreach (var code in StreamSpeechCodes(part, refCodes, refText, options, cancellationToken).ConfigureAwait(false))
            {
                stream.Add(code);

                if (stream.TryDecodeChunk() is { } chunk)
                    yield return PostProcessStreamed(chunk, options);
            }
        }

        var rest = stream.Flush();
        if (rest.Length > 0)
            yield return PostProcessStreamed(rest, options);
    }

    private static float[] PostProcessStreamed(float[] audio, GenerationOptions options)
    {
        if (options.ApplyPostProcessing ?? true)
            PostProcessAudioInPlace(audio.AsSpan(), options.OutputGain);
        return audio;
    }

    #endregion Async Token Generation

    #region Generation Methods

    /// <summary>
    /// Synthesizes <paramref name="text"/> in the voice of the reference codes and transcript with
    /// the default options, and returns the audio.
    /// </summary>
    public float[] Synthesize(string text, long[] referenceCodes, string referenceText)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Synthesize(text, referenceCodes.AsSpan(), referenceText, null).Audio;
    }

    /// <summary>
    /// Synthesizes <paramref name="text"/> in the voice of the reference codes and transcript. See
    /// <see cref="Synthesize(string, ReadOnlySpan{long}, string, GenerationOptions?)"/>.
    /// </summary>
    public SynthesisResult Synthesize(string text, long[] referenceCodes, string referenceText, GenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Synthesize(text, referenceCodes.AsSpan(), referenceText, options);
    }

    /// <summary>
    /// Synthesizes <paramref name="text"/> in the voice of the reference codes and transcript, and
    /// returns the audio with the speech codes. Post-processing is off unless
    /// <see cref="GenerationOptions.ApplyPostProcessing"/> is true.
    /// </summary>
    /// <remarks>
    /// Text whose prompt and estimated speech exceed <see cref="GenerationOptions.MaxLength"/> is
    /// split at sentence, clause or word boundaries and generated one part at a time, unless
    /// <see cref="GenerationOptions.SplitLongText"/> is false. The speech codes of all parts are
    /// decoded together.
    /// </remarks>
    /// <exception cref="ArgumentException">The text, codes or transcript are empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A reference code or an option is out of range.</exception>
    /// <exception cref="InvalidOperationException">
    /// No decoder was loaded, a generated code is out of range, or the model generated no speech.
    /// </exception>
    /// <exception cref="CodecException">ONNX Runtime or GenAI failed during generation or decoding.</exception>
    public SynthesisResult Synthesize(string text, ReadOnlySpan<long> referenceCodes, string referenceText, GenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Synthesize(text, referenceCodes, referenceText, options, CancellationToken.None);
    }

    private SynthesisResult Synthesize(string text, ReadOnlySpan<long> referenceCodes, string referenceText, GenerationOptions? options, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        EnsureDecoderInitialized();
        options = CheckGeneration(text, referenceCodes, referenceText, options, nameof(referenceCodes), nameof(referenceText));

        try
        {
            var speechCodeList = new List<long>();
            foreach (var part in SplitToFit(text, referenceCodes, referenceText, options))
            {
                var generatedTokens = GenerateSpeechCodes(part, referenceCodes, referenceText, options, cancellationToken);
                speechCodeList.AddRange(ExtractSpeechCodes(generatedTokens.AsSpan()));
            }
            var speechCodes = speechCodeList.ToArray();

            if (speechCodes.Length == 0)
            {
                Trace.TraceWarning("NeuTTS generated no speech codes.");
                return new SynthesisResult
                {
                    Audio = [],
                    SpeechCodes = [],
                    InputText = text,
                    ReferenceText = referenceText,
                };
            }

            var audio = DecodeSpeechCodes(speechCodes, options, postProcessByDefault: false);

            return new SynthesisResult
            {
                Audio = audio,
                SpeechCodes = speechCodes,
                InputText = text,
                ReferenceText = referenceText,
            };
        }
        catch (Exception ex) when (IsRuntimeFailure(ex))
        {
            throw RuntimeFailure("synthesis", ex, text);
        }
    }

    /// <summary>
    /// Synthesizes speech in the voice of <see cref="GenerationOptions.ReferenceCodes"/> and <see
    /// cref="GenerationOptions.ReferenceText"/>. NeuTTS has no built-in voice, so both are required.
    /// </summary>
    public AudioResult Synthesize(string text, GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var (codes, referenceText) = CheckRequest(text, options);
        return new AudioResult(Synthesize(text, codes.Span, referenceText, options, cancellationToken).Audio, SampleRate);
    }

    /// <summary>
    /// Streams audio in chunks of 25 speech codes (0.5 s). Each chunk is decoded with the codes
    /// around it and crossfaded into the next, as the upstream NeuTTS streaming does, so a chunk
    /// is returned once six more codes have been generated. The voice is chosen as in <see
    /// cref="Synthesize(string, GenerationOptions?, CancellationToken)"/>.
    /// </summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(
        string text, GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var (codes, referenceText) = CheckRequest(text, options);
        return StreamResults(text, codes, referenceText, options, cancellationToken);
    }

    private async IAsyncEnumerable<AudioResult> StreamResults(
        string text, ReadOnlyMemory<long> codes, string referenceText, GenerationOptions? options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await foreach (var chunk in GenerateAudioStreamAsync(text, codes, referenceText, options, cancellationToken).ConfigureAwait(false))
        {
            if (chunk.Length > 0)
                yield return new AudioResult(chunk, SampleRate);
        }
    }

    /// <summary>
    /// Checks the arguments of a synthesis call before any work starts, so the streaming call
    /// reports them when it is called rather than when it is first enumerated.
    /// </summary>
    /// <exception cref="InvalidOperationException">The options set no reference voice.</exception>
    private (ReadOnlyMemory<long> Codes, string Text) CheckRequest(string text, GenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        if (options?.ReferenceCodes is not { Length: > 0 } codes || string.IsNullOrWhiteSpace(options.ReferenceText))
            throw new InvalidOperationException(
                "NeuTTS clones a reference voice and has no default. Set GenerationOptions.ReferenceCodes " +
                "(see LoadReferenceCodes) and GenerationOptions.ReferenceText.");
        CheckGeneration(text, codes, options.ReferenceText, options, nameof(options), nameof(options));
        return (codes, options.ReferenceText);
    }

    #endregion Generation Methods

    #region Speech Code Extraction

    /// <summary>
    /// Returns the speech code of every speech token in <paramref name="generatedTokens"/>, in
    /// order. Other tokens are skipped.
    /// </summary>
    public long[] ExtractSpeechCodes(long[] generatedTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return ExtractSpeechCodes(generatedTokens.AsSpan());
    }

    /// <summary>
    /// Returns the speech code of every <c>&lt;|speech_n|&gt;</c> token in
    /// <paramref name="generatedTokens"/>, in order. Other tokens are skipped.
    /// </summary>
    public long[] ExtractSpeechCodes(ReadOnlySpan<long> generatedTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        int count = 0;
        foreach (var token in generatedTokens)
        {
            if (IsSpeechToken(token))
                count++;
        }

        var result = new long[count];
        int index = 0;
        foreach (var token in generatedTokens)
        {
            if (IsSpeechToken(token))
                result[index++] = token - FirstSpeechTokenId;
        }

        return result;
    }

    #endregion Speech Code Extraction

    #region Utility Methods

    /// <summary>
    /// Decodes token IDs to text with the model tokenizer.
    /// </summary>
    public string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var tokenizerStream = _tokenizer.CreateStream();
        var sb = new StringBuilder(tokens.Length * 4);

        foreach (var token in tokens)
        {
            sb.Append(tokenizerStream.Decode((int)token));
        }

        return sb.ToString();
    }

    /// <summary>
    /// Counts the tokens, the speech tokens among them, and the rest.
    /// </summary>
    public (int totalTokens, int speechTokens, int textTokens) GetTokenStats(long[] tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GetTokenStats(tokens.AsSpan());
    }

    /// <summary>
    /// Counts the tokens, the speech tokens among them, and the rest.
    /// </summary>
    public (int totalTokens, int speechTokens, int textTokens) GetTokenStats(ReadOnlySpan<long> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int speechTokens = 0;
        foreach (var token in tokens)
        {
            if (IsSpeechToken(token))
                speechTokens++;
        }
        int textTokens = tokens.Length - speechTokens;
        return (tokens.Length, speechTokens, textTokens);
    }

    /// <summary>
    /// Returns the en-us phonemes NeuTTS feeds to the model for <paramref name="text"/>.
    /// </summary>
    public string Phonemize(string text)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return ToPhones(text);
    }



    /// <summary>
    /// Loads reference codes from a .json file (an array of integers) or a .bin file (raw int64
    /// values in machine byte order).
    /// </summary>
    /// <exception cref="ArgumentNullException">The path is null or empty.</exception>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    /// <exception cref="NotSupportedException">The extension is not .json or .bin.</exception>
    /// <exception cref="InvalidDataException">
    /// The JSON is not an array of integers, a .bin file's length is not a multiple of 8 bytes,
    /// the file holds no codes, or a code is outside 0 to 65535.
    /// </exception>
    /// <exception cref="IOException">The file could not be read.</exception>
    public static long[] LoadReferenceCodes(string codesFilePath)
    {
        if (string.IsNullOrEmpty(codesFilePath))
            throw new ArgumentNullException(nameof(codesFilePath));

        if (!File.Exists(codesFilePath))
            throw new FileNotFoundException($"Codes file not found: {codesFilePath}", codesFilePath);

        var extension = Path.GetExtension(codesFilePath).ToLowerInvariant();
        var codes = extension switch
        {
            ".json" => LoadCodesFromJson(codesFilePath),
            ".bin" => LoadCodesFromBinary(codesFilePath),
            _ => throw new NotSupportedException($"Unsupported codes file format: {extension}")
        };

        if (codes.Length == 0)
            throw new InvalidDataException($"{codesFilePath} holds no reference codes.");
        for (var i = 0; i < codes.Length; i++)
        {
            if (codes[i] is < 0 or > MaxSpeechCode)
                throw new InvalidDataException($"{codesFilePath}: code {codes[i]} at index {i} is outside the valid range 0 to {MaxSpeechCode}.");
        }
        return codes;
    }

    /// <summary>
    /// Saves reference codes to a .json or .bin file, in the formats
    /// <see cref="LoadReferenceCodes"/> reads.
    /// </summary>
    /// <exception cref="ArgumentNullException">The codes are null, or the path is null or empty.</exception>
    /// <exception cref="NotSupportedException">The extension is not .json or .bin.</exception>
    /// <exception cref="InvalidOperationException">The file could not be written.</exception>
    public static void SaveReferenceCodes(long[] codes, string filePath)
    {
        ArgumentNullException.ThrowIfNull(codes);
        if (string.IsNullOrEmpty(filePath))
            throw new ArgumentNullException(nameof(filePath));

        try
        {
            var extension = Path.GetExtension(filePath).ToLowerInvariant();

            switch (extension)
            {
                case ".json":
                    SaveCodesToJson(codes, filePath);
                    break;

                case ".bin":
                    SaveCodesToBinary(codes, filePath);
                    break;

                default:
                    throw new NotSupportedException($"Unsupported output format: {extension}");
            }
        }
        catch (Exception ex) when (ex is not NotSupportedException)
        {
            throw new InvalidOperationException($"Failed to save reference codes: {ex.Message}", ex);
        }
    }

    private static void PostProcessAudioInPlace(Span<float> audio, float gain = 1.0f)
    {
        if (audio.Length == 0)
            return;

        for (int i = 0; i < audio.Length; i++)
        {
            audio[i] = Math.Clamp(audio[i] * gain, -1.0f, 1.0f);
        }
    }

    private static long[] LoadCodesFromJson(string filePath)
    {
        try
        {
            return JsonSerializer.Deserialize<long[]>(File.ReadAllText(filePath))
                ?? throw new InvalidDataException($"{filePath} holds null instead of an array of codes.");
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"{filePath} is not a JSON array of integer codes: {ex.Message}", ex);
        }
    }

    private static void SaveCodesToJson(long[] codes, string filePath)
    {
        var json = JsonSerializer.Serialize(codes, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(filePath, json);
    }

    private static long[] LoadCodesFromBinary(string filePath)
    {
        var bytes = File.ReadAllBytes(filePath);
        if (bytes.Length % sizeof(long) != 0)
            throw new InvalidDataException($"{filePath} is {bytes.Length} bytes, which is not a whole number of int64 codes.");
        var codes = new long[bytes.Length / sizeof(long)];
        Buffer.BlockCopy(bytes, 0, codes, 0, bytes.Length);
        return codes;
    }

    private static void SaveCodesToBinary(long[] codes, string filePath)
    {
        var bytes = new byte[codes.Length * sizeof(long)];
        Buffer.BlockCopy(codes, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(filePath, bytes);
    }

    #endregion Utility Methods

    #region Private Methods

    private static void ValidateSpeechCodes(ReadOnlySpan<long> codes)
    {
        foreach (var code in codes)
        {
            if (code is < 0 or > MaxSpeechCode)
                throw new InvalidOperationException($"Speech code {code} is outside the valid range 0 to {MaxSpeechCode}.");
        }
    }

    private float[] DecodeSpeechCodes(long[] codes, GenerationOptions options, bool postProcessByDefault)
    {
        if (options.ValidateCodes)
            ValidateSpeechCodes(codes);

        var audio = _neuCodecDecoder!.DecodeToMonoAudio(codes.AsSpan());

        if (options.ApplyPostProcessing ?? postProcessByDefault)
            PostProcessAudioInPlace(audio.AsSpan(), options.OutputGain);

        return audio;
    }

    private static void ConfigureGeneratorParams(GeneratorParams generatorParams, GenerationOptions options, int promptLength)
    {
        // max_length includes the prompt and all generated tokens.
        GenAiSearchOptions.ValidateLength(options.MaxLength, options.MinLength, promptLength);

        var minLength = Math.Min(Math.Max(options.MinLength, promptLength + options.MinNewTokens), options.MaxLength);

        generatorParams.SetSearchOption("max_length", options.MaxLength);
        generatorParams.SetSearchOption("min_length", minLength);
        generatorParams.SetSearchOption("past_present_share_buffer", options.PastPresentShareBuffer);
        GenAiSearchOptions.ApplySampling(generatorParams, options);
    }

    #endregion Private Methods

    #region IDisposable

    private void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            _phonemizer?.Dispose();
            _tokenizer?.Dispose();

            if (_ownsDecoder)
            {
                _neuCodecDecoder?.Dispose();
            }

            if (_ownsModel)
            {
                _model?.Dispose();
            }

            _disposed = true;
        }
    }

    /// <summary>
    /// Releases the phonemizer and tokenizer, and the model and decoder when this instance created
    /// them.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}