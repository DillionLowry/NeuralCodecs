using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>NeuTTS voice-cloning text-to-speech with a NeuCodec decoder.</summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use. Each call creates its own generator, and
/// the model, tokenizer, phonemizer and decoder are shared. <see cref="Dispose()"/> waits for
/// running calls, and calls that start afterwards throw <see cref="ObjectDisposedException"/>. An
/// open stream keeps the model alive until it is disposed, and its next step throws
/// <see cref="ObjectDisposedException"/>.
/// On CUDA, concurrent seeded calls can return different speech than the same calls run one at
/// a time, because the attention kernels give slightly different logits when calls overlap.
/// </remarks>
public sealed partial class NeuTTS : ITextToSpeech<NeuTTSGenerationOptions>
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly int[] _endTokenIds;
    private readonly NeuTTSPhonemizer _phonemizer;
    private readonly NeuCodec _neuCodecDecoder;
    // Null when the model was passed in loaded.
    private readonly string? _modelPath;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private readonly LifetimeGuard _lifetime = new(typeof(NeuTTS));

    private const string TEXT_PROMPT_START_TAG = "<|TEXT_PROMPT_START|>";
    private const string TEXT_PROMPT_END_TAG = "<|TEXT_PROMPT_END|>";
    private const string SPEECH_GENERATION_START_TAG = "<|SPEECH_GENERATION_START|>";

    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => NeuCodec.SampleRate;

    /// <summary>
    /// Loads NeuTTS from a GenAI model directory and a NeuCodec decoder file.
    /// </summary>
    /// <param name="modelPath">GenAI model directory (with genai_config.json). Use an FP32 export.</param>
    /// <param name="codecModelPath">NeuCodec ONNX decoder file.</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.
    /// The codec decoder takes the other settings but keeps its own device, CPU, where its int8
    /// export is fastest.
    /// </param>
    /// <param name="espeakConfig">
    /// espeak-ng settings for the phonemizer. Null uses the defaults. espeak-ng is initialized once
    /// per process, so these settings are ignored if another phonemizer (for example from Kokoro,
    /// Piper, KittenTTS or another NeuTTS instance) was created first.
    /// </param>
    /// <exception cref="ArgumentException">A path is null or empty.</exception>
    /// <exception cref="LoadException">
    /// The model directory or codec file does not exist, or the model, tokenizer, phonemizer or codec
    /// cannot be loaded.
    /// </exception>
    public NeuTTS(string modelPath, string codecModelPath, OnnxRuntimeOptions? runtimeOptions = null, EspeakConfig? espeakConfig = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        if (!Directory.Exists(modelPath))
            throw new LoadException($"Model directory not found: {modelPath}", "NeuTTS", modelPath);
        ThrowIfCodecMissing(codecModelPath);

        _modelPath = modelPath;

        _ownsModel = true;
        _ownsDecoder = true;
        try
        {
            _model = global::NeuralCodecs.Onnx.Runtime.GenAiModelLoader.Load(modelPath, runtimeOptions);
        }
        catch (Exception ex) when (global::NeuralCodecs.Onnx.Runtime.ModelLoad.IsLoadFailure(ex))
        {
            throw global::NeuralCodecs.Onnx.Runtime.ModelLoad.Wrap("NeuTTS", modelPath, ex);
        }
        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            VerifySpeechTokenLayout(_tokenizer, _modelPath);
            _phonemizer = CreatePhonemizer(espeakConfig);
            // The codec keeps its own device (NeuCodecConfig.Device, CPU), where the int8 export is
            // fastest. The other runtime settings carry over.
            _neuCodecDecoder = new NeuCodec(codecModelPath,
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
    /// <param name="codecModelPath">NeuCodec ONNX decoder file. The decoder runs on CPU by default.</param>
    /// <param name="ownsModel">
    /// Whether this instance disposes <paramref name="model"/>. Ownership passes only when the
    /// constructor succeeds: if it throws, the model is not disposed and the caller still owns it.
    /// </param>
    /// <param name="espeakConfig">
    /// espeak-ng settings for the phonemizer. Null uses the defaults. espeak-ng is initialized once
    /// per process, so these settings are ignored if another phonemizer (for example from Kokoro,
    /// Piper, KittenTTS or another NeuTTS instance) was created first.
    /// </param>
    /// <param name="codecRuntimeOptions">
    /// ONNX Runtime settings for the codec decoder. Unset values use the decoder's defaults, so it
    /// runs on CPU unless <see cref="OnnxRuntimeOptions.Device"/> is set.
    /// </param>
    /// <exception cref="ArgumentException">The codec path is null or empty.</exception>
    /// <exception cref="LoadException">
    /// The codec file does not exist, or the tokenizer, phonemizer or codec cannot be loaded.
    /// </exception>
    public NeuTTS(Model model, string codecModelPath, bool ownsModel = true, EspeakConfig? espeakConfig = null, OnnxRuntimeOptions? codecRuntimeOptions = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ThrowIfCodecMissing(codecModelPath);

        _modelPath = null;

        _ownsModel = ownsModel;
        _ownsDecoder = true;
        _model = model;
        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            VerifySpeechTokenLayout(_tokenizer, _modelPath);
            _phonemizer = CreatePhonemizer(espeakConfig);
            _neuCodecDecoder = new NeuCodec(codecModelPath, runtimeOptions: codecRuntimeOptions);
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
    /// <param name="espeakConfig">
    /// espeak-ng settings for the phonemizer. Null uses the defaults. espeak-ng is initialized once
    /// per process, so these settings are ignored if another phonemizer (for example from Kokoro,
    /// Piper, KittenTTS or another NeuTTS instance) was created first.
    /// </param>
    /// <remarks>
    /// Ownership passes only when the constructor succeeds: if it throws, neither the model nor
    /// the decoder is disposed, and the caller still owns both.
    /// </remarks>
    /// <exception cref="LoadException">The tokenizer or phonemizer cannot be created.</exception>
    public NeuTTS(Model model, NeuCodec decoder, bool ownsModel = true, bool ownsDecoder = true, EspeakConfig? espeakConfig = null)
    {
        if (model is null)
            throw new ArgumentNullException(nameof(model));
        if (decoder is null)
            throw new ArgumentNullException(nameof(decoder));

        _modelPath = null;

        _ownsModel = ownsModel;
        _ownsDecoder = ownsDecoder;
        _model = model;
        try
        {
            _tokenizer = new Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            VerifySpeechTokenLayout(_tokenizer, _modelPath);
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
            throw new LoadException($"Codec model file not found: {codecModelPath}", "NeuTTS", codecModelPath);
    }

    private static NeuTTSPhonemizer CreatePhonemizer(EspeakConfig? espeakConfig)
    {
        var phonemizer = new NeuTTSPhonemizer(espeakConfig);
        if (!phonemizer.ValidateEspeakInstallation())
            Trace.TraceWarning("espeak-ng could not phonemize English text. Phonemization may not work correctly.");
        return phonemizer;
    }

    private string ToPhones(string text) => _phonemizer.Phonemize(text, "en-us");

    private string ApplyChatTemplate(NeuTTSVoice voice, string inputText) =>
        BuildPrompt(FormatSpeechCodes(voice.Codes.Span), ToPhones(voice.Text), ToPhones(inputText));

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
    /// Number of prompt tokens generation sends for this text and voice. It must be below
    /// <see cref="MaxContextTokens"/>.
    /// </summary>
    internal int CountPromptTokens(string text, NeuTTSVoice voice) =>
        CountTokens(ApplyChatTemplate(voice, text));

    /// <summary>
    /// Upper bound on the speech codes generated per character of phonemized input. The FP32
    /// export generated 2.0 to 3.5 across sampled texts and seeds.
    /// </summary>
    private const int SpeechCodesPerPhoneme = 4;

    /// <summary>
    /// Splits <paramref name="text"/> into parts whose estimated speech fits <see
    /// cref="NeuTTSGenerationOptions.MaxNewTokens"/> and whose prompt plus estimated speech fits
    /// <see cref="MaxContextTokens"/>, at sentence, then clause, then word boundaries (see <see
    /// cref="TextChunker.ChunkText"/>). Text that fits is returned unchanged as one part, as is
    /// any text when <see cref="NeuTTSGenerationOptions.SplitLongText"/> is false or the
    /// reference prompt alone fills the context.
    /// </summary>
    /// <param name="text">Text to split.</param>
    /// <param name="options">Merged options with a voice.</param>
    internal string[] SplitToFit(string text, NeuTTSGenerationOptions options)
    {
        using var lifetime = _lifetime.Enter();
        if (!OptionChecks.Required(options.SplitLongText))
            return [text];

        var voice = options.Voice!;
        var maxNewTokens = OptionChecks.Required(options.MaxNewTokens);
        var codes = FormatSpeechCodes(voice.Codes.Span);
        var referencePhones = ToPhones(voice.Text);

        (int Prompt, int Speech) Estimate(string part)
        {
            var phones = ToPhones(part);
            return (CountTokens(BuildPrompt(codes, referencePhones, phones)), SpeechCodesPerPhoneme * phones.Length);
        }

        bool Fits((int Prompt, int Speech) estimate) =>
            estimate.Speech <= maxNewTokens && estimate.Prompt + estimate.Speech <= MaxContextTokens;

        var whole = Estimate(text);
        if (Fits(whole))
            return [text];

        // Generation reports a reference prompt that leaves no room.
        var fixedLength = CountTokens(BuildPrompt(codes, referencePhones, ""));
        var budget = Math.Min(MaxContextTokens - fixedLength, maxNewTokens);
        if (budget <= 0)
            return [text];

        // Start from the average cost per character, then halve any part that still does not fit.
        var wholeCost = Math.Max(1, whole.Prompt + whole.Speech - fixedLength);
        var maxCharacters = (int)Math.Clamp((long)text.Length * budget / wholeCost, 1, text.Length);
        var parts = new List<string>();
        var pending = new Stack<string>(TextChunker.ChunkText(text, maxCharacters).Reverse());
        while (pending.TryPop(out var part))
        {
            if (Fits(Estimate(part)))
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

    /// <summary>
    /// Most non-speech tokens allowed in a row. A healthy model emits speech tokens from the start
    /// and ends with <c>&lt;|SPEECH_GENERATION_END|&gt;</c>.
    /// </summary>
    internal const int MaxNonSpeechRun = 32;

    /// <summary>
    /// Context of the reference implementation in tokens. The prompt and the generated tokens
    /// stay within it.
    /// </summary>
    internal const int MaxContextTokens = 2048;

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
    private static void VerifySpeechTokenLayout(Tokenizer tokenizer, string? modelPath)
    {
        foreach (var (id, expected) in new[] { (FirstSpeechTokenId, "<|speech_0|>"), (LastSpeechTokenId, "<|speech_65535|>") })
        {
            using var stream = tokenizer.CreateStream();
            var actual = stream.Decode(id);
            if (actual != expected)
            {
                throw new LoadException(
                    $"Token {id} decodes to '{actual}', not '{expected}'. This tokenizer does not match NeuTTS Air.",
                    "NeuTTS", modelPath ?? "");
            }
        }
    }

    /// <summary>
    /// Generation stopped at its length limit, which cuts the speech off before its end.
    /// </summary>
    private static void WarnTruncated(int promptLength, int maxLength) =>
        Trace.TraceWarning(
            $"NeuTTS stopped at {maxLength} tokens ({promptLength} of them prompt) before the end of speech, so the audio is cut off. " +
            $"The limit is the prompt plus MaxNewTokens, at most the {MaxContextTokens}-token context. Increase MaxNewTokens or shorten the text.");

    // genai_config.json lists this as an end token, so GenAI stops on it. The loops also stop on
    // it in case an export does not list it.
    private const int SpeechGenerationEndTokenId = 151670;

    /// <summary>
    /// Fails generation when <see cref="MaxNonSpeechRun"/> non-speech tokens follow each other.
    /// Exports that produce NaN logits sample arbitrary non-speech tokens, either from the start
    /// or after some speech, and would otherwise run until the length limit and return noise.
    /// </summary>
    internal sealed class SpeechGuard(string? modelPath)
    {
        private int _nonSpeechRun;
        private int _speechTokens;

        /// <summary>Records a generated token that is not an end token.</summary>
        /// <exception cref="InvalidOperationException">The token ends a run of non-speech tokens that is too long.</exception>
        public void Add(long token)
        {
            if (IsSpeechToken(token))
            {
                _speechTokens++;
                _nonSpeechRun = 0;
                return;
            }

            if (++_nonSpeechRun < MaxNonSpeechRun)
                return;

            var what = _speechTokens == 0
                ? $"The model generated {MaxNonSpeechRun} tokens without any speech codes."
                : $"The model generated {MaxNonSpeechRun} non-speech tokens in a row after {_speechTokens} speech codes.";
            var export = modelPath is null ? "The export" : $"The export at '{modelPath}'";
            throw new InvalidOperationException(
                $"{what} {export} is likely producing invalid (NaN) logits, as the local FP16 NeuTTS exports do. " +
                "Use an FP32 export, such as one built with the GenAI model builder using -p fp32 -e cuda.");
        }
    }

    #region Token Generation

    /// <summary>
    /// Default generation settings of this model. Unset values in the options passed to a
    /// generation method are taken from here.
    /// </summary>
    public NeuTTSGenerationOptions DefaultOptions => NeuTTSGenerationOptions.ModelDefaults;

    /// <summary>
    /// Checks the arguments shared by every generation method and returns the merged options.
    /// </summary>
    /// <exception cref="ObjectDisposedException">The instance was disposed.</exception>
    /// <exception cref="ArgumentException">The text is empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="InvalidOperationException">The options set no voice.</exception>
    private NeuTTSGenerationOptions CheckGeneration(string text, NeuTTSGenerationOptions? options)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text, nameof(text));
        var merged = (options ?? new()).WithDefaults(DefaultOptions);
        merged.Validate();
        if (merged.Voice is null)
        {
            throw new InvalidOperationException(
                "NeuTTS clones a reference voice and has no default. Set NeuTTSGenerationOptions.Voice " +
                "(see NeuTTSVoice.Load).");
        }

        return merged;
    }

    internal const long MaxSpeechCode = LastSpeechTokenId - FirstSpeechTokenId;

    /// <summary>
    /// Wraps an ONNX Runtime or GenAI failure in <see cref="CodecException"/>. The exceptions this
    /// class throws on purpose pass through.
    /// </summary>
    private static bool IsRuntimeFailure(Exception ex) =>
        ex is not (CodecException or ArgumentException or InvalidOperationException or OperationCanceledException);

    private static CodecException RuntimeFailure(string step, Exception ex, string text) =>
        new($"NeuTTS {step} failed: {ex.Message}", "NeuTTS", CodecOperation.Decoding, text, ex);

    /// <summary>
    /// Generates tokens for <paramref name="text"/> in the voice of <see
    /// cref="NeuTTSGenerationOptions.Voice"/>. Returns every generated token ID, so use <see
    /// cref="ExtractSpeechCodes(long[])"/> to get the speech codes.
    /// </summary>
    /// <remarks>
    /// The text is sent as one prompt, so speech that does not fit the length limit is cut off.
    /// <see cref="GenerateDetailed"/> splits long text instead.
    /// </remarks>
    /// <exception cref="ArgumentException">The text is empty, or the prompt fills the context.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="InvalidOperationException">
    /// The options set no voice, or the model stopped generating speech, which an FP16 export with NaN logits does.
    /// </exception>
    /// <exception cref="CodecException">ONNX Runtime GenAI failed.</exception>
    public long[] GenerateSpeechCodes(string text, NeuTTSGenerationOptions? options = null)
    {
        var merged = CheckGeneration(text, options);
        try
        {
            return GenerateSpeechCodes(text, merged, CancellationToken.None);
        }
        catch (Exception ex) when (IsRuntimeFailure(ex))
        {
            throw RuntimeFailure("generation", ex, text);
        }
    }

    // outcome is set when the length limit is reached and never cleared, so one instance can collect several parts.
    private long[] GenerateSpeechCodes(
        string text, NeuTTSGenerationOptions options, CancellationToken cancellationToken, GenerationOutcome? outcome = null)
    {
        using var lifetime = _lifetime.Enter();
        var promptText = ApplyChatTemplate(options.Voice!, text);
        using var sequences = _tokenizer.Encode(promptText);

        using var generatorParams = new GeneratorParams(_model);
        var maxLength = ConfigureGeneratorParams(generatorParams, options, sequences[0].Length);
        var generator = new Generator(_model, generatorParams);

        const long eosTokenId = SpeechGenerationEndTokenId;

        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            generator.AppendTokenSequences(sequences);

            int promptLength = generator.GetSequence(0).Length;
            int sequenceLength = promptLength;
            bool reachedMaxLength = false;
            var tokenList = new List<long>(maxLength - promptLength);
            var speechGuard = new SpeechGuard(_modelPath);
            var fp16Mode = OptionChecks.Required(options.Fp16Mode);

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

                // A real token that leaves the generator done filled max_length.
                reachedMaxLength = generator.IsDone();

                if (currentToken == lastToken)
                {
                    duplicateCount++;
                    if (duplicateCount >= MaxConsecutiveDuplicates && fp16Mode)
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
                if (currentToken == eosTokenId)
                    break;
                speechGuard.Add(currentToken);
            }

            if (reachedMaxLength)
            {
                WarnTruncated(promptLength, maxLength);
                if (outcome is not null)
                    outcome.ReachedLengthLimit = true;
            }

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
    /// Yields each speech code as it is generated, in the voice of <see
    /// cref="NeuTTSGenerationOptions.Voice"/>. Other generated tokens are skipped. The arguments
    /// are checked when this is called. The text is sent as one prompt, as in <see
    /// cref="GenerateSpeechCodes(string, NeuTTSGenerationOptions?)"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The text is empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="InvalidOperationException">The options set no voice.</exception>
    public IAsyncEnumerable<long> GenerateSpeechCodesStreamAsync(
        string text,
        NeuTTSGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var merged = CheckGeneration(text, options);
        return StreamSpeechCodes(text, merged, cancellationToken);
    }

    // outcome is set when the length limit is reached and never cleared, so one instance can collect several parts.
    private async IAsyncEnumerable<long> StreamSpeechCodes(
        string text,
        NeuTTSGenerationOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken,
        GenerationOutcome? outcome = null)
    {
        using var sequences = EncodePrompt(options.Voice!, text);

        int maxLength = 0;
        var guarded = GuardedGenerator.Create(
            _lifetime, _model, generatorParams => maxLength = ConfigureGeneratorParams(generatorParams, options, sequences[0].Length));
        var generator = guarded.Generator;

        const long eosTokenId = SpeechGenerationEndTokenId;

        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            guarded.AppendTokenSequences(sequences);

            int promptLength = generator.GetSequence(0).Length;
            int sequenceLength = promptLength;
            bool reachedMaxLength = false;
            var tokenList = new List<long>(maxLength - promptLength);
            var speechGuard = new SpeechGuard(_modelPath);
            int streamedCount = 0;
            var fp16Mode = OptionChecks.Required(options.Fp16Mode);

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
                guarded.GenerateNextToken();

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long currentToken))
                    continue;

                // A real token that leaves the generator done filled max_length.
                reachedMaxLength = generator.IsDone();

                if (currentToken == lastToken)
                {
                    duplicateCount++;
                    if (duplicateCount >= MaxConsecutiveDuplicates && fp16Mode)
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
                if (currentToken == eosTokenId)
                    break;
                speechGuard.Add(currentToken);

                if (IsSpeechToken(currentToken))
                {
                    streamedCount++;
                    yield return currentToken - FirstSpeechTokenId;
                }
            }

            if (reachedMaxLength)
            {
                WarnTruncated(promptLength, maxLength);
                if (outcome is not null)
                    outcome.ReachedLengthLimit = true;
            }

            if (streamedCount == 0)
                Trace.TraceWarning($"NeuTTS streamed no speech codes from {tokenList.Count} tokens, which usually means fp16 numerical problems.");
        }
        finally
        {
            guarded.Dispose();
        }
    }

    /// <summary>Builds and tokenizes a prompt inside the lifetime guard, for code that cannot hold the guard.</summary>
    private Sequences EncodePrompt(NeuTTSVoice voice, string text)
    {
        using var lifetime = _lifetime.Enter();
        return _tokenizer.Encode(ApplyChatTemplate(voice, text));
    }

    private async IAsyncEnumerable<AudioResult> StreamAudio(
        string text,
        NeuTTSGenerationOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        // The reference codes are decoded as lookback context. NeuTTSVoice has checked them.
        var stream = new NeuTTSStreamDecoder(_neuCodecDecoder, options.Voice!.Codes.Span);
        var outcome = new GenerationOutcome();

        foreach (var part in SplitToFit(text, options))
        {
            await foreach (var code in StreamSpeechCodes(part, options, cancellationToken, outcome).ConfigureAwait(false))
            {
                stream.Add(code);

                if (stream.TryDecodeChunk() is { Length: > 0 } chunk)
                    yield return new AudioResult(PostProcessStreamed(chunk, options), SampleRate);
            }
        }

        // The parts form one signal, so the last result carries the flag for all of them, even
        // when no audio is left.
        var rest = stream.Flush();
        if (rest.Length > 0 || outcome.ReachedLengthLimit)
            yield return new AudioResult(PostProcessStreamed(rest, options), SampleRate) { ReachedLengthLimit = outcome.ReachedLengthLimit };
    }

    private static float[] PostProcessStreamed(float[] audio, NeuTTSGenerationOptions options)
    {
        if (OptionChecks.Required(options.ApplyPostProcessing))
            PostProcessAudioInPlace(audio.AsSpan(), OptionChecks.Required(options.OutputGain));
        return audio;
    }

    #endregion Async Token Generation

    #region Generation Methods

    /// <summary>
    /// Generates speech for <paramref name="text"/> in the voice of <see
    /// cref="NeuTTSGenerationOptions.Voice"/>, and returns the audio with the speech codes as a
    /// one-codebook grid. Post-processing follows <see cref="NeuTTSGenerationOptions.ApplyPostProcessing"/>.
    /// </summary>
    /// <remarks>
    /// Text whose prompt and estimated speech do not fit the length limit is split at sentence,
    /// clause or word boundaries and generated one part at a time, unless <see
    /// cref="NeuTTSGenerationOptions.SplitLongText"/> is false. The speech codes of all parts are
    /// decoded together.
    /// </remarks>
    /// <exception cref="ArgumentException">The text is empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="InvalidOperationException">
    /// The options set no voice, a generated code is out of range, or the model stopped generating
    /// speech, which an FP16 export with NaN logits does.
    /// </exception>
    /// <exception cref="CodecException">ONNX Runtime or GenAI failed during generation or decoding.</exception>
    public SpeechGenerationResult GenerateDetailed(
        string text, NeuTTSGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var merged = CheckGeneration(text, options);

        try
        {
            var speechCodeList = new List<long>();
            var outcome = new GenerationOutcome();
            foreach (var part in SplitToFit(text, merged))
            {
                var generatedTokens = GenerateSpeechCodes(part, merged, cancellationToken, outcome);
                speechCodeList.AddRange(ExtractSpeechCodes(generatedTokens.AsSpan()));
            }
            var speechCodes = speechCodeList.ToArray();
            var codes = new AudioCodes(speechCodes, 1, speechCodes.Length);

            if (speechCodes.Length == 0)
            {
                Trace.TraceWarning("NeuTTS generated no speech codes.");
                return new SpeechGenerationResult(
                    new AudioResult(Array.Empty<float>(), SampleRate) { ReachedLengthLimit = outcome.ReachedLengthLimit }, codes);
            }

            var audio = DecodeSpeechCodes(speechCodes, merged);
            return new SpeechGenerationResult(new AudioResult(audio, SampleRate) { ReachedLengthLimit = outcome.ReachedLengthLimit }, codes);
        }
        catch (Exception ex) when (IsRuntimeFailure(ex))
        {
            throw RuntimeFailure("generation", ex, text);
        }
    }

    /// <summary>
    /// Generates speech in the voice of <see cref="NeuTTSGenerationOptions.Voice"/>. NeuTTS has no
    /// built-in voice, so the voice is required. See <see cref="GenerateDetailed"/>.
    /// </summary>
    public AudioResult Generate(string text, NeuTTSGenerationOptions? options = null, CancellationToken cancellationToken = default) =>
        GenerateDetailed(text, options, cancellationToken).Audio;

    /// <summary>
    /// Streams audio in chunks of 25 speech codes (0.5 s). Each chunk is decoded with the codes
    /// around it and crossfaded into the next, as the upstream NeuTTS streaming does, so a chunk
    /// is returned once six more codes have been generated. Post-processing follows <see
    /// cref="NeuTTSGenerationOptions.ApplyPostProcessing"/>. Long text is split as in <see
    /// cref="GenerateDetailed"/>, and the parts stream as one continuous signal. The arguments
    /// are checked when this is called.
    /// </summary>
    /// <exception cref="ArgumentException">The text is empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">An option is out of range.</exception>
    /// <exception cref="InvalidOperationException">
    /// The options set no voice, a generated code is out of range, or the model stopped generating
    /// speech, which an FP16 export with NaN logits does.
    /// </exception>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(
        string text, NeuTTSGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        var merged = CheckGeneration(text, options);
        return StreamAudio(text, merged, cancellationToken);
    }

    #endregion Generation Methods

    #region Speech Code Extraction

    /// <summary>
    /// Returns the speech code of every speech token in <paramref name="generatedTokens"/>, in
    /// order. Other tokens are skipped.
    /// </summary>
    public long[] ExtractSpeechCodes(long[] generatedTokens)
    {
        using var lifetime = _lifetime.Enter();
        return ExtractSpeechCodes(generatedTokens.AsSpan());
    }

    /// <summary>
    /// Returns the speech code of every <c>&lt;|speech_n|&gt;</c> token in
    /// <paramref name="generatedTokens"/>, in order. Other tokens are skipped.
    /// </summary>
    public long[] ExtractSpeechCodes(ReadOnlySpan<long> generatedTokens)
    {
        using var lifetime = _lifetime.Enter();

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
    internal string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        using var lifetime = _lifetime.Enter();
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
    internal (int totalTokens, int speechTokens, int textTokens) GetTokenStats(long[] tokens)
    {
        using var lifetime = _lifetime.Enter();
        return GetTokenStats(tokens.AsSpan());
    }

    /// <summary>
    /// Counts the tokens, the speech tokens among them, and the rest.
    /// </summary>
    internal (int totalTokens, int speechTokens, int textTokens) GetTokenStats(ReadOnlySpan<long> tokens)
    {
        using var lifetime = _lifetime.Enter();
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
        using var lifetime = _lifetime.Enter();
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

    private float[] DecodeSpeechCodes(long[] codes, NeuTTSGenerationOptions options)
    {
        if (OptionChecks.Required(options.ValidateCodes))
            ValidateSpeechCodes(codes);

        var audio = _neuCodecDecoder.DecodeToMonoAudio(codes.AsSpan());

        if (OptionChecks.Required(options.ApplyPostProcessing))
            PostProcessAudioInPlace(audio.AsSpan(), OptionChecks.Required(options.OutputGain));

        return audio;
    }

    /// <summary>Sets the search options and returns the max_length used.</summary>
    private static int ConfigureGeneratorParams(GeneratorParams generatorParams, NeuTTSGenerationOptions options, int promptLength)
    {
        GenAiSearchOptions.ApplyLengthAndBeams(generatorParams, promptLength,
            OptionChecks.Required(options.MaxNewTokens), OptionChecks.Required(options.MinNewTokens), MaxContextTokens,
            beams: null, options.PastPresentShareBuffer);
        GenAiSearchOptions.ApplySampling(generatorParams, options);
        return GenAiSearchOptions.MaxLength(promptLength, OptionChecks.Required(options.MaxNewTokens), MaxContextTokens);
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
        _phonemizer?.Dispose();
        _tokenizer?.Dispose();

        if (_ownsDecoder)
        {
            _neuCodecDecoder.Dispose();
        }

        if (_ownsModel)
        {
            _model?.Dispose();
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
