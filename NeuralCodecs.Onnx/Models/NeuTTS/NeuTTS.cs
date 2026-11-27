using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models.NeuCodec;
using NeuralCodecs.Onnx.Text;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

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
    private readonly NeuTTSPhonemizer _phonemizer;
    private readonly NeuCodecDecoder? _neuCodecDecoder;
    private readonly string _modelPath;
    private readonly string? _codecModelPath;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private bool _disposed;

    private const string SPEECH_GENERATION_END_TAG = "<|SPEECH_GENERATION_END|>";
    private const string TEXT_PROMPT_START_TAG = "<|TEXT_PROMPT_START|>";
    private const string TEXT_PROMPT_END_TAG = "<|TEXT_PROMPT_END|>";
    private const string SPEECH_GENERATION_START_TAG = "<|SPEECH_GENERATION_START|>";

    public bool HasDecoder => _neuCodecDecoder != null;

    /// <summary>
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => NeuCodecDecoder.SampleRate;

    [GeneratedRegex(@"<\|speech_(\d+)\|>", RegexOptions.Compiled | RegexOptions.CultureInvariant)]
    private static partial Regex SpeechCodeRegex();

    public NeuTTS(string modelPath, string codecModelPath, OnnxRuntimeOptions? runtimeOptions = null, EspeakConfig? espeakConfig = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));
        if (!Directory.Exists(modelPath))
            throw new DirectoryNotFoundException($"Model directory not found: {modelPath}");
        if (!File.Exists(codecModelPath))
            throw new FileNotFoundException($"Codec model file not found: {codecModelPath}");

        _modelPath = modelPath;
        _codecModelPath = codecModelPath;

        _ownsModel = true;
        _ownsDecoder = true;
        _model = global::NeuralCodecs.Onnx.Runtime.GenAiModelLoader.Load(modelPath, runtimeOptions, DeviceConfiguration.CUDA());
        try
        {
            _tokenizer = new Tokenizer(_model);
            _phonemizer = CreatePhonemizer(espeakConfig);
            _neuCodecDecoder = new NeuCodecDecoder(codecModelPath, runtimeOptions: OnnxRuntimeOptions.Resolve(runtimeOptions, OnnxRuntimeOptions.Cuda()));
        }
        catch
        {
            _phonemizer?.Dispose();
            _tokenizer?.Dispose();
            _model.Dispose();
            throw;
        }
    }

    public NeuTTS(Model model, string codecModelPath, bool ownsModel = true, EspeakConfig? espeakConfig = null)
    {
        if (model is null)
            throw new ArgumentNullException(nameof(model));
        if (!File.Exists(codecModelPath))
            throw new FileNotFoundException($"Codec model file not found: {codecModelPath}");

        _modelPath = string.Empty;
        _codecModelPath = codecModelPath;

        _ownsModel = ownsModel;
        _ownsDecoder = true;
        _model = model;
        try
        {
            _tokenizer = new Tokenizer(_model);
            _phonemizer = CreatePhonemizer(espeakConfig);
            _neuCodecDecoder = new NeuCodecDecoder(codecModelPath);
        }
        catch
        {
            // The caller keeps ownership of the model when construction fails.
            _phonemizer?.Dispose();
            _tokenizer?.Dispose();
            throw;
        }
    }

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
        _tokenizer = new Tokenizer(_model);
        try
        {
            _phonemizer = CreatePhonemizer(espeakConfig);
        }
        catch
        {
            _tokenizer.Dispose();
            throw;
        }
        _neuCodecDecoder = decoder;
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

    private string ApplyChatTemplate(ReadOnlySpan<long> refCodes, string refText, string inputText)
    {
        string phonemizedRefText = ToPhones(refText);
        string phonemizedInputText = ToPhones(inputText);

        var handler = new DefaultInterpolatedStringHandler(
            phonemizedRefText.Length + phonemizedInputText.Length + 1, 0);
        handler.AppendLiteral(phonemizedRefText);
        handler.AppendLiteral(" ");
        handler.AppendLiteral(phonemizedInputText);
        string combinedPhonemes = handler.ToStringAndClear();

        int estimatedLength = refCodes.Length * 16;
        var sb = new StringBuilder(estimatedLength);

        foreach (var code in refCodes)
        {
            sb.Append("<|speech_");
            sb.Append(code);
            sb.Append("|>");
        }

        var codesString = sb.ToString();

        return $"user: Convert the text to speech:{TEXT_PROMPT_START_TAG}{combinedPhonemes}{TEXT_PROMPT_END_TAG}\n" +
               $"assistant:{SPEECH_GENERATION_START_TAG}{codesString}";
    }

    private long GetTokenId(string token)
    {
        int tokenId = NeuTTSPhonemizer.GetSpecialTokenId(token);
        return tokenId >= 0 ? tokenId : 0;
    }

    private const int FirstSpeechTokenId = 151671;
    private const int LastSpeechTokenId = 217206;
    private const int MaxLeadingNonSpeechTokens = 32;

    // In Fp16Mode, this many consecutive repeats of one token is treated as mode collapse and
    // ends generation. Shared by the batch and streaming paths so both stop at the same point.
    private const int MaxConsecutiveDuplicates = 20;

    private static bool IsSpeechToken(long token) => token is >= FirstSpeechTokenId and <= LastSpeechTokenId;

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

    public long[] GenerateSpeechCodes(string text, long[] refCodes, string refText, GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GenerateSpeechCodes(text, refCodes.AsSpan(), refText, options);
    }

    public long[] GenerateSpeechCodes(string text, ReadOnlySpan<long> refCodes, string refText, GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GenerateSpeechCodes(text, refCodes, refText, options, CancellationToken.None);
    }

    private long[] GenerateSpeechCodes(string text, ReadOnlySpan<long> refCodes, string refText, GenerationOptions? options, CancellationToken cancellationToken)
    {
        options ??= GenerationOptions.Default;

        var promptText = ApplyChatTemplate(refCodes, refText, text);
        using var sequences = _tokenizer.Encode(promptText);

        using var generatorParams = new GeneratorParams(_model);
        ConfigureGeneratorParams(generatorParams, options, sequences[0].Length);
        var generator = new Generator(_model, generatorParams);

        var eosTokenId = GetTokenId(SPEECH_GENERATION_END_TAG);

        try
        {
            generator.AppendTokenSequences(sequences);

            int promptLength = generator.GetSequence(0).Length;
            var tokenList = new List<long>(options.MaxLength);

            long lastToken = -1;
            int duplicateCount = 0;

            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                generator.GenerateNextToken();

                if (generator.IsDone())
                    break;

                var generatedSequence = generator.GetSequence(0);
                if (generatedSequence.Length > promptLength)
                {
                    long currentToken = generatedSequence[^1];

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

                    if (tokenList.Count >= options.MaxLength)
                    {
                        Trace.TraceWarning("NeuTTS reached MaxLength before the end-of-speech token.");
                        break;
                    }
                }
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

    public async IAsyncEnumerable<long> GenerateSpeechCodesStreamAsync(
        string text,
        ReadOnlyMemory<long> refCodes,
        string refText,
        GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= GenerationOptions.Default;

        var promptText = ApplyChatTemplate(refCodes.Span, refText, text);
        using var sequences = _tokenizer.Encode(promptText);

        using var generatorParams = new GeneratorParams(_model);
        ConfigureGeneratorParams(generatorParams, options, sequences[0].Length);
        var generator = new Generator(_model, generatorParams);

        var eosTokenId = GetTokenId(SPEECH_GENERATION_END_TAG);

        try
        {
            generator.AppendTokenSequences(sequences);

            int promptLength = generator.GetSequence(0).Length;
            var tokenList = new List<long>(options.MaxLength);

            const long MaxFSQCode = 65535;
            int lastExtractedCount = 0;
            int streamedCount = 0;

            long lastToken = -1;
            int duplicateCount = 0;

            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                await Task.CompletedTask.ConfigureAwait(ConfigureAwaitOptions.ForceYielding);
                generator.GenerateNextToken();

                if (generator.IsDone())
                    break;

                var generatedSequence = generator.GetSequence(0);
                if (generatedSequence.Length > promptLength)
                {
                    long currentToken = generatedSequence[^1];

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

                    int extractInterval = options.Fp16Mode ? 5 : 10;

                    if (tokenList.Count % extractInterval == 0 || currentToken == eosTokenId)
                    {
                        var decodedText = DecodeTokens([.. tokenList]);
                        var matches = SpeechCodeRegex().Matches(decodedText);

                        for (int i = lastExtractedCount; i < matches.Count; i++)
                        {
                            var match = matches[i];
                            if (match.Success && match.Groups.Count > 1)
                            {
                                ReadOnlySpan<char> codeStr = match.Groups[1].ValueSpan;
                                if (long.TryParse(codeStr, out long code))
                                {
                                    if (code >= 0 && code <= MaxFSQCode)
                                    {
                                        streamedCount++;
                                        yield return code;
                                    }
                                }
                            }
                        }

                        lastExtractedCount = matches.Count;
                    }

                    if (currentToken == eosTokenId)
                        break;

                    if (tokenList.Count >= options.MaxLength)
                    {
                        Trace.TraceWarning("NeuTTS reached MaxLength before the end-of-speech token.");
                        break;
                    }
                }
            }

            if (tokenList.Count > 0)
            {
                var decodedText = DecodeTokens([.. tokenList]);
                var matches = SpeechCodeRegex().Matches(decodedText);

                for (int i = lastExtractedCount; i < matches.Count; i++)
                {
                    var match = matches[i];
                    if (match.Success && match.Groups.Count > 1)
                    {
                        ReadOnlySpan<char> codeStr = match.Groups[1].ValueSpan;
                        if (long.TryParse(codeStr, out long code) && code >= 0 && code <= MaxFSQCode)
                        {
                            streamedCount++;
                            yield return code;
                        }
                    }
                }
            }

            if (streamedCount == 0)
                Trace.TraceWarning($"NeuTTS streamed no speech codes from {tokenList.Count} tokens, which usually means fp16 numerical problems.");
        }
        finally
        {
            generator.Dispose();
        }
    }

    public async IAsyncEnumerable<long> GenerateSpeechCodesStreamAsync(
        string text,
        long[] refCodes,
        string refText,
        GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await foreach (var code in GenerateSpeechCodesStreamAsync(text, refCodes.AsMemory(), refText, options, cancellationToken).ConfigureAwait(false))
        {
            yield return code;
        }
    }

    public async IAsyncEnumerable<float[]> GenerateAudioStreamAsync(
        string text,
        long[] refCodes,
        string refText,
        GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await foreach (var audio in GenerateAudioStreamAsync(text, refCodes.AsMemory(), refText, options, cancellationToken).ConfigureAwait(false))
        {
            yield return audio;
        }
    }

    public async IAsyncEnumerable<float[]> GenerateAudioStreamAsync(
        string text,
        ReadOnlyMemory<long> refCodes,
        string refText,
        GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        EnsureDecoderInitialized();
        options ??= GenerationOptions.Default;
        const int ChunkSize = 25;

        var codeBuffer = new List<long>(ChunkSize);

        await foreach (var code in GenerateSpeechCodesStreamAsync(text, refCodes, refText, options, cancellationToken).ConfigureAwait(false))
        {
            codeBuffer.Add(code);

            if (codeBuffer.Count >= ChunkSize)
            {
                yield return DecodeSpeechCodes([.. codeBuffer], options, postProcessByDefault: true);
                codeBuffer.Clear();
            }
        }

        if (codeBuffer.Count > 0)
        {
            yield return DecodeSpeechCodes([.. codeBuffer], options, postProcessByDefault: true);
        }
    }

    #endregion Async Token Generation

    #region Generation Methods

    public float[] Synthesize(string text, long[] referenceCodes, string referenceText)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Synthesize(text, referenceCodes.AsSpan(), referenceText, null).Audio;
    }

    public SynthesisResult Synthesize(string text, long[] referenceCodes, string referenceText, GenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Synthesize(text, referenceCodes.AsSpan(), referenceText, options);
    }

    public SynthesisResult Synthesize(string text, ReadOnlySpan<long> referenceCodes, string referenceText, GenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Synthesize(text, referenceCodes, referenceText, options, CancellationToken.None);
    }

    private SynthesisResult Synthesize(string text, ReadOnlySpan<long> referenceCodes, string referenceText, GenerationOptions? options, CancellationToken cancellationToken)
    {
        EnsureDecoderInitialized();

        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));
        if (referenceCodes.Length == 0)
            throw new ArgumentException("Reference codes cannot be empty", nameof(referenceCodes));
        if (string.IsNullOrWhiteSpace(referenceText))
            throw new ArgumentException("Reference text cannot be null or empty", nameof(referenceText));

        try
        {
            var generatedTokens = GenerateSpeechCodes(text, referenceCodes, referenceText, options, cancellationToken);
            var speechCodes = ExtractSpeechCodes(generatedTokens.AsSpan());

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

            var audio = DecodeSpeechCodes(speechCodes, options ?? GenerationOptions.Default, postProcessByDefault: false);

            return new SynthesisResult
            {
                Audio = audio,
                SpeechCodes = speechCodes,
                InputText = text,
                ReferenceText = referenceText,
            };
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            throw new InvalidOperationException($"Synthesis failed: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Synthesizes speech in the voice of <see cref="GenerationOptions.ReferenceCodes"/> and <see
    /// cref="GenerationOptions.ReferenceText"/>. NeuTTS has no built-in voice, so both are required.
    /// </summary>
    public AudioResult Synthesize(string text, GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (codes, referenceText) = RequireReference(options);
        return new AudioResult(Synthesize(text, codes.Span, referenceText, options, cancellationToken).Audio, SampleRate);
    }

    /// <summary>
    /// Streams audio decoded every 25 speech codes (0.5 s). The voice is chosen as in <see
    /// cref="Synthesize(string, GenerationOptions?, CancellationToken)"/>.
    /// </summary>
    public async IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(
        string text, GenerationOptions? options = null, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (codes, referenceText) = RequireReference(options);
        await foreach (var chunk in GenerateAudioStreamAsync(text, codes, referenceText, options, cancellationToken).ConfigureAwait(false))
        {
            if (chunk.Length > 0)
                yield return new AudioResult(chunk, SampleRate);
        }
    }

    private static (ReadOnlyMemory<long> Codes, string Text) RequireReference(GenerationOptions? options)
    {
        if (options?.ReferenceCodes is not { Length: > 0 } codes || string.IsNullOrWhiteSpace(options.ReferenceText))
            throw new InvalidOperationException(
                "NeuTTS clones a reference voice and has no default. Set GenerationOptions.ReferenceCodes " +
                "(see LoadReferenceCodes) and GenerationOptions.ReferenceText.");
        return (codes, options.ReferenceText);
    }

    #endregion Generation Methods

    #region Speech Code Extraction

    public long[] ExtractSpeechCodes(long[] generatedTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return ExtractSpeechCodes(generatedTokens.AsSpan());
    }

    public long[] ExtractSpeechCodes(ReadOnlySpan<long> generatedTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var decodedText = DecodeTokens(generatedTokens);
        var matches = SpeechCodeRegex().Matches(decodedText);

        const long MaxFSQCode = 65535;

        var result = new List<long>(matches.Count);

        foreach (Match match in matches)
        {
            if (match.Success && match.Groups.Count > 1)
            {
                ReadOnlySpan<char> codeStr = match.Groups[1].ValueSpan;
                if (long.TryParse(codeStr, out long code))
                {
                    if (code >= 0 && code <= MaxFSQCode)
                    {
                        result.Add(code);
                    }
                }
            }
        }

        return [.. result];
    }

    #endregion Speech Code Extraction

    #region Utility Methods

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

    public (int totalTokens, int speechTokens, int textTokens) GetTokenStats(long[] tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GetTokenStats(tokens.AsSpan());
    }

    public (int totalTokens, int speechTokens, int textTokens) GetTokenStats(ReadOnlySpan<long> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var decodedText = DecodeTokens(tokens);
        int speechTokens = SpeechCodeRegex().Count(decodedText);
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

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return
            serviceKey is not null ? null :
            serviceType == typeof(Model) ? _model :
            serviceType == typeof(Tokenizer) ? _tokenizer :
            serviceType == typeof(NeuCodecDecoder) ? _neuCodecDecoder :
            serviceType?.IsInstanceOfType(this) is true ? this :
            null;
    }

    #endregion Utility Methods

    #region Static Utility Methods

    public static long[] LoadReferenceCodes(string codesFilePath)
    {
        if (string.IsNullOrEmpty(codesFilePath))
            throw new ArgumentNullException(nameof(codesFilePath));

        if (!File.Exists(codesFilePath))
            throw new FileNotFoundException($"Codes file not found: {codesFilePath}");

        try
        {
            var extension = Path.GetExtension(codesFilePath).ToLowerInvariant();

            return extension switch
            {
                ".json" => LoadCodesFromJson(codesFilePath),
                ".bin" => LoadCodesFromBinary(codesFilePath),
                _ => throw new NotSupportedException($"Unsupported codes file format: {extension}")
            };
        }
        catch (Exception ex) when (ex is not NotSupportedException && ex is not FileNotFoundException)
        {
            throw new InvalidOperationException($"Failed to load reference codes: {ex.Message}", ex);
        }
    }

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
        var json = File.ReadAllText(filePath);
        return JsonSerializer.Deserialize<long[]>(json) ?? [];
    }

    private static void SaveCodesToJson(long[] codes, string filePath)
    {
        var json = JsonSerializer.Serialize(codes, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(filePath, json);
    }

    private static long[] LoadCodesFromBinary(string filePath)
    {
        var bytes = File.ReadAllBytes(filePath);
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

    #endregion Static Utility Methods

    #region Private Methods

    private float[] DecodeSpeechCodes(long[] codes, GenerationOptions options, bool postProcessByDefault)
    {
        if (options.ValidateCodes)
        {
            const long MaxFSQCode = 65535;
            foreach (var code in codes)
            {
                if (code is < 0 or > MaxFSQCode)
                    throw new InvalidOperationException($"Speech code {code} is outside the valid range 0 to {MaxFSQCode}.");
            }
        }

        var audio = _neuCodecDecoder!.DecodeToMonoAudio(codes.AsSpan());

        if (options.ApplyPostProcessing ?? postProcessByDefault)
            PostProcessAudioInPlace(audio.AsSpan(), options.OutputGain);

        return audio;
    }

    private static void ConfigureGeneratorParams(GeneratorParams generatorParams, GenerationOptions options, int promptLength)
    {
        // max_length includes the prompt and all generated tokens.
        if (promptLength >= options.MaxLength)
            throw new ArgumentException(
                $"Prompt has {promptLength} tokens, which leaves no room to generate within MaxLength {options.MaxLength}. " +
                "Use shorter reference audio or text, or increase MaxLength.");

        var minLength = Math.Min(Math.Max(options.MinLength, promptLength + options.MinNewTokens), options.MaxLength);

        generatorParams.SetSearchOption("max_length", options.MaxLength);
        generatorParams.SetSearchOption("min_length", minLength);
        generatorParams.SetSearchOption("do_sample", options.DoSample);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);
        generatorParams.SetSearchOption("past_present_share_buffer", options.PastPresentShareBuffer);

        if (options.Seed is int seed)
            generatorParams.SetSearchOption("random_seed", seed);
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

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}