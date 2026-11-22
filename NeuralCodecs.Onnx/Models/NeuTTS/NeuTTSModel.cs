using Microsoft.ML.OnnxRuntimeGenAI;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

public sealed partial class NeuTTS : IDisposable
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly TokenizerStream _tokenizerStream;
    private readonly NeuTTSPhonemizer _phonemizer;
    private readonly NeuCodecDecoder? _neuCodecDecoder;
    private readonly string _modelPath;
    private readonly string? _codecModelPath;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private CachedGenerator? _cachedGenerator;
    private bool _disposed;

    private const string SPEECH_GENERATION_END_TAG = "<|SPEECH_GENERATION_END|>";
    private const string TEXT_PROMPT_START_TAG = "<|TEXT_PROMPT_START|>";
    private const string TEXT_PROMPT_END_TAG = "<|TEXT_PROMPT_END|>";
    private const string SPEECH_GENERATION_START_TAG = "<|SPEECH_GENERATION_START|>";

    public bool HasDecoder => _neuCodecDecoder != null;

    [GeneratedRegex(@"<\|speech_(\d+)\|>", RegexOptions.Compiled | RegexOptions.CultureInvariant)]
    private static partial Regex SpeechCodeRegex();

    public NeuTTS(string modelPath, string codecModelPath, bool useGpu = true)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));
        if (!Directory.Exists(modelPath))
            throw new DirectoryNotFoundException($"Model directory not found: {modelPath}");
        if (!File.Exists(codecModelPath))
            throw new FileNotFoundException($"Codec model file not found: {codecModelPath}");

        _modelPath = modelPath;
        _codecModelPath = codecModelPath;

        Console.WriteLine($"Loading NeuTTS model from: {modelPath}");

        _ownsModel = true;
        _ownsDecoder = true;
        _model = global::NeuralCodecs.Onnx.Utils.GenAiModelLoader.Load(modelPath, useGpu);
        _tokenizer = new Tokenizer(_model);
        _tokenizerStream = _tokenizer.CreateStream();
        _phonemizer = new NeuTTSPhonemizer();

        if (!_phonemizer.ValidateEspeakInstallation())
        {
            Console.WriteLine("Warning: espeak-ng validation failed. Phonemization may not work correctly.");
        }

        _neuCodecDecoder = new NeuCodecDecoder(codecModelPath, options: new global::NeuralCodecs.Onnx.Config.DecodingOptions
        {
            Provider = useGpu ? global::NeuralCodecs.Onnx.Config.ExecutionProvider.CUDA : global::NeuralCodecs.Onnx.Config.ExecutionProvider.CPU
        });
        Console.WriteLine($"NeuCodec decoder loaded from: {codecModelPath}");
        Console.WriteLine($"Sample Rate: {NeuCodecDecoder.SampleRate} Hz, Hop Length: {NeuCodecDecoder.HopLength} samples");
        Console.WriteLine("NeuTTS model loaded successfully");
    }

    public NeuTTS(Model model, string codecModelPath, bool ownsModel = true)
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
        _tokenizer = new Tokenizer(_model);
        _tokenizerStream = _tokenizer.CreateStream();
        _phonemizer = new NeuTTSPhonemizer();

        if (!_phonemizer.ValidateEspeakInstallation())
        {
            Console.WriteLine("Warning: espeak-ng validation failed. Phonemization may not work correctly.");
        }

        _neuCodecDecoder = new NeuCodecDecoder(codecModelPath);
    }

    public NeuTTS(Model model, NeuCodecDecoder decoder, bool ownsModel = true, bool ownsDecoder = true)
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
        _tokenizerStream = _tokenizer.CreateStream();
        _phonemizer = new NeuTTSPhonemizer();
        _neuCodecDecoder = decoder;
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
            "Use an FP32 export such as neutts-air-onnx.");
    }

    #region Token Generation

    public long[] GenerateSpeechCodes(string text, long[] refCodes, string refText, GenerationOptions? options = null)
    {
        return GenerateSpeechCodes(text, refCodes.AsSpan(), refText, options);
    }

    public long[] GenerateSpeechCodes(string text, ReadOnlySpan<long> refCodes, string refText, GenerationOptions? options = null)
    {
        options ??= GenerationOptions.Default;

        var promptText = ApplyChatTemplate(refCodes, refText, text);
        using var sequences = _tokenizer.Encode(promptText);

        CachedGenerator? generator = Interlocked.Exchange(ref _cachedGenerator, null);
        if (generator is null)
        {
            generator?.Dispose();

            using var generatorParams = new GeneratorParams(_model);
            ConfigureGeneratorParams(generatorParams, options, sequences[0].Length);
            generator = new CachedGenerator(new Generator(_model, generatorParams));
        }

        var eosTokenId = GetTokenId(SPEECH_GENERATION_END_TAG);

        try
        {
            generator.Generator.AppendTokenSequences(sequences);

            int promptLength = generator.Generator.GetSequence(0).Length;
            var tokenList = new List<long>(options.MaxLength);

            long lastToken = -1;
            int duplicateCount = 0;
            const int MaxDuplicates = 20;

            while (!generator.Generator.IsDone())
            {
                generator.Generator.GenerateNextToken();

                if (generator.Generator.IsDone())
                    break;

                var generatedSequence = generator.Generator.GetSequence(0);
                if (generatedSequence.Length > promptLength)
                {
                    long currentToken = generatedSequence[^1];

                    if (currentToken == lastToken)
                    {
                        duplicateCount++;
                        if (duplicateCount >= MaxDuplicates && options.Fp16Mode)
                        {
                            Console.WriteLine($"WARNING: Mode collapse detected - {duplicateCount} consecutive duplicates of token {currentToken}");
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
                        Console.WriteLine("WARNING: Reached max length, stopping generation");
                        break;
                    }
                }
            }

            if (tokenList.Count == 0)
            {
                Console.WriteLine("ERROR: Generated 0 tokens - possible fp16 numerical instability");
                Console.WriteLine($"Prompt length: {promptLength}, Do sample: {options.DoSample}, Temperature: {options.Temperature}");
            }
            else if (tokenList.Count < 5)
            {
                Console.WriteLine($"WARNING: Generated only {tokenList.Count} tokens - may indicate fp16 issues");
            }

            return tokenList.ToArray();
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

    #endregion Token Generation

    #region Async Token Generation

    public async IAsyncEnumerable<long> GenerateSpeechCodesStreamAsync(
        string text,
        ReadOnlyMemory<long> refCodes,
        string refText,
        GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        options ??= GenerationOptions.Default;

        var promptText = ApplyChatTemplate(refCodes.Span, refText, text);
        using var sequences = _tokenizer.Encode(promptText);

        CachedGenerator? generator = Interlocked.Exchange(ref _cachedGenerator, null);
        if (generator is null)
        {
            generator?.Dispose();

            using var generatorParams = new GeneratorParams(_model);
            ConfigureGeneratorParams(generatorParams, options, sequences[0].Length);
            generator = new CachedGenerator(new Generator(_model, generatorParams));
        }

        var eosTokenId = GetTokenId(SPEECH_GENERATION_END_TAG);

        try
        {
            generator.Generator.AppendTokenSequences(sequences);

            int promptLength = generator.Generator.GetSequence(0).Length;
            var tokenList = new List<long>(options.MaxLength);

            const long MaxFSQCode = 65535;
            int lastExtractedCount = 0;
            int streamedCount = 0;

            long lastToken = -1;
            int duplicateCount = 0;
            const int MaxDuplicates = 15;

            while (!generator.Generator.IsDone() && !cancellationToken.IsCancellationRequested)
            {
                await YieldAwaiter.Instance;
                generator.Generator.GenerateNextToken();

                if (generator.Generator.IsDone())
                    break;

                var generatedSequence = generator.Generator.GetSequence(0);
                if (generatedSequence.Length > promptLength)
                {
                    long currentToken = generatedSequence[^1];

                    if (currentToken == lastToken)
                    {
                        duplicateCount++;
                        if (duplicateCount >= MaxDuplicates && options.Fp16Mode)
                        {
                            Console.WriteLine($"Stream WARNING: Mode collapse detected at token {tokenList.Count}");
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
                        var decodedText = DecodeTokens(tokenList.ToArray().AsSpan());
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
                        Console.WriteLine("Stream WARNING: Reached max length");
                        break;
                    }
                }
            }

            if (tokenList.Count > 0)
            {
                var decodedText = DecodeTokens(tokenList.ToArray().AsSpan());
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
            {
                Console.WriteLine($"ERROR: Streamed 0 codes from {tokenList.Count} tokens - possible fp16 issue");
            }
            else
            {
                Console.WriteLine($"Streaming completed. Generated {streamedCount} speech codes from {tokenList.Count} tokens");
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

    public async IAsyncEnumerable<long> GenerateSpeechCodesStreamAsync(
        string text,
        long[] refCodes,
        string refText,
        GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var code in GenerateSpeechCodesStreamAsync(text, refCodes.AsMemory(), refText, options, cancellationToken))
        {
            yield return code;
        }
    }

    public async IAsyncEnumerable<float[]> GenerateAudioStreamAsync(
        string text,
        long[] refCodes,
        string refText,
        NeuTTSGenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var audio in GenerateAudioStreamAsync(text, refCodes.AsMemory(), refText, options, cancellationToken))
        {
            yield return audio;
        }
    }

    public async IAsyncEnumerable<float[]> GenerateAudioStreamAsync(
        string text,
        ReadOnlyMemory<long> refCodes,
        string refText,
        NeuTTSGenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        EnsureDecoderInitialized();
        options ??= NeuTTSGenerationOptions.Default;
        const int ChunkSize = 25;

        var codeBuffer = new List<long>(ChunkSize);

        await foreach (var code in GenerateSpeechCodesStreamAsync(text, refCodes, refText, null, cancellationToken))
        {
            codeBuffer.Add(code);

            if (codeBuffer.Count >= ChunkSize)
            {
                var audioChunk = _neuCodecDecoder!.DecodeToMonoAudio(codeBuffer.ToArray().AsSpan());

                if (options.ApplyPostProcessing)
                {
                    PostProcessAudioInPlace(audioChunk.AsSpan(), options.OutputGain);
                }

                yield return audioChunk;
                codeBuffer.Clear();
            }
        }

        if (codeBuffer.Count > 0)
        {
            var audioChunk = _neuCodecDecoder!.DecodeToMonoAudio(codeBuffer.ToArray().AsSpan());

            if (options.ApplyPostProcessing)
            {
                PostProcessAudioInPlace(audioChunk.AsSpan(), options.OutputGain);
            }

            yield return audioChunk;
        }
    }

    #endregion Async Token Generation

    #region Generation Methods

    public float[] Generate(string text, ReadOnlySpan<long> referenceCodes, string referenceText)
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
            Console.WriteLine($"Synthesizing: \"{text}\"");
            Console.WriteLine($"Reference: \"{referenceText}\"");

            var generatedTokens = GenerateSpeechCodes(text, referenceCodes, referenceText);
            var speechCodes = ExtractSpeechCodes(generatedTokens.AsSpan());

            Console.WriteLine($"Generated {speechCodes.Length} speech codes");
            if (speechCodes.Length == 0)
            {
                Console.WriteLine("WARNING: No speech codes were generated");
                return Array.Empty<float>();
            }

            return _neuCodecDecoder!.DecodeToMonoAudio(speechCodes);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Synthesis failed: {ex.Message}", ex);
        }
    }

    public float[] Synthesize(string text, long[] referenceCodes, string referenceText)
    {
        return Generate(text, referenceCodes.AsSpan(), referenceText);
    }

    public SynthesisResult Synthesize(string text, long[] referenceCodes, string referenceText, GenerationOptions? options)
    {
        return Synthesize(text, referenceCodes.AsSpan(), referenceText, options);
    }

    public SynthesisResult Synthesize(string text, ReadOnlySpan<long> referenceCodes, string referenceText, GenerationOptions? options)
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
            Console.WriteLine($"Synthesizing: \"{text}\"");
            Console.WriteLine($"Reference: \"{referenceText}\"");

            var ttsStopwatch = System.Diagnostics.Stopwatch.StartNew();
            var generatedTokens = GenerateSpeechCodes(text, referenceCodes, referenceText, options);
            var speechCodes = ExtractSpeechCodes(generatedTokens.AsSpan());
            ttsStopwatch.Stop();

            Console.WriteLine($"Generated {speechCodes.Length} speech codes from {generatedTokens.Length} tokens in {ttsStopwatch.ElapsedMilliseconds}ms");

            if (speechCodes.Length == 0)
            {
                Console.WriteLine("WARNING: No speech codes were generated");
                return new SynthesisResult
                {
                    Audio = Array.Empty<float>(),
                    SpeechCodes = Array.Empty<long>(),
                    InputText = text,
                    ReferenceText = referenceText,
                };
            }

            var audio = _neuCodecDecoder!.DecodeToMonoAudio(speechCodes);

            return new SynthesisResult
            {
                Audio = audio,
                SpeechCodes = speechCodes,
                InputText = text,
                ReferenceText = referenceText,
            };
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Synthesis failed: {ex.Message}", ex);
        }
    }

    public async IAsyncEnumerable<float[]> GenerateStreamAsync(
        string text,
        long[] referenceCodes,
        string referenceText,
        NeuTTSGenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await foreach (var chunk in GenerateStreamAsync(text, referenceCodes.AsMemory(), referenceText, options, cancellationToken))
        {
            yield return chunk;
        }
    }

    public async IAsyncEnumerable<float[]> GenerateStreamAsync(
        string text,
        ReadOnlyMemory<long> referenceCodes,
        string referenceText,
        NeuTTSGenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        Console.WriteLine($"Starting streaming synthesis for: \"{text}\"");

        await foreach (var audioChunk in GenerateAudioStreamAsync(text, referenceCodes, referenceText, options, cancellationToken))
        {
            yield return audioChunk;
        }

        Console.WriteLine("Streaming synthesis completed");
    }

    #endregion Generation Methods

    #region Speech Code Extraction

    public long[] ExtractSpeechCodes(long[] generatedTokens)
    {
        return ExtractSpeechCodes(generatedTokens.AsSpan());
    }

    public long[] ExtractSpeechCodes(ReadOnlySpan<long> generatedTokens)
    {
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

        return result.ToArray();
    }

    #endregion Speech Code Extraction

    #region Utility Methods

    public string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        var sb = new StringBuilder(tokens.Length * 4);

        foreach (var token in tokens)
        {
            sb.Append(_tokenizerStream.Decode((int)token));
        }

        return sb.ToString();
    }

    public (int totalTokens, int speechTokens, int textTokens) GetTokenStats(long[] tokens)
    {
        return GetTokenStats(tokens.AsSpan());
    }

    public (int totalTokens, int speechTokens, int textTokens) GetTokenStats(ReadOnlySpan<long> tokens)
    {
        var decodedText = DecodeTokens(tokens);
        int speechTokens = SpeechCodeRegex().Count(decodedText);
        int textTokens = tokens.Length - speechTokens;
        return (tokens.Length, speechTokens, textTokens);
    }

    public string TestPhonemization(string text)
    {
        var result = ToPhones(text);
        Console.WriteLine($"Input: \"{text}\"");
        Console.WriteLine($"Phonemized: \"{result}\"");
        return result;
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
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

            Console.WriteLine($"Saved {codes.Length} reference codes to {filePath}");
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
        return JsonSerializer.Deserialize<long[]>(json) ?? Array.Empty<long>();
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

    private static void ConfigureGeneratorParams(GeneratorParams generatorParams, GenerationOptions options, int promptLength)
    {
        // As in the reference implementation, max_length is the whole context, including the prompt.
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

        if (options.RandomSeed is int seed)
            generatorParams.SetSearchOption("random_seed", seed);
    }

    #endregion Private Methods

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

        public void GetResult()
        { }
    }

    #endregion Supporting Types

    #region IDisposable

    private void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            if (Interlocked.Exchange(ref _cachedGenerator, null) is CachedGenerator cachedGenerator)
            {
                cachedGenerator.Dispose();
            }

            _tokenizerStream?.Dispose();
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