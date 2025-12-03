using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Onnx.Models.NeuTTS;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models
{
    public partial class NeuTTSModel : IDisposable
    {
        private readonly Model _model;
        private readonly Tokenizer _tokenizer;
        private readonly TokenizerStream _tokenizerStream;
        private readonly NeuTTSPhonemizer _phonemizer;
        private readonly NeuCodecDecoder _neuCodecDecoder;
        private readonly string _modelPath;
        private readonly string? _codecModelPath;
        private bool _disposed = false;

        private const string SPEECH_REPLACE_TAG = "<|SPEECH_REPLACE|>";
        private const string SPEECH_GENERATION_START_TAG = "<|SPEECH_GENERATION_START|>";
        private const string SPEECH_GENERATION_END_TAG = "<|SPEECH_GENERATION_END|>";
        private const string TEXT_REPLACE_TAG = "<|TEXT_REPLACE|>";
        private const string TEXT_PROMPT_START_TAG = "<|TEXT_PROMPT_START|>";
        private const string TEXT_PROMPT_END_TAG = "<|TEXT_PROMPT_END|>";

        public bool HasDecoder => _neuCodecDecoder != null;

        public NeuTTSModel(string modelPath, string codecModelPath, bool useGpu = true)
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
            // var config = new Microsoft.ML.OnnxRuntimeGenAI.Config(modelPath);
            //var decoderConfig = new DecodingOptions();


            //if (useGpu)
            //{
            //    config.AppendProvider("CUDAExecutionProvider");
            //}

            _model = new Model(modelPath);
            _tokenizer = new Tokenizer(_model);
            _tokenizerStream = _tokenizer.CreateStream();
            _phonemizer = new NeuTTSPhonemizer();



            if (!_phonemizer.ValidateEspeakInstallation())
            {
                Console.WriteLine("Warning: espeak-ng validation failed. Phonemization may not work correctly.");
            }

            _neuCodecDecoder = new NeuCodecDecoder(codecModelPath);
            Console.WriteLine($"NeuCodec decoder loaded from: {codecModelPath}");
            Console.WriteLine($"Sample Rate: {NeuCodecDecoder.SampleRate} Hz, Hop Length: {NeuCodecDecoder.HopLength} samples");
            Console.WriteLine("NeuTTS model loaded successfully");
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

            var prompt = $"user: Convert the text to speech:{TEXT_PROMPT_START_TAG}{combinedPhonemes}{TEXT_PROMPT_END_TAG}\n" +
                        $"assistant:{SPEECH_GENERATION_START_TAG}{codesString}";

            return prompt;
        }

        private long GetTokenId(string token)
        {
            int tokenId = NeuTTSPhonemizer.GetSpecialTokenId(token);
            return tokenId >= 0 ? tokenId : 0;
        }

        public long[] GenerateSpeechCodes(string text, long[] refCodes, string refText, GenerationOptions? options = null)
        {
            return GenerateSpeechCodes(text, refCodes.AsSpan(), refText, options);
        }

        public long[] GenerateSpeechCodes(string text, ReadOnlySpan<long> refCodes, string refText, GenerationOptions? options = null)
        {
            options ??= GenerationOptions.Default;
            
            var promptText = ApplyChatTemplate(refCodes, refText, text);
            var sequences = _tokenizer.Encode(promptText);

            using var generatorParams = new GeneratorParams(_model);
            generatorParams.SetSearchOption("max_length", options.MaxLength);
            generatorParams.SetSearchOption("min_length", options.MinLength);
            generatorParams.SetSearchOption("do_sample", options.DoSample);
            generatorParams.SetSearchOption("temperature", options.Temperature);
            generatorParams.SetSearchOption("top_k", options.TopK);
            generatorParams.SetSearchOption("top_p", options.TopP);
            generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

            var eosTokenId = GetTokenId(SPEECH_GENERATION_END_TAG);

            using var generator = new Generator(_model, generatorParams);
            generator.AppendTokenSequences(sequences);

            int promptLength = generator.GetSequence(0).Length;
            var tokenBuffer = System.Buffers.ArrayPool<long>.Shared.Rent(options.MaxLength);
            int tokenCount = 0;

            long lastToken = -1;
            int duplicateCount = 0;
            const int MaxDuplicates = 20;

            try
            {
                //while (!generator.IsDone())
                while (true)
                {
                    generator.GenerateNextToken();

                    if (generator.IsDone())
                        break;

                    // Get the latest generated token
                    var generatedSequence = generator.GetSequence(0);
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

                        if (tokenCount < tokenBuffer.Length)
                        {
                            tokenBuffer[tokenCount++] = currentToken;
                        }

                        if (currentToken == eosTokenId)
                            break;

                        if (tokenCount >= options.MaxLength)
                        {
                            Console.WriteLine("WARNING: Reached max length, stopping generation");
                            break;
                        }
                    }
                }

                if (tokenCount == 0)
                {
                    Console.WriteLine("ERROR: Generated 0 tokens - possible fp16 numerical instability");
                    Console.WriteLine($"Prompt length: {promptLength}, Do sample: {options.DoSample}, Temperature: {options.Temperature}");
                }
                else if (tokenCount < 5)
                {
                    Console.WriteLine($"WARNING: Generated only {tokenCount} tokens - may indicate fp16 issues");
                }

                var result = new long[tokenCount];
                tokenBuffer.AsSpan(0, tokenCount).CopyTo(result);
                return result;
            }
            finally
            {
                System.Buffers.ArrayPool<long>.Shared.Return(tokenBuffer);
            }
        }

        public async IAsyncEnumerable<long> GenerateSpeechCodesStreamAsync(
            string text,
            ReadOnlyMemory<long> refCodes,
            string refText,
            GenerationOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            options ??= GenerationOptions.Default;

            var promptText = ApplyChatTemplate(refCodes.Span, refText, text);
            var sequences = _tokenizer.Encode(promptText);

            using var generatorParams = new GeneratorParams(_model);
            generatorParams.SetSearchOption("max_length", options.MaxLength);
            generatorParams.SetSearchOption("min_length", options.MinLength);
            generatorParams.SetSearchOption("do_sample", options.DoSample);
            generatorParams.SetSearchOption("temperature", options.Temperature);
            generatorParams.SetSearchOption("top_k", options.TopK);
            generatorParams.SetSearchOption("top_p", options.TopP);
            generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

            var eosTokenId = GetTokenId(SPEECH_GENERATION_END_TAG);

            using var generator = new Generator(_model, generatorParams);
            generator.AppendTokenSequences(sequences);

            int promptLength = generator.GetSequence(0).Length;
            var tokenBuffer = System.Buffers.ArrayPool<long>.Shared.Rent(options.MaxLength);
            int tokenCount = 0;

            var regex = new System.Text.RegularExpressions.Regex(@"<\|speech_(\d+)\|>",
                System.Text.RegularExpressions.RegexOptions.Compiled);
            const long MaxFSQCode = 65535;
            int lastExtractedCount = 0;
            int streamedCount = 0;

            long lastToken = -1;
            int duplicateCount = 0;
            const int MaxDuplicates = 15;

            try
            {
                //while (!generator.IsDone()) //v10 loop
                while (true)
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
                            if (duplicateCount >= MaxDuplicates && options.Fp16Mode)
                            {
                                Console.WriteLine($"Stream WARNING: Mode collapse detected at token {tokenCount}");
                                break;
                            }
                        }
                        else
                        {
                            duplicateCount = 0;
                            lastToken = currentToken;
                        }

                        if (tokenCount < tokenBuffer.Length)
                        {
                            tokenBuffer[tokenCount++] = currentToken;
                        }

                        int extractInterval = options.Fp16Mode ? 5 : 10;

                        if (tokenCount % extractInterval == 0 || currentToken == eosTokenId)
                        {
                            var tokenSpan = tokenBuffer.AsSpan(0, tokenCount);
                            var decodedText = DecodeTokens(tokenSpan);

                            var matches = regex.Matches(decodedText);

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
                                        else
                                        {
                                            Console.WriteLine($"Stream WARNING: Invalid code {code} (outside range [0, {MaxFSQCode}])");
                                        }
                                    }
                                    else
                                    {
                                        Console.WriteLine($"Stream ERROR: Could not parse '{codeStr.ToString()}' as long");
                                    }
                                }
                            }

                            lastExtractedCount = matches.Count;
                        }

                        if (currentToken == eosTokenId)
                            break;

                        if (tokenCount >= options.MaxLength)
                        {
                            Console.WriteLine("Stream WARNING: Reached max length");
                            break;
                        }
                    }

                    await Task.Yield();
                }

                if (tokenCount > 0)
                {
                    var tokenSpan = tokenBuffer.AsSpan(0, tokenCount);
                    var decodedText = DecodeTokens(tokenSpan);
                    var matches = regex.Matches(decodedText);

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
                    Console.WriteLine($"ERROR: Streamed 0 codes from {tokenCount} tokens - possible fp16 issue");
                }
                else
                {
                    Console.WriteLine($"Streaming completed. Generated {streamedCount} speech codes from {tokenCount} tokens");
                }
            }
            finally
            {
                System.Buffers.ArrayPool<long>.Shared.Return(tokenBuffer);
            }
        }
        /// <summary>
        /// Generates speech codes in a streaming fashion using text-based extraction (array overload).
        /// </summary>
        /// <param name="text">Text to synthesize</param>
        /// <param name="refCodes">Reference audio codes</param>
        /// <param name="refText">Reference text</param>
        /// <param name="options">Generation options</param>
        /// <param name="cancellationToken">Cancellation token</param>
        /// <returns>Async stream of generated speech codes</returns>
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
            SynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await foreach (var audio in GenerateAudioStreamAsync(text, refCodes.AsMemory(), refText, options, cancellationToken))
            {
                yield return audio;
            }
        }

        /// <summary>
        /// Generates audio stream directly from text (memory overload - optimized).
        /// Requires decoder to be initialized via constructor.
        /// </summary>
        /// <param name="text">Text to synthesize</param>
        /// <param name="refCodes">Reference audio codes</param>
        /// <param name="refText">Reference text</param>
        /// <param name="options">Synthesis options</param>
        /// <param name="cancellationToken">Cancellation token</param>
        /// <returns>Async stream of audio chunks</returns>
        public async IAsyncEnumerable<float[]> GenerateAudioStreamAsync(
            string text,
            ReadOnlyMemory<long> refCodes,
            string refText,
            SynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            EnsureDecoderInitialized();
            options ??= SynthesisOptions.Default;

            const int ChunkSize = 25;
            var codeBuffer = System.Buffers.ArrayPool<long>.Shared.Rent(ChunkSize);
            int bufferCount = 0;

            try
            {
                await foreach (var code in GenerateSpeechCodesStreamAsync(text, refCodes, refText, null, cancellationToken))
                {
                    codeBuffer[bufferCount++] = code;

                    if (bufferCount >= ChunkSize)
                    {
                        var audioChunk = _neuCodecDecoder.DecodeToMonoAudio(codeBuffer.AsSpan(0, bufferCount));

                        if (options.ApplyPostProcessing)
                        {
                            PostProcessAudioInPlace(audioChunk.AsSpan(), options.OutputGain);
                        }

                        yield return audioChunk;
                        bufferCount = 0;
                    }
                }

                if (bufferCount > 0)
                {
                    var audioChunk = _neuCodecDecoder.DecodeToMonoAudio(codeBuffer.AsSpan(0, bufferCount));

                    if (options.ApplyPostProcessing)
                    {
                        PostProcessAudioInPlace(audioChunk.AsSpan(), options.OutputGain);
                    }

                    yield return audioChunk;
                }
            }
            finally
            {
                System.Buffers.ArrayPool<long>.Shared.Return(codeBuffer);
            }
        }

        #region Synthesis Methods
        public float[] Synthesize(string text, ReadOnlySpan<long> referenceCodes, string referenceText)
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

                return _neuCodecDecoder.DecodeToMonoAudio(speechCodes);
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException($"Synthesis failed: {ex.Message}", ex);
            }
        }

        public float[] Synthesize(string text, long[] referenceCodes, string referenceText)
        {
            return Synthesize(text, referenceCodes.AsSpan(), referenceText);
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

                var audio = _neuCodecDecoder.DecodeToMonoAudio(speechCodes);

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

        public async IAsyncEnumerable<float[]> SynthesizeStreamAsync(
            string text,
            long[] referenceCodes,
            string referenceText,
            SynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await foreach (var chunk in SynthesizeStreamAsync(text, referenceCodes.AsMemory(), referenceText, options, cancellationToken))
            {
                yield return chunk;
            }
        }

        public async IAsyncEnumerable<float[]> SynthesizeStreamAsync(
            string text,
            ReadOnlyMemory<long> referenceCodes,
            string referenceText,
            SynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            Console.WriteLine($"Starting streaming synthesis for: \"{text}\"");

            await foreach (var audioChunk in GenerateAudioStreamAsync(text, referenceCodes, referenceText, options, cancellationToken))
            {
                yield return audioChunk;
            }

            Console.WriteLine("Streaming synthesis completed");
        }

        #endregion

        public long[] ExtractSpeechCodes(long[] generatedTokens)
        {
            return ExtractSpeechCodes(generatedTokens.AsSpan());
        }

        public long[] ExtractSpeechCodes(ReadOnlySpan<long> generatedTokens)
        {
            return ExtractSpeechCodesFromText(generatedTokens);
        }

        private long[] ExtractSpeechCodesFromText(ReadOnlySpan<long> generatedTokens)
        {
            var decodedText = DecodeTokens(generatedTokens);

            var regex = new System.Text.RegularExpressions.Regex(@"<\|speech_(\d+)\|>",
                System.Text.RegularExpressions.RegexOptions.Compiled);
            var matches = regex.Matches(decodedText);

            const long MaxFSQCode = 65535;

            var buffer = System.Buffers.ArrayPool<long>.Shared.Rent(matches.Count);
            int validCount = 0;

            try
            {
                for (int i = 0; i < matches.Count; i++)
                {
                    var match = matches[i];
                    if (match.Success && match.Groups.Count > 1)
                    {
                        ReadOnlySpan<char> codeStr = match.Groups[1].ValueSpan;
                        if (long.TryParse(codeStr, out long code))
                        {
                            if (code >= 0 && code <= MaxFSQCode)
                            {
                                buffer[validCount++] = code;
                            }
                        }
                    }
                }

                var result = new long[validCount];
                buffer.AsSpan(0, validCount).CopyTo(result);
                return result;
            }
            finally
            {
                System.Buffers.ArrayPool<long>.Shared.Return(buffer);
            }
        }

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
            var regex = new System.Text.RegularExpressions.Regex(@"<\|speech_(\d+)\|>",
                System.Text.RegularExpressions.RegexOptions.Compiled);
            int speechTokens = regex.Matches(decodedText).Count;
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

        private static bool ValidateFSQCodes(ReadOnlySpan<long> codes)
        {
            const long MaxFSQCode = 65535;

            foreach (var code in codes)
            {
                if (code < 0 || code > MaxFSQCode)
                    return false;
            }

            return true;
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

        #endregion

        public void Dispose()
        {
            Dispose(true);
            GC.SuppressFinalize(this);
        }

        protected virtual void Dispose(bool disposing)
        {
            if (!_disposed && disposing)
            {
                _tokenizerStream?.Dispose();
                _phonemizer?.Dispose();
                _tokenizer?.Dispose();
                _model?.Dispose();
                _neuCodecDecoder?.Dispose();

                _disposed = true;
            }
        }
    }
}