using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Maya1;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Maya1 Text-to-Speech model using ONNX Runtime GenAI.
/// Optimized for GPU inference with minimal CPU-GPU transfers.
/// </summary>
public sealed class Maya1 : INeuralCodec
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly SNAC _decoder;
    private readonly Maya1Config _config;
    private readonly bool _ownsModel;
    private readonly bool _ownsDecoder;
    private CachedGenerator? _cachedGenerator;
    private bool _disposed = false;

    public IModelConfig Config => _config;

    public Maya1(string modelPath, string snacDecoderPath, bool useGpu = true)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!Directory.Exists(modelPath))
            throw new LoadException($"Model directory not found: {modelPath}", "Maya1", modelPath);

        _config = new Maya1Config { ModelPath = modelPath };

        try
        {
            var genaiConfig = new Microsoft.ML.OnnxRuntimeGenAI.Config(modelPath);
            genaiConfig.ClearProviders();
            if (useGpu)
            {
                genaiConfig.AppendProvider("CUDAExecutionProvider");
            }

            _ownsModel = true;
            _ownsDecoder = true;
            _model = new Model(modelPath);
            _tokenizer = new Tokenizer(_model);
            _decoder = new SNAC(snacDecoderPath, useGpu: useGpu);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load Maya1 model: {ex.Message}", ex, "Maya1", modelPath);
        }
    }

    public Maya1(Model model, string snacDecoderPath, bool useGpu = true, bool ownsModel = true)
    {
        ArgumentNullException.ThrowIfNull(model);

        _config = new Maya1Config();

        try
        {
            _ownsModel = ownsModel;
            _ownsDecoder = true;
            _model = model;
            _tokenizer = new Tokenizer(_model);
            _decoder = new SNAC(snacDecoderPath, useGpu: useGpu);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to initialize Maya1 model: {ex.Message}", ex, "Maya1", "");
        }
    }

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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string FormatPrompt(string text, string description)
    {
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (string.IsNullOrEmpty(description))
            throw new ArgumentException("Description cannot be null or empty", nameof(description));

        return $"<description=\"{description}\"> {text}";
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int[] BuildPromptTokens(string text, string description)
    {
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

    #endregion

    #region Token Generation

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] GenerateTokens(string text, Maya1Config.GenerationOptions? options = null)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        var promptTokens = BuildPromptTokens(text, options.Description);

        if (options.Verbose)
        {
            Console.WriteLine($"Prompt length: {promptTokens.Length} tokens");
        }

        CachedGenerator? generator = Interlocked.Exchange(ref _cachedGenerator, null);
        if (generator is null)
        {
            generator?.Dispose();

            using var generatorParams = new GeneratorParams(_model);
            UpdateGeneratorParamsFromOptions(generatorParams, options);
            generator = new CachedGenerator(new Generator(_model, generatorParams));
        }

        try
        {
            generator.Generator.AppendTokens(promptTokens);

            var tokenList = new List<long>(options.MaxLength);

            Span<long> recentWindow = stackalloc long[14];
            int windowIndex = 0;
            bool windowFull = false;

            while (!generator.Generator.IsDone())
            {
                if (options.MaxLength > 0 && tokenList.Count >= options.MaxLength)
                {
                    break;
                }

                generator.Generator.GenerateNextToken();

                if (generator.Generator.IsDone())
                    break;

                var generatedSequence = generator.Generator.GetSequence(0);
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
                            if (options.Verbose)
                                Console.WriteLine($"Detected repetition loop at token {tokenList.Count}, stopping generation");
                            break;
                        }
                    }
                }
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

    #endregion

    #region Async Token Generation

    public async IAsyncEnumerable<long> GenerateTokensAsync(
        string text,
        Maya1Config.GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        var promptTokens = BuildPromptTokens(text, options.Description);

        if (options.Verbose)
        {
            Console.WriteLine($"Prompt length: {promptTokens.Length} tokens");
        }

        CachedGenerator? generator = Interlocked.Exchange(ref _cachedGenerator, null);
        if (generator is null)
        {
            generator?.Dispose();

            using var generatorParams = new GeneratorParams(_model);
            UpdateGeneratorParamsFromOptions(generatorParams, options);
            generator = new CachedGenerator(new Generator(_model, generatorParams));
        }


        try
        {
            generator.Generator.AppendTokens(promptTokens);

            int tokenCount = 0;
            var recentWindow = new long[14];
            int windowIndex = 0;
            bool windowFull = false;

            while (!generator.Generator.IsDone() && !cancellationToken.IsCancellationRequested)
            {
                if (options.MaxLength > 0 && tokenCount >= options.MaxLength)
                {
                    break;
                }

                await YieldAwaiter.Instance;
                generator.Generator.GenerateNextToken();

                if (generator.Generator.IsDone())
                    break;

                var lastToken = await Task.Run(() =>
                {
                    var sequence = generator.Generator.GetSequence(0);
                    return sequence.Length > 0 ? (long?)sequence[^1] : null;
                }, cancellationToken);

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
                            {
                                Console.WriteLine($"Detected repetition loop at token {tokenCount}, stopping generation");
                                yield break;
                            }
                        }
                    }
                }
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

    #endregion

    #region Audio Token Extraction

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        return Maya1TokenConverter.ExtractAudioTokens(allTokens, Maya1Config.SpecialTokens.CodeEnd);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(long[] allTokens)
    {
        return ExtractAudioTokens(allTokens.AsSpan());
    }

    #endregion

    #region Speech Generation

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(string text, Maya1Config.GenerationOptions? options = null)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        try
        {
            var allTokens = GenerateTokens(text, options);

            if (options.Verbose)
            {
                Console.WriteLine($"Generated {allTokens.Length} total tokens");
            }

            var audioTokens = ExtractAudioTokens(allTokens);

            if (options.Verbose)
            {
                Console.WriteLine($"Extracted {audioTokens.Length} audio tokens");
            }

            if (audioTokens.Length == 0)
            {
                Console.WriteLine("Warning: No audio tokens generated");
                return Array.Empty<float>();
            }

            var snacCodes = Maya1TokenConverter.ConvertTokensToSnacCodes(audioTokens.AsSpan(), Maya1Config.SpecialTokens.CodeEnd, options.Verbose);
            var audio = _decoder.Decode(snacCodes);

            const int warmupSamples = 2048;
            if (audio.Length > warmupSamples)
            {
                var trimmedLength = audio.Length - warmupSamples;
                var trimmedAudio = new float[trimmedLength];
                Array.Copy(audio, warmupSamples, trimmedAudio, 0, trimmedLength);

                if (options.Verbose)
                {
                    double duration = trimmedLength / (double)_config.SampleRate;
                    Console.WriteLine($"Generated {trimmedLength} samples ({duration:F2}s at {_config.SampleRate}Hz)");
                }

                return trimmedAudio;
            }

            return audio;
        }
        catch (Exception ex) when (ex is not CodecException)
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

    public async IAsyncEnumerable<float[]> GenerateSpeechAsync(
        string text,
        Maya1Config.GenerationOptions? options = null,
        int chunkSize = 0,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (chunkSize <= 0)
        {
            var audio = await Task.Run(() => GenerateSpeech(text, options), cancellationToken);
            yield return audio;
            yield break;
        }

        var tokenBuffer = new List<long>(chunkSize);

        await foreach (var token in GenerateTokensAsync(text, options, cancellationToken))
        {
            if (token >= Maya1Config.SpecialTokens.CodeStart && token < Maya1Config.SpecialTokens.CodeEnd)
            {
                tokenBuffer.Add(token);

                if (tokenBuffer.Count >= chunkSize)
                {
                    var snacCodes = Maya1TokenConverter.ConvertTokensToSnacCodes(tokenBuffer.ToArray().AsSpan(), Maya1Config.SpecialTokens.CodeEnd, false);
                    var audioChunk = _decoder.Decode(snacCodes);
                    yield return audioChunk;
                    tokenBuffer.Clear();
                }
            }
        }

        if (tokenBuffer.Count > 0)
        {
            var snacCodes = Maya1TokenConverter.ConvertTokensToSnacCodes(tokenBuffer.ToArray().AsSpan(), Maya1Config.SpecialTokens.CodeEnd, false);
            var audioChunk = _decoder.Decode(snacCodes);
            yield return audioChunk;
        }
    }

    #endregion

    #region Utility Methods

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string[] GetVoiceDescriptions() => Maya1Config.VoiceDescriptions.All;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsValidDescription(string description)
    {
        return !string.IsNullOrWhiteSpace(description);
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        return
            serviceKey is not null ? null :
            serviceType == typeof(Model) ? _model :
            serviceType == typeof(Tokenizer) ? _tokenizer :
            serviceType == typeof(SNAC) ? _decoder :
            serviceType == typeof(Maya1Config) ? _config :
            serviceType?.IsInstanceOfType(this) is true ? this :
            null;
    }

    #endregion

    #region Private Methods

    private static void UpdateGeneratorParamsFromOptions(GeneratorParams generatorParams, Maya1Config.GenerationOptions options)
    {
        try
        {
            generatorParams.SetSearchOption("max_length", options.MaxLength);
        }
        catch (OnnxRuntimeGenAIException)
        {
        }

        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);
    }

    #endregion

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
        public void GetResult() { }
    }

    #endregion

    #region IDisposable

    private void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            if (Interlocked.Exchange(ref _cachedGenerator, null) is CachedGenerator cachedGenerator)
            {
                cachedGenerator.Dispose();
            }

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

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion
}