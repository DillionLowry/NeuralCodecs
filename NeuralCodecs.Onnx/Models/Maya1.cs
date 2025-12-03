using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Maya1;
using NeuralCodecs.Onnx.Utils;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Maya1 Text-to-Speech model using ONNX Runtime GenAI.
/// Optimized for GPU inference with minimal CPU-GPU transfers.
/// </summary>
public class Maya1 : INeuralCodec
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly SNAC _decoder;
    private readonly Maya1Config _config;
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

            _model = new Model(modelPath);
            _tokenizer = new Tokenizer(_model);
            _decoder = new SNAC(snacDecoderPath, useGpu: useGpu);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load Maya1 model: {ex.Message}", ex, "Maya1", modelPath);
        }
    }

    #region Prompt Building - Optimized

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public string FormatPrompt(string text, string description)
    {
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (string.IsNullOrEmpty(description))
            throw new ArgumentException("Description cannot be null or empty", nameof(description));

        return $"<description=\"{description}\"> {text}";
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int[] BuildPromptTokens(ReadOnlySpan<char> text, ReadOnlySpan<char> description)
    {
        if (text.IsEmpty)
            throw new ArgumentException("Text cannot be empty", nameof(text));

        if (description.IsEmpty)
            throw new ArgumentException("Description cannot be empty", nameof(description));

        // Use string interpolation with spans - more efficient than ToString()
        string formattedText = $"<description=\"{description.ToString()}\"> {text.ToString()}";
        return BuildPromptTokensCore(formattedText);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int[] BuildPromptTokens(string text, string description)
    {
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (string.IsNullOrEmpty(description))
            throw new ArgumentException("Description cannot be null or empty", nameof(description));

        return BuildPromptTokens(text.AsSpan(), description.AsSpan());
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int[] BuildPromptTokensCore(string formattedText)
    {
        var textTokenSequences = _tokenizer.Encode(formattedText);

        int textTokenCount = 0;
        if (textTokenSequences.NumSequences > 0)
        {
            textTokenCount = textTokenSequences[0].Length;
        }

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

    #region Token Generation - Optimized

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public ReadOnlyMemory<long> GenerateTokens(ReadOnlySpan<char> text, Maya1Config.GenerationOptions? options = null)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        var promptTokens = BuildPromptTokens(text, options.Description.AsSpan());

        if (options.Verbose)
        {
            Console.WriteLine($"Prompt length: {promptTokens.Length} tokens");
        }

        return GenerateTokensCore(promptTokens, options);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlyMemory<long> GenerateTokens(string text, Maya1Config.GenerationOptions? options = null)
    {
        return GenerateTokens(text.AsSpan(), options);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private ReadOnlyMemory<long> GenerateTokensCore(int[] promptTokens, Maya1Config.GenerationOptions options)
    {
        using var generatorParams = new GeneratorParams(_model);

        // Critical optimization: Set these in optimal order
        generatorParams.SetSearchOption("max_length", options.MaxLength);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

        using var generator = new Generator(_model, generatorParams);
        generator.AppendTokens(promptTokens);

        var tokenBuffer = ArrayPool<long>.Shared.Rent(options.MaxLength);
        int tokenCount = 0;

        // Pre-allocate repetition window
        Span<long> recentWindow = stackalloc long[14];
        int windowIndex = 0;
        bool windowFull = false;

        try
        {
            while (!generator.IsDone())
            {
                generator.GenerateNextToken();

                if (generator.IsDone())
                    break;

                var generatedSequence = generator.GetSequence(0);
                if (generatedSequence.Length == 0)
                    continue;

                long lastToken = generatedSequence[^1];

                if (tokenCount >= tokenBuffer.Length)
                    break;

                tokenBuffer[tokenCount++] = lastToken;

                // Optimized repetition detection
                if (options.DetectRepetitionLoops && tokenCount >= 14)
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
                                Console.WriteLine($"Detected repetition loop at token {tokenCount}, stopping generation");
                            break;
                        }
                    }
                }

                if (tokenCount >= options.MaxLength)
                    break;
            }

            var result = new long[tokenCount];
            new ReadOnlySpan<long>(tokenBuffer, 0, tokenCount).CopyTo(result);
            return result;
        }
        finally
        {
            ArrayPool<long>.Shared.Return(tokenBuffer);
        }
    }

    #endregion

    #region Pooled Token Generation

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public IMemoryOwner<long> GenerateTokensPooled(ReadOnlySpan<char> text, Maya1Config.GenerationOptions? options = null)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        var promptTokens = BuildPromptTokens(text, options.Description.AsSpan());

        if (options.Verbose)
        {
            Console.WriteLine($"Prompt length: {promptTokens.Length} tokens");
        }

        return GenerateTokensPooledCore(promptTokens, options);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IMemoryOwner<long> GenerateTokensPooled(string text, Maya1Config.GenerationOptions? options = null)
    {
        return GenerateTokensPooled(text.AsSpan(), options);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private IMemoryOwner<long> GenerateTokensPooledCore(int[] promptTokens, Maya1Config.GenerationOptions options)
    {
        using var generatorParams = new GeneratorParams(_model);
        generatorParams.SetSearchOption("max_length", options.MaxLength);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

        using var generator = new Generator(_model, generatorParams);
        generator.AppendTokens(promptTokens);

        var tokenBuffer = ArrayPool<long>.Shared.Rent(options.MaxLength);
        int tokenCount = 0;

        Span<long> recentWindow = stackalloc long[14];
        int windowIndex = 0;
        bool windowFull = false;

        try
        {
            while (true)
            {
                generator.GenerateNextToken();

                if (generator.IsDone())
                    break;

                var generatedSequence = generator.GetSequence(0);
                if (generatedSequence.Length == 0)
                    continue;

                long lastToken = generatedSequence[^1];

                if (tokenCount >= tokenBuffer.Length)
                    break;

                tokenBuffer[tokenCount++] = lastToken;

                if (options.DetectRepetitionLoops && tokenCount >= 14)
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
                                Console.WriteLine($"Detected repetition loop at token {tokenCount}, stopping generation");
                            break;
                        }
                    }
                }

                if (tokenCount >= options.MaxLength)
                    break;
            }

            return new PooledMemoryOwner(tokenBuffer, tokenCount);
        }
        catch
        {
            ArrayPool<long>.Shared.Return(tokenBuffer);
            throw;
        }
    }

    private sealed class PooledMemoryOwner : IMemoryOwner<long>
    {
        private long[]? _array;
        private readonly int _length;

        public PooledMemoryOwner(long[] array, int length)
        {
            _array = array;
            _length = length;
        }

        public Memory<long> Memory
        {
            get
            {
                var array = _array;
                if (array == null)
                    throw new ObjectDisposedException(nameof(PooledMemoryOwner));
                return new Memory<long>(array, 0, _length);
            }
        }

        public void Dispose()
        {
            var array = _array;
            if (array != null)
            {
                _array = null;
                ArrayPool<long>.Shared.Return(array);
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

        var promptTokens = BuildPromptTokens(text.AsSpan(), options.Description.AsSpan());

        if (options.Verbose)
        {
            Console.WriteLine($"Prompt length: {promptTokens.Length} tokens");
        }

        using var generatorParams = new GeneratorParams(_model);
        generatorParams.SetSearchOption("max_length", options.MaxLength);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

        using var generator = new Generator(_model, generatorParams);
        generator.AppendTokens(promptTokens);

        var recentWindow = new long[14];
        int windowIndex = 0;
        bool windowFull = false;
        int tokenCount = 0;

        while (!generator.IsDone() && !cancellationToken.IsCancellationRequested)
        {
            await Task.Run(() => generator.GenerateNextToken(), cancellationToken);

            if (generator.IsDone())
                break;

            var lastToken = await Task.Run(() =>
            {
                var sequence = generator.GetSequence(0);
                return sequence.Length > 0 ? sequence[^1] : (long?)null;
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

            if (tokenCount >= options.MaxLength)
                yield break;
        }
    }

    #endregion

    #region Audio Token Extraction

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlyMemory<long> ExtractAudioTokens(ReadOnlyMemory<long> allTokens)
    {
        return ExtractAudioTokens(allTokens.Span);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public ReadOnlyMemory<long> ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        var audioTokens = Maya1TokenConverter.ExtractAudioTokens(allTokens, Maya1Config.SpecialTokens.CodeEnd);
        return audioTokens;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] ExtractAudioTokens(IMemoryOwner<long> allTokens)
    {
        return Maya1TokenConverter.ExtractAudioTokens(allTokens.Memory.Span, Maya1Config.SpecialTokens.CodeEnd);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(long[] allTokens)
    {
        return Maya1TokenConverter.ExtractAudioTokens(allTokens.AsSpan(), Maya1Config.SpecialTokens.CodeEnd);
    }

    #endregion

    #region Speech Generation

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(ReadOnlySpan<char> text, Maya1Config.GenerationOptions? options = null)
    {
        using var owner = GenerateSpeechPooled(text, options);
        return owner.Memory.ToArray();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] GenerateSpeech(string text, Maya1Config.GenerationOptions? options = null)
    {
        return GenerateSpeech(text.AsSpan(), options);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public IMemoryOwner<float> GenerateSpeechPooled(ReadOnlySpan<char> text, Maya1Config.GenerationOptions? options = null)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        try
        {
            // Generate tokens
            var allTokens = GenerateTokens(text, options);

            if (options.Verbose)
            {
                Console.WriteLine($"Generated {allTokens.Length} total tokens");
            }

            // Extract and convert audio tokens
            var audioTokensMemory = ExtractAudioTokens(allTokens.Span);
            var audioTokens = audioTokensMemory.ToArray();

            if (options.Verbose)
            {
                Console.WriteLine($"Extracted {audioTokens.Length} audio tokens");
            }

            if (audioTokens.Length == 0)
            {
                Console.WriteLine("Warning: No audio tokens generated");
                return new EmptyMemoryOwner();
            }

            // Convert to SNAC codes
            var snacCodes = Maya1TokenConverter.ConvertTokensToSnacCodes(audioTokens.AsSpan(), Maya1Config.SpecialTokens.CodeEnd, options.Verbose);

            // Decode audio
            var audio = _decoder.Decode(snacCodes);

            // Trim warmup
            const int warmupSamples = 2048;
            if (audio.Length > warmupSamples)
            {
                var trimmedLength = audio.Length - warmupSamples;
                var trimmedAudio = ArrayPool<float>.Shared.Rent(trimmedLength);
                audio.AsSpan(warmupSamples).CopyTo(trimmedAudio);

                if (options.Verbose)
                {
                    double duration = trimmedLength / (double)_config.SampleRate;
                    Console.WriteLine($"Generated {trimmedLength} samples ({duration:F2}s at {_config.SampleRate}Hz)");
                }

                return new PooledFloatMemoryOwner(trimmedAudio, trimmedLength);
            }
            else
            {
                var buffer = ArrayPool<float>.Shared.Rent(audio.Length);
                audio.AsSpan().CopyTo(buffer);
                return new PooledFloatMemoryOwner(buffer, audio.Length);
            }
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException(
                $"Failed to generate speech: {ex.Message}",
                "Maya1",
                CodecOperation.Decoding,
                text.ToString(),
                ex
            );
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IMemoryOwner<float> GenerateSpeechPooled(string text, Maya1Config.GenerationOptions? options = null)
    {
        return GenerateSpeechPooled(text.AsSpan(), options);
    }

    private sealed class PooledFloatMemoryOwner : IMemoryOwner<float>
    {
        private float[]? _array;
        private readonly int _length;

        public PooledFloatMemoryOwner(float[] array, int length)
        {
            _array = array;
            _length = length;
        }

        public Memory<float> Memory
        {
            get
            {
                var array = _array;
                if (array == null)
                    throw new ObjectDisposedException(nameof(PooledFloatMemoryOwner));
                return new Memory<float>(array, 0, _length);
            }
        }

        public void Dispose()
        {
            var array = _array;
            if (array != null)
            {
                _array = null;
                ArrayPool<float>.Shared.Return(array);
            }
        }
    }

    private sealed class EmptyMemoryOwner : IMemoryOwner<float>
    {
        public Memory<float> Memory => Memory<float>.Empty;
        public void Dispose() { }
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

    #endregion

    #region IDisposable

    protected void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            _decoder?.Dispose();
            _model?.Dispose();
            _tokenizer?.Dispose();
            _disposed = true;
        }
    }

    public void LoadWeights(string path)
    {
        throw new NotImplementedException("Maya1 uses ONNX Runtime GenAI models which are loaded in the constructor");
    }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion
}