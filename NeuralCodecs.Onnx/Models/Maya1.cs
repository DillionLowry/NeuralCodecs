using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Maya1;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Maya1 Text-to-Speech model using ONNX Runtime GenAI.
/// Maya1 is a TTS model that generates SNAC audio codec tokens from text prompts.
/// Supports voice description-based synthesis for flexible voice control.
/// </summary>
public class Maya1 : INeuralCodec
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly SNAC _decoder;
    private readonly Maya1Config _config;
    private bool _disposed = false;

    public IModelConfig Config => _config;

    /// <summary>
    /// Initializes the Maya1 TTS model.
    /// </summary>
    /// <param name="modelPath">Path to the Maya1 ONNX Runtime GenAI model directory</param>
    /// <param name="snacDecoderPath">Path to the SNAC decoder ONNX model file (e.g., path/to/decoder_model.onnx)</param>
    /// <param name="useGpu">Whether to use GPU acceleration for SNAC decoder</param>
    public Maya1(string modelPath, string snacDecoderPath, bool useGpu = true)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!Directory.Exists(modelPath))
            throw new LoadException($"Model directory not found: {modelPath}", "Maya1", modelPath);

        _config = new Maya1Config { ModelPath = modelPath };

        try
        {
            _model = new Model(modelPath);
            _tokenizer = new Tokenizer(_model);

            // Initialize SNAC decoder (decoder-only mode)
            _decoder = new SNAC(snacDecoderPath, useGpu: useGpu);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load Maya1 model: {ex.Message}", ex, "Maya1", modelPath);
        }
    }

    /// <summary>
    /// Builds prompt token sequence for Maya1.
    /// 
    /// The prompt format is critical - it must match the training format exactly:
    /// BOS + SOH + BOS + &lt;description="..."&gt; text + EOT + EOH + SOA + SOS
    /// 
    /// We build this using token IDs directly (not string concatenation) to avoid
    /// tokenization mismatches between different tokenizer implementations.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="description">Voice description (e.g., "Young female voice with friendly tone")</param>
    /// <returns>Array of token IDs for the complete prompt</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int[] BuildPromptTokens(ReadOnlySpan<char> text, ReadOnlySpan<char> description)
    {
        if (text.IsEmpty)
            throw new ArgumentException("Text cannot be empty", nameof(text));

        if (description.IsEmpty)
            throw new ArgumentException("Description cannot be empty", nameof(description));

        // Format the text content - need to create string for tokenizer API
        string formattedText = $"<description=\"{description.ToString()}\"> {text.ToString()}";
        
        return BuildPromptTokensCore(formattedText);
    }

    /// <summary>
    /// Builds prompt token sequence for Maya1 (string overload).
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="description">Voice description</param>
    /// <returns>Array of token IDs for the complete prompt</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int[] BuildPromptTokens(string text, string description)
    {
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (string.IsNullOrEmpty(description))
            throw new ArgumentException("Description cannot be null or empty", nameof(description));

        return BuildPromptTokens(text.AsSpan(), description.AsSpan());
    }

    /// <summary>
    /// Core implementation of prompt token building.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int[] BuildPromptTokensCore(string formattedText)
    {
        // Encode the text portion
        var textTokenSequences = _tokenizer.Encode(formattedText);
        
        // Get text token count
        int textTokenCount = 0;
        if (textTokenSequences.NumSequences > 0)
        {
            textTokenCount = textTokenSequences[0].Length;
        }

        // Pre-calculate total size: 3 prefix tokens + text tokens + 4 suffix tokens
        const int prefixCount = 3;
        const int suffixCount = 4;
        int totalTokens = prefixCount + textTokenCount + suffixCount;
        
        // Allocate result array once with exact size
        var promptTokens = new int[totalTokens];
        int writeIndex = 0;

        // Write prefix special tokens
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.BOS;  // Beginning of sequence (128000)
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.SOH;  // Start of header (128259)
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.BOS;  // BOS again (Maya1 format)

        // Copy encoded text tokens directly
        if (textTokenCount > 0)
        {
            var sequence = textTokenSequences[0];
            for (int i = 0; i < textTokenCount; i++)
            {
                promptTokens[writeIndex++] = sequence[i];
            }
        }

        // Write suffix special tokens
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.TextEOT;   // End of text (128009)
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.EOH;       // End of header (128260)
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.SOA;       // Start of audio (128261)
        promptTokens[writeIndex++] = Maya1Config.SpecialTokens.CodeStart; // Start of SNAC codes (128257)

        return promptTokens;
    }

    /// <summary>
    /// Generates audio tokens from text using the Maya1 TTS model.
    /// Returns IMemoryOwner for zero-copy performance - caller must dispose.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>IMemoryOwner containing generated tokens - caller must dispose</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    [SkipLocalsInit]
    public IMemoryOwner<long> GenerateTokensPooled(ReadOnlySpan<char> text, Maya1Config.GenerationOptions? options = null)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        // Build prompt tokens
        var promptTokens = BuildPromptTokens(text, options.Description.AsSpan());
        
        if (options.Verbose)
        {
            Console.WriteLine($"Prompt length: {promptTokens.Length} tokens");
        }

        return GenerateTokensCore(promptTokens, options);
    }

    /// <summary>
    /// Generates audio tokens from text using the Maya1 TTS model.
    /// Returns IMemoryOwner for zero-copy performance - caller must dispose.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>IMemoryOwner containing generated tokens - caller must dispose</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IMemoryOwner<long> GenerateTokensPooled(string text, Maya1Config.GenerationOptions? options = null)
    {
        return GenerateTokensPooled(text.AsSpan(), options);
    }

    /// <summary>
    /// Generates audio tokens from text using the Maya1 TTS model.
    /// Convenience method that returns array (uses internal pooling but copies at end).
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Array of generated tokens (includes both text and audio tokens)</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] GenerateTokens(ReadOnlySpan<char> text, Maya1Config.GenerationOptions? options = null)
    {
        using var owner = GenerateTokensPooled(text, options);
        return owner.Memory.ToArray();
    }

    /// <summary>
    /// Generates audio tokens from text using the Maya1 TTS model.
    /// Convenience method that returns array (uses internal pooling but copies at end).
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Array of generated tokens (includes both text and audio tokens)</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] GenerateTokens(string text, Maya1Config.GenerationOptions? options = null)
    {
        return GenerateTokens(text.AsSpan(), options);
    }

    /// <summary>
    /// Core token generation implementation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    [SkipLocalsInit]
    private IMemoryOwner<long> GenerateTokensCore(int[] promptTokens, Maya1Config.GenerationOptions options)
    {
        // Configure generator parameters (ONLY the parameters Python sets)
        // Note: We deliberately don't set min_length, do_sample, early_stopping, length_penalty,
        // num_beams, num_return_sequences, or past_present_share_buffer to match Python's behavior
        using var generatorParams = new GeneratorParams(_model);
        generatorParams.SetSearchOption("max_length", options.MaxLength);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

        // Generate tokens
        using var generator = new Generator(_model, generatorParams);
        
        // Append prompt tokens directly as array
        generator.AppendTokens(promptTokens);

        // Rent buffer from ArrayPool for token collection (estimate max size)
        var tokenBuffer = ArrayPool<long>.Shared.Rent(options.MaxLength);
        int tokenCount = 0;

        // Use stackalloc for repetition detection window (14 tokens = 112 bytes)
        Span<long> recentWindow = stackalloc long[14];
        int windowIndex = 0;
        bool windowFull = false;

        try
        {
            while (!generator.IsDone())
            {
                generator.GenerateNextToken();

                if (!generator.IsDone())
                {
                    var generatedSequence = generator.GetSequence(0);
                    if (generatedSequence.Length > 0)
                    {
                        long lastToken = generatedSequence[^1];
                        
                        // Bounds check
                        if (tokenCount >= tokenBuffer.Length)
                        {
                            // Shouldn't happen with max_length, but safety check
                            break;
                        }
                        
                        tokenBuffer[tokenCount++] = lastToken;

                        // Repetition loop detection (optional) - using circular buffer in stackalloc span
                        if (options.DetectRepetitionLoops && tokenCount >= 14)
                        {
                            recentWindow[windowIndex] = lastToken;
                            windowIndex = (windowIndex + 1) % 14;
                            
                            if (!windowFull && windowIndex == 0)
                                windowFull = true;

                            // Check if last 7 tokens match previous 7 tokens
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
                                    break;
                                }
                            }
                        }
                    }
                }

                // Safety limit
                if (tokenCount >= options.MaxLength)
                {
                    break;
                }
            }

            // Return IMemoryOwner wrapping the pooled buffer with exact length
            return new PooledMemoryOwner(tokenBuffer, tokenCount);
        }
        catch
        {
            // On exception, return buffer and rethrow
            ArrayPool<long>.Shared.Return(tokenBuffer);
            throw;
        }
    }

    /// <summary>
    /// IMemoryOwner wrapper for ArrayPool buffers.
    /// </summary>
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

    /// <summary>
    /// Generates audio tokens asynchronously, yielding each token as it's produced.
    /// Enables real-time processing and streaming scenarios.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Async enumerable of generated tokens</returns>
    public async IAsyncEnumerable<long> GenerateTokensAsync(
        string text,
        Maya1Config.GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        options ??= Maya1Config.GenerationOptions.Default;

        // Build prompt tokens
        var promptTokens = BuildPromptTokens(text.AsSpan(), options.Description.AsSpan());
        
        if (options.Verbose)
        {
            Console.WriteLine($"Prompt length: {promptTokens.Length} tokens");
        }

        // Configure generator parameters
        using var generatorParams = new GeneratorParams(_model);
        generatorParams.SetSearchOption("max_length", options.MaxLength);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

        using var generator = new Generator(_model, generatorParams);
        generator.AppendTokens(promptTokens);

        // Use array for repetition detection (can't use stackalloc in async)
        var recentWindow = new long[14];
        int windowIndex = 0;
        bool windowFull = false;
        int tokenCount = 0;

        while (!generator.IsDone() && !cancellationToken.IsCancellationRequested)
        {
            // Generate on background thread to avoid async state machine issues with GetSequence
            await Task.Run(() => generator.GenerateNextToken(), cancellationToken);

            if (!generator.IsDone())
            {
                // Get sequence on background thread
                var lastToken = await Task.Run(() =>
                {
                    var sequence = generator.GetSequence(0);
                    return sequence.Length > 0 ? sequence[^1] : (long?)null;
                }, cancellationToken);

                if (lastToken.HasValue)
                {
                    tokenCount++;

                    // Yield token immediately for streaming
                    yield return lastToken.Value;

                    // Repetition detection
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

            if (tokenCount >= options.MaxLength)
                yield break;
        }
    }

    /// <summary>
    /// Extracts only audio tokens from a sequence of tokens.
    /// Audio tokens are those in the range [128266, 156937].
    /// </summary>
    /// <param name="allTokens">All generated tokens</param>
    /// <returns>Only the audio tokens</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public long[] ExtractAudioTokens(long[] allTokens)
    {
        return ExtractAudioTokens(allTokens.AsSpan());
    }

    /// <summary>
    /// Extracts only audio tokens from a sequence of tokens (span-based).
    /// Audio tokens are those in the range [128266, 156937].
    /// </summary>
    /// <param name="allTokens">All generated tokens</param>
    /// <returns>Only the audio tokens</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] ExtractAudioTokens(ReadOnlySpan<long> allTokens)
    {
        return Maya1TokenConverter.ExtractAudioTokens(allTokens, Maya1Config.SpecialTokens.CodeEnd);
    }

    /// <summary>
    /// Extracts only audio tokens from a memory owner (zero-copy when possible).
    /// Audio tokens are those in the range [128266, 156937].
    /// </summary>
    /// <param name="allTokens">All generated tokens</param>
    /// <returns>Only the audio tokens</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[] ExtractAudioTokens(IMemoryOwner<long> allTokens)
    {
        return ExtractAudioTokens(allTokens.Memory.Span);
    }

    /// <summary>
    /// Generates speech from text and returns audio samples as IMemoryOwner.
    /// Zero-copy when using with pooled buffers - caller must dispose.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>IMemoryOwner containing audio samples - caller must dispose</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public IMemoryOwner<float> GenerateSpeechPooled(ReadOnlySpan<char> text, Maya1Config.GenerationOptions? options = null)
    {
        options ??= Maya1Config.GenerationOptions.Default;
        
        try
        {
            // Step 1: Generate tokens (using pooled memory)
            using var allTokensOwner = GenerateTokensPooled(text, options);
            var allTokens = allTokensOwner.Memory.Span;

            if (options.Verbose)
            {
                Console.WriteLine($"Generated {allTokens.Length} total tokens");
            }

            // Step 2: Extract audio tokens
            var audioTokens = ExtractAudioTokens(allTokens);

            if (options.Verbose)
            {
                Console.WriteLine($"Extracted {audioTokens.Length} audio tokens");
            }

            if (audioTokens.Length == 0)
            {
                Console.WriteLine("Warning: No audio tokens generated");
                return new EmptyMemoryOwner();
            }

            // Step 3: Convert tokens to SNAC codes
            var snacCodes = Maya1TokenConverter.ConvertTokensToSnacCodes(audioTokens.AsSpan(), Maya1Config.SpecialTokens.CodeEnd, options.Verbose);

            // Step 4: Decode audio (this already returns array from ONNX Runtime)
            var audio = _decoder.DecodeAudioWithBinding(snacCodes);

            // Step 5: Trim warmup samples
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
                // Audio too short, just wrap in memory owner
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

    /// <summary>
    /// Generates speech from text and returns audio samples as IMemoryOwner.
    /// Zero-copy when using with pooled buffers - caller must dispose.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>IMemoryOwner containing audio samples - caller must dispose</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IMemoryOwner<float> GenerateSpeechPooled(string text, Maya1Config.GenerationOptions? options = null)
    {
        return GenerateSpeechPooled(text.AsSpan(), options);
    }

    /// <summary>
    /// Generates speech from text and returns audio samples.
    /// Convenience method that copies to array (uses internal pooling).
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Audio samples as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(ReadOnlySpan<char> text, Maya1Config.GenerationOptions? options = null)
    {
        using var owner = GenerateSpeechPooled(text, options);
        return owner.Memory.ToArray();
    }

    /// <summary>
    /// Generates speech from text and returns audio samples.
    /// Convenience method that copies to array (uses internal pooling).
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Audio samples as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] GenerateSpeech(string text, Maya1Config.GenerationOptions? options = null)
    {
        return GenerateSpeech(text.AsSpan(), options);
    }

    /// <summary>
    /// IMemoryOwner wrapper for float ArrayPool buffers.
    /// </summary>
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

    /// <summary>
    /// Empty memory owner for zero-length results.
    /// </summary>
    private sealed class EmptyMemoryOwner : IMemoryOwner<float>
    {
        public Memory<float> Memory => Memory<float>.Empty;
        public void Dispose() { }
    }

    /// <summary>
    /// Original GenerateSpeech implementation (kept for compatibility during migration).
    /// </summary>
    [Obsolete("Use GenerateSpeech(ReadOnlySpan<char>) or GenerateSpeechPooled for better performance")]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private float[] GenerateSpeechLegacy(string text, Maya1Config.GenerationOptions? options = null)
    {
        // Redirect to new implementation
        return GenerateSpeech(text.AsSpan(), options);
    }

    /// <summary>
    /// Gets available voice description examples.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string[] GetVoiceDescriptions() => Maya1Config.VoiceDescriptions.All;

    /// <summary>
    /// Validates a voice description (always returns true for Maya1 as any description is valid).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsValidDescription(string description)
    {
        return !string.IsNullOrWhiteSpace(description);
    }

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
}
