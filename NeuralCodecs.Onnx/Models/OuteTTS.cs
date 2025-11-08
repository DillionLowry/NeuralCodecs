using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntimeGenAI;
using NAudio.Wave;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Onnx.Modules.OuteTTS;
using NeuralCodecs.Onnx.Utils;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using static NeuralCodecs.Onnx.Config.OuteTTSConfig;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// OuteTTS (Oute Text-to-Speech) implementation.
/// A Llama-backboned text-to-speech model that uses DAC (Descript Audio Codec) for audio generation.
/// Based on OuteAI/Llama-OuteTTS-1.0-1B with DAC speech encoding.
/// </summary>
public class OuteTTS : INeuralCodec
{
    private readonly Model _model;
    private readonly Microsoft.ML.OnnxRuntimeGenAI.Tokenizer _tokenizer;
    private readonly DAC _dacDecoder;
    private readonly DAC? _dacEncoder;
    private readonly OuteTTSConfig _config;
    private readonly bool _hasEncoder;
    private bool _disposed = false;

    public IModelConfig Config => _config;

    /// <summary>
    /// Initializes the OuteTTS model with decoder only (for generation without voice cloning).
    /// </summary>
    /// <param name="modelPath">Path to the OuteTTS ONNX model directory</param>
    /// <param name="dacDecoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    public OuteTTS(string modelPath, string dacDecoderPath, bool useGpu = true)
        : this(modelPath, null, dacDecoderPath, useGpu)
    {
    }

    /// <summary>
    /// Initializes the OuteTTS model with encoder and decoder (for voice cloning).
    /// </summary>
    /// <param name="modelPath">Path to the OuteTTS ONNX model directory</param>
    /// <param name="dacEncoderPath">Path to the DAC encoder ONNX model (optional, for voice cloning)</param>
    /// <param name="dacDecoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    public OuteTTS(string modelPath, string? dacEncoderPath, string dacDecoderPath, bool useGpu = true)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (string.IsNullOrEmpty(dacDecoderPath))
            throw new ArgumentNullException(nameof(dacDecoderPath));

        if (!Directory.Exists(modelPath))
            throw new LoadException($"Model directory not found: {modelPath}", "OuteTTS", modelPath);

        if (!File.Exists(dacDecoderPath))
            throw new LoadException($"DAC decoder not found: {dacDecoderPath}", "OuteTTS-DAC", dacDecoderPath);

        _config = new OuteTTSConfig { ModelPath = modelPath };
        _hasEncoder = !string.IsNullOrEmpty(dacEncoderPath);

        try  
        {
            Console.WriteLine($"Loading OuteTTS model from: {modelPath}");
            _model = new Model(modelPath);
            _tokenizer = new Microsoft.ML.OnnxRuntimeGenAI.Tokenizer(_model);
            Console.WriteLine("✓ OuteTTS model and tokenizer loaded");

            // Load DAC decoder
            Console.WriteLine($"Loading DAC decoder from: {dacDecoderPath}");
            _dacDecoder = new DAC(dacDecoderPath, useGpu: useGpu, config: DACConfig.DAC24kHz);
            Console.WriteLine("✓ DAC decoder loaded");

            // Load DAC encoder if provided
            if (_hasEncoder && !string.IsNullOrEmpty(dacEncoderPath))
            {
                if (!File.Exists(dacEncoderPath))
                    throw new LoadException($"DAC encoder not found: {dacEncoderPath}", "OuteTTS-DAC", dacEncoderPath);

                Console.WriteLine($"Loading DAC encoder from: {dacEncoderPath}");
                _dacEncoder = new DAC(dacEncoderPath, dacDecoderPath, useGpu: useGpu, config: DACConfig.DAC24kHz);
                Console.WriteLine("✓ DAC encoder loaded");
            }
        }
        catch (Exception ex) when (ex is not LoadException)
        {
                throw new LoadException($"Failed to load OuteTTS model: {ex.Message}", ex, "OuteTTS", modelPath);
        }
    }

    /// <summary>
    /// Formats a text prompt for OuteTTS generation.
    /// OuteTTS v1 format: <|im_start|>\n<|text_start|>{text}<|text_end|>\n<|audio_start|>\n
    /// When a speaker profile is provided, it includes speaker codes for voice cloning.
    /// </summary>
    /// <param name="text">Text to synthesize (normalized, readable text without newlines recommended)</param>
    /// <param name="language">Language code (e.g., "en", "es", "fr") - optional, model auto-detects</param>
    /// <param name="speaker">Speaker profile for voice cloning - optional</param>
    /// <returns>Formatted prompt string</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public string FormatPrompt(string text, string? language = null, SpeakerProfile? speaker = null)
    {
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        // Use the tested PromptFormatter to create the completion prompt
        return PromptFormatter.GetCompletionPrompt(text, speaker);
    }

    /// <summary>
    /// Generates audio tokens from text using the OuteTTS model.
    /// Returns a span-backed token buffer for efficient downstream processing.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="speaker">Optional speaker profile for voice cloning</param>
    /// <returns>Memory of generated tokens (includes both text and audio tokens)</returns>
    public ReadOnlyMemory<long> GenerateTokens(string text, GenerationOptions? options = null, SpeakerProfile? speaker = null)
    {
        options ??= GenerationOptions.Default;

        // Format prompt
        string prompt = FormatPrompt(text, options.Language, speaker);
#if DEBUG
        Console.WriteLine($"Formatted prompt: {prompt}");
#endif

        // Encode prompt to tokens
        var sequences = _tokenizer.Encode(prompt);
#if DEBUG
        var inputTokenCount = sequences.NumSequences > 0 ? sequences[0].Length : 0;
        Console.WriteLine($"Input token shape: ({inputTokenCount})");
#endif

        // Configure generator parameters
        using var generatorParams = new GeneratorParams(_model);
        ConfigureGeneratorParams(generatorParams, options);

        // Generate tokens with optimized collection
        using var generator = new Generator(_model, generatorParams);
        generator.AppendTokenSequences(sequences);

        return GenerateTokensOptimized(generator);
    }

    /// <summary>
    /// Configures generator parameters efficiently.
    /// Enables graph capture for CUDA performance optimization.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ConfigureGeneratorParams(GeneratorParams generatorParams, GenerationOptions options)
    {
        generatorParams.SetSearchOption("max_length", options.MaxLength);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("do_sample", options.DoSample);
        generatorParams.SetSearchOption("early_stopping", options.EarlyStopping);
        generatorParams.SetSearchOption("length_penalty", options.LengthPenalty);
        generatorParams.SetSearchOption("min_length", options.MinLength);
        generatorParams.SetSearchOption("num_beams", options.NumBeams);
        generatorParams.SetSearchOption("num_return_sequences", options.NumReturnSequences);
        generatorParams.SetSearchOption("past_present_share_buffer", options.PastPresentShareBuffer);

        // CRITICAL: Enable graph capture for significant performance improvement on CUDA
        // This captures the computation graph for optimized execution
        generatorParams.TryGraphCaptureWithMaxBatchSize(1);
    }

    /// <summary>
    /// Optimized token generation loop using ArrayPool and returning ReadOnlyMemory.
    /// Updated for ONNX GenAI v0.11.0+ with GetNextTokens() API - MAJOR PERFORMANCE IMPROVEMENT.
    /// GetNextTokens() returns only new tokens instead of entire sequence, eliminating O(n²) overhead.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private ReadOnlyMemory<long> GenerateTokensOptimized(Generator generator)
    {
        // Rent buffer from pool with initial capacity
        const int InitialCapacity = 4096;
        long[] buffer = ArrayPool<long>.Shared.Rent(InitialCapacity);
        int count = 0;
        int step = 0;

        try
        {
            // v0.11.0+ API pattern: check IsDone() INSIDE the loop
            while (true)
            {
                generator.GenerateNextToken();
                step++;

                // Check if generation is complete BEFORE retrieving tokens
                if (generator.IsDone())
                {
#if DEBUG
                    Console.WriteLine($"Generation complete at step {step}");
#endif
                    break;
                }

                // CRITICAL v0.11.0 OPTIMIZATION: GetNextTokens() returns only new tokens
                // This eliminates the need to retrieve the entire sequence every iteration
                var newTokens = generator.GetNextTokens();
                if (newTokens.Length > 0)
                {
                    long newToken = newTokens[0];

                    // Grow buffer if needed (more aggressive growth)
                    if (count >= buffer.Length)
                    {
                        GrowBuffer(ref buffer, count + 1);
                    }

                    buffer[count++] = newToken;

                    // Check for EOS token (early exit)
                    if (newToken == OuteTTSConfig.EosTokenId || 
                        newToken == OuteTTSConfig.AudioEndTokenId)
                    {
#if DEBUG
                        Console.WriteLine($"EOS token generated at step {step}");
#endif
                        break;
                    }
                }

                // Reduced frequency progress logging (only in debug builds)
#if DEBUG
                if (step % 500 == 0)
                {
                    Console.WriteLine($"Generated {step} tokens...");
                }
#endif
            }

#if DEBUG
            Console.WriteLine($"Total tokens collected: {count}");
#endif

            // Copy to final array (we need to return owned memory)
            var result = new long[count];
            Array.Copy(buffer, 0, result, 0, count);
            return result;
        }
        finally
        {
            // Return buffer to pool
            ArrayPool<long>.Shared.Return(buffer);
        }
    }

    /// <summary>
    /// Grows the token buffer aggressively to minimize reallocations.
    /// Doubles capacity or uses required size + 25% headroom, whichever is larger.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GrowBuffer(ref long[] buffer, int requiredSize)
    {
        // Grow more aggressively: use larger of (2x current, required + 25%)
        int newCapacity = Math.Max(buffer.Length * 2, requiredSize + (requiredSize / 4));
        long[] newBuffer = ArrayPool<long>.Shared.Rent(newCapacity);
        Array.Copy(buffer, 0, newBuffer, 0, Math.Min(buffer.Length, requiredSize));
        ArrayPool<long>.Shared.Return(buffer);
        buffer = newBuffer;
    }

    /// <summary>
    /// Extracts only audio tokens from a sequence of tokens.
    /// Audio tokens are those >= OuteTTSTokenConverter.AUDIO_TOKEN_OFFSET.
    /// Returns a span-backed result for efficient processing.
    /// </summary>
    /// <param name="allTokens">All generated tokens</param>
    /// <returns>Only the audio tokens</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlyMemory<long> ExtractAudioTokens(ReadOnlyMemory<long> allTokens)
    {
        return OuteTTSTokenConverter.ExtractAudioTokens(allTokens.Span);
    }

    /// <summary>
    /// Decodes tokens back to text (for debugging).
    /// Optimized version using ValueStringBuilder for reduced allocations.
    /// </summary>
    /// <param name="tokens">Tokens to decode</param>
    /// <returns>Decoded text</returns>
    public string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        if (tokens.IsEmpty)
            return string.Empty;

        using var tokenizerStream = _tokenizer.CreateStream();
        
        // Use ValueStringBuilder for efficient string building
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
    /// Validates the language code.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsValidLanguage(string language)
    {
        return Languages.All.Contains(language?.ToLower() ?? "");
    }

    /// <summary>
    /// Generates speech from text and returns audio samples.
    /// When a speaker profile is provided, the generated voice will match the speaker's characteristics.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="speaker">Optional speaker profile for voice cloning (load via LoadSpeakerProfileAsync or LoadDefaultSpeakerAsync)</param>
    /// <returns>Audio samples as float array</returns>
    public float[] GenerateSpeech(string text, GenerationOptions? options = null, SpeakerProfile? speaker = null)
    {
        options ??= GenerationOptions.Default;

        try
        {
            // Route to appropriate generation method based on generation type
            return options.GenerationType switch
            {
                GenerationType.Regular => GenerateSpeechRegular(text, options, speaker),
                GenerationType.Chunked => GenerateSpeechChunked(text, options, speaker),
                GenerationType.Batch => throw new NotSupportedException(
                    "Batch generation requires async API. Use GenerateSpeechBatchAsync instead."),
                GenerationType.GuidedWords => throw new NotImplementedException(
                    "Guided words generation not yet implemented in C#"),
                GenerationType.Stream => throw new NotImplementedException(
                    "Streaming generation not yet implemented"),
                _ => throw new ArgumentOutOfRangeException(nameof(options.GenerationType))
            };
        }
        catch (Exception ex) when (ex is not CodecException and not NotSupportedException and not NotImplementedException)
        {
            throw new CodecException(
                $"Error generating speech: {ex.Message}",
                "OuteTTS",
                CodecOperation.Encoding,
                innerException: ex);
        }
    }

    /// <summary>
    /// Regular generation for shorter texts (single pass).
    /// </summary>
    private float[] GenerateSpeechRegular(string text, GenerationOptions options, SpeakerProfile? speaker)
    {
#if DEBUG
        Console.WriteLine("Using regular generation");
#endif
        
        // Generate tokens from text
        var allTokens = GenerateTokens(text, options, speaker);

        // Extract and decode audio
        return DecodeTokensToAudio(allTokens.Span);
    }

    /// <summary>
    /// Chunked generation for longer texts (splits into manageable chunks).
    /// </summary>
    private float[] GenerateSpeechChunked(string text, GenerationOptions options, SpeakerProfile? speaker)
    {
        // Split text into chunks
        var chunks = TextChunker.ChunkText(text);
#if DEBUG
        Console.WriteLine($"Created {chunks.Length} text chunks");
#endif

        var allAudioChunks = new List<float[]>();

        for (int i = 0; i < chunks.Length; i++)
        {
#if DEBUG
            Console.WriteLine($"Processing chunk {i + 1} / {chunks.Length}");
#endif
            
            // Generate tokens for this chunk
            var tokens = GenerateTokens(chunks[i], options, speaker);
            
            // Decode to audio
            var audioChunk = DecodeTokensToAudio(tokens.Span);
            allAudioChunks.Add(audioChunk);
        }

        // Concatenate all audio chunks
        return ConcatenateAudio(allAudioChunks.ToArray());
    }

    /// <summary>
    /// Batch generation for processing multiple text chunks in parallel (async).
    /// Optimized for throughput when generating speech from long texts.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (must have GenerationType.Batch)</param>
    /// <param name="speaker">Optional speaker profile for voice cloning</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Audio samples as float array</returns>
    public async Task<float[]> GenerateSpeechBatchAsync(
        string text,
        GenerationOptions? options = null,
        SpeakerProfile? speaker = null,
        CancellationToken cancellationToken = default)
    {
        options ??= GenerationOptions.Default;
        options.GenerationType = GenerationType.Batch; // Ensure batch mode

        try
        {
            // Split text into chunks
            var textChunks = TextChunker.ChunkText(text);
#if DEBUG
            Console.WriteLine($"Total text batches created: {textChunks.Length}");
#endif

            if (textChunks.Length == 0)
                throw new ArgumentException("Text produced no valid chunks", nameof(text));

            // Create batch generator
            using var batchGenerator = new OuteTTSBatchGenerator(this, options, speaker);
            
            // Generate all chunks in parallel
            var results = await batchGenerator.GenerateBatchAsync(textChunks, cancellationToken);

#if DEBUG
            Console.WriteLine("\nBatch generation finished!");
#endif

            // Extract audio codes from all results
            var allC1 = new List<int>();
            var allC2 = new List<int>();

            foreach (var result in results.OrderBy(r => r.Id))
            {
                var (c1, c2) = result.Output;
                
                if (c1.Length == 0 || c2.Length == 0)
                {
#if DEBUG
                    Console.WriteLine($"Warning: Batch {result.Id} produced empty codebooks, skipping...");
#endif
                    continue;
                }

                allC1.AddRange(c1);
                allC2.AddRange(c2);
            }

            if (allC1.Count == 0 || allC2.Count == 0)
            {
                throw new CodecException(
                    "No valid audio codes generated from batch processing",
                    "OuteTTS",
                    CodecOperation.Encoding);
            }

#if DEBUG
            Console.WriteLine("Decoding audio from batch results");
#endif

            // Create DAC codes tensor from collected c1 and c2 values
            var dacCodes = new int[1, 2, allC1.Count];
            for (int i = 0; i < allC1.Count; i++)
            {
                dacCodes[0, 0, i] = allC1[i];
                dacCodes[0, 1, i] = allC2[i];
            }

            // Convert int array to OrtValue for DAC decoding
            var ortCodes = OuteTTSTokenConverter.ConvertIntArrayToDacCodes(dacCodes);

            // Decode audio
            var audioSamples = _dacDecoder.DecodeAudioWithBinding(ortCodes);
#if DEBUG
            Console.WriteLine($"Generated audio duration: {audioSamples.Length / (float)_config.SampleRate:F2}s");
#endif

            return audioSamples;
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException(
                $"Error in batch speech generation: {ex.Message}",
                "OuteTTS",
                CodecOperation.Encoding,
                innerException: ex);
        }
    }

    /// <summary>
    /// Extracts DAC codebook values (c1 and c2) from generated text.
    /// Text format: &lt;|c1_123|&gt; &lt;|c2_456|&gt; ...
    /// </summary>
    private (int[] c1, int[] c2) ExtractCodebooksFromText(string text)
    {
        var c1List = new List<int>();
        var c2List = new List<int>();

        // Extract c1 values
        var c1Matches = Regex.Matches(text, @"<\|c1_(\d+)\|>");
        foreach (Match match in c1Matches)
        {
            if (int.TryParse(match.Groups[1].Value, out int value))
                c1List.Add(value);
        }

        // Extract c2 values
        var c2Matches = Regex.Matches(text, @"<\|c2_(\d+)\|>");
        foreach (Match match in c2Matches)
        {
            if (int.TryParse(match.Groups[1].Value, out int value))
                c2List.Add(value);
        }

        // Ensure equal length
        int minLength = Math.Min(c1List.Count, c2List.Count);
        return (c1List.Take(minLength).ToArray(), c2List.Take(minLength).ToArray());
    }

    /// <summary>
    /// Decodes tokens to audio samples.
    /// Optimized to convert tokens directly to DAC codes without intermediate extraction.
    /// </summary>
    private float[] DecodeTokensToAudio(ReadOnlySpan<long> allTokens)
    {   
        // Convert tokens directly to DAC codes (handles filtering internally)
        var dacCodes = OuteTTSTokenConverter.ConvertTokensToDacCodes(allTokens);

        if (dacCodes == null || dacCodes.Count == 0)
        {
            throw new CodecException(
                "No audio tokens were generated",
                "OuteTTS",
                CodecOperation.Encoding);
        }

        // Decode DAC codes to audio
        return _dacDecoder.DecodeAudioWithBinding(dacCodes);
    }    /// <summary>
    /// Concatenates multiple audio arrays into a single array.
    /// </summary>
    private float[] ConcatenateAudio(float[][] audioChunks)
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

    /// <summary>
    /// Internal batch generator for OuteTTS.
    /// Simulates async batch processing similar to EXL2Async, VLLM, and LlamaCPP async server.
    /// Returns DAC codes directly instead of text, since we're using ONNX GenAI (not a server).
    /// </summary>
    private class OuteTTSBatchGenerator : AsyncBatchGenerator<string, (int[] c1, int[] c2)>
    {
        private readonly OuteTTS _parent;
        private readonly GenerationOptions _options;
        private readonly SpeakerProfile? _speaker;

        public OuteTTSBatchGenerator(OuteTTS parent, GenerationOptions options, SpeakerProfile? speaker)
            : base(options.MaxBatchSize)
        {
            _parent = parent;
            _options = options;
            _speaker = speaker;
        }

        protected override async Task<(int[] c1, int[] c2)> GenerateSingleAsync(string textChunk, int id, CancellationToken cancellationToken)
        {
            // Run token generation on thread pool to avoid blocking
            return await Task.Run(() =>
            {
                // Generate tokens for this chunk
                var tokens = _parent.GenerateTokens(textChunk, _options, _speaker);
                
                // Extract only audio tokens
                var audioTokens = _parent.ExtractAudioTokens(tokens);
                
                if (audioTokens.Length == 0)
                {
#if DEBUG
                    Console.WriteLine($"Warning: Batch {id} generated no audio tokens");
#endif
                    return (Array.Empty<int>(), Array.Empty<int>());
                }
                
                // Convert audio tokens directly to DAC codes
                var dacCodes = OuteTTSTokenConverter.ConvertTokensToDacCodes(audioTokens.Span);
                
                // Extract c1 and c2 arrays from OrtValue
                var (c1, c2) = ExtractCodesFromOrtValue(dacCodes);
                
#if DEBUG
                Console.WriteLine($"Batch {id} extracted {c1.Length} DAC code pairs");
#endif
                
                return (c1, c2);
            }, cancellationToken);
        }
        
        /// <summary>
        /// Extracts c1 and c2 integer arrays from OrtValue DAC codes.
        /// </summary>
        private static (int[] c1, int[] c2) ExtractCodesFromOrtValue(IReadOnlyCollection<OrtValue> dacCodes)
        {
            if (dacCodes == null || dacCodes.Count == 0)
                return (Array.Empty<int>(), Array.Empty<int>());
            
            var ortValue = dacCodes.First();
            var tensorData = ortValue.GetTensorDataAsSpan<long>();
            var shape = ortValue.GetTensorTypeAndShape().Shape;
            
            // Shape should be [batch=1, num_codebooks=2, time_steps]
            if (shape.Length != 3 || shape[0] != 1 || shape[1] != 2)
                throw new InvalidOperationException($"Unexpected DAC codes shape: [{string.Join(", ", shape)}]");
            
            int timeSteps = (int)shape[2];
            var c1 = new int[timeSteps];
            var c2 = new int[timeSteps];
            
            // Extract c1 and c2 from tensor
            for (int t = 0; t < timeSteps; t++)
            {
                c1[t] = (int)tensorData[t];                    // c1 is first codebook
                c2[t] = (int)tensorData[timeSteps + t];        // c2 is second codebook
            }
            
            return (c1, c2);
        }
    }

    /// <summary>
    /// Creates a speaker profile from reference audio for voice cloning.
    /// </summary>
    /// <param name="referenceAudioPath">Path to reference audio (minimum 10 seconds recommended)</param>
    /// <returns>Speaker profile identifier</returns>
    public async Task<string> CreateSpeakerProfileAsync(string referenceAudioPath)
    {
        throw new NotImplementedException("Speaker profile creation not implemented yet");
    }

    /// <summary>
    /// Extracts c1 and c2 codebook values from DAC codes tensor.
    /// </summary>
    private (int[] c1, int[] c2) ExtractDacCodebooks(OrtValue dacCodes)
    {
        throw new NotImplementedException("DAC codebook extraction not implemented yet");
    }

    /// <summary>
    /// Loads reference audio for speaker profiling.
    /// </summary>
    private async Task<float[]> LoadReferenceAudioAsync(string audioPath)
    {
        throw new NotImplementedException("Reference audio loading not implemented yet");
    }

    /// <summary>
    /// Splits text into sentences for long-form processing.
    /// OuteTTS can handle up to 8192 tokens (~42 seconds of audio).
    /// Optimized version using spans and minimal allocations.
    /// </summary>
    private ReadOnlySpan<string> SplitIntoSentences(string text)
    {
        if (string.IsNullOrEmpty(text))
            return ReadOnlySpan<string>.Empty;

        // Use stack allocation for separators
        ReadOnlySpan<char> separatorChars = stackalloc char[] { '.', '!', '?', '\n', '。', '！', '？' };
        
        var parts = text.Split(new string[] { ". ", "! ", "? ", "\n", "。", "！", "？" }, 
            StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

        return parts.AsSpan();
    }

    /// <summary>
    /// Gets the available languages for speech synthesis.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string[] GetAvailableLanguages() => Languages.All;

    ///// <summary>
    ///// Gets the available default speakers.
    ///// </summary>
    //[MethodImpl(MethodImplOptions.AggressiveInlining)]
    //public static string[] GetAvailableSpeakers() => Speakers.Default;

    /// <summary>
    /// Gets token statistics for debugging.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (int totalTokens, int audioTokens, int timeSteps) GetTokenStats(ReadOnlySpan<long> tokens)
    {
        return OuteTTSTokenConverter.GetTokenStats(tokens);
    }

    /// <summary>
    /// Gets information about the DAC configuration.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static (int numCodebooks, int codebookSize, int c1Start, int c2Start) GetDacInfo()
    {
        return OuteTTSTokenConverter.GetDacInfo();
    }

    /// <summary>
    /// Loads a speaker profile from a JSON file.
    /// </summary>
    /// <param name="profilePath">Path to the speaker profile JSON file</param>
    /// <returns>Loaded speaker profile</returns>
    public static async Task<SpeakerProfile> LoadSpeakerProfileAsync(string profilePath)
    {
        if (!File.Exists(profilePath))
            throw new FileNotFoundException($"Speaker profile not found: {profilePath}");

        return await SpeakerProfile.LoadFromFileAsync(profilePath);
    }

    /// <summary>
    /// Loads a default speaker profile by name.
    /// Checks in model directory under speakers/ subdirectory.
    /// </summary>
    /// <param name="modelPath">Path to the OuteTTS model directory</param>
    /// <param name="speakerName">Name of the default speaker (e.g., "male_1", "female_1")</param>
    /// <returns>Loaded speaker profile</returns>
    //public static async Task<SpeakerProfile> LoadDefaultSpeakerAsync(string modelPath, string speakerName)
    //{
    //    var speakersDir = Path.Combine(modelPath, "speakers");
    //    var profilePath = Path.Combine(speakersDir, $"{speakerName}.json");

    //    if (!File.Exists(profilePath))
    //    {
    //        throw new FileNotFoundException(
    //            $"Default speaker '{speakerName}' not found. Available speakers: {string.Join(", ", Speakers.Default)}",
    //            profilePath);
    //    }

    //    return await LoadSpeakerProfileAsync(profilePath);
    //}

    protected void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            _model?.Dispose();
            _tokenizer?.Dispose();
            _dacDecoder?.Dispose();
            _dacEncoder?.Dispose();

            _disposed = true;
        }
    }

    public void LoadWeights(string path)
    {
        throw new NotImplementedException("OuteTTS model loading is handled during initialization");
    }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }
}

/// <summary>
/// ValueStringBuilder for efficient string building with minimal allocations.
/// Uses stack-allocated buffer when possible, falls back to ArrayPool for larger strings.
/// </summary>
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

        value.CopyTo(_chars.Slice(_pos));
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
        _chars.Slice(0, _pos).CopyTo(poolArray);

        char[]? toReturn = _arrayToReturnToPool;
        _chars = _arrayToReturnToPool = poolArray;

        if (toReturn != null)
        {
            ArrayPool<char>.Shared.Return(toReturn);
        }
    }

    public override string ToString()
    {
        return _chars.Slice(0, _pos).ToString();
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