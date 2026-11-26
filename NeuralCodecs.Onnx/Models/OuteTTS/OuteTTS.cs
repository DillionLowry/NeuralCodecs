using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using NeuralCodecs.Onnx.Utils;
using System.Buffers;
using System.Runtime.CompilerServices;
using static NeuralCodecs.Onnx.Config.OuteTTSConfig;

namespace NeuralCodecs.Onnx.Models.OuteTTS;

/// <summary>
/// OuteTTS (Oute Text-to-Speech) implementation. A Llama-backboned text-to-speech model that uses
/// DAC (Descript Audio Codec) for audio generation. Based on OuteAI/Llama-OuteTTS-1.0-1B with DAC
/// speech encoding. Supports voice cloning via speaker profiles.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public class OuteTTS : ITextToSpeech<OuteTTSConfig.GenerationOptions>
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
    /// Sample rate of the generated audio.
    /// </summary>
    public int SampleRate => _config.SampleRate;

    /// <summary>
    /// Initializes the OuteTTS model with decoder only (for generation without voice cloning).
    /// </summary>
    /// <param name="modelPath">Path to the OuteTTS ONNX model directory</param>
    /// <param name="dacDecoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public OuteTTS(string modelPath, string dacDecoderPath, OnnxRuntimeOptions? runtimeOptions = null)
        : this(modelPath, null, dacDecoderPath, runtimeOptions)
    {
    }

    /// <summary>
    /// Initializes the OuteTTS model with encoder and decoder (for voice cloning).
    /// </summary>
    /// <param name="modelPath">Path to the OuteTTS ONNX model directory</param>
    /// <param name="dacEncoderPath">Path to the DAC encoder ONNX model (optional, for voice cloning)</param>
    /// <param name="dacDecoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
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

        _config = new OuteTTSConfig { ModelPath = modelPath };
        _hasEncoder = !string.IsNullOrEmpty(dacEncoderPath);

        try
        {
            _model = global::NeuralCodecs.Onnx.Runtime.GenAiModelLoader.Load(modelPath, runtimeOptions, DeviceConfiguration.CUDA());
            _tokenizer = new Microsoft.ML.OnnxRuntimeGenAI.Tokenizer(_model);

            _dacDecoder = new DAC(dacDecoderPath, config: DACConfig.DAC24kHz, runtimeOptions: OnnxRuntimeOptions.Resolve(runtimeOptions, OnnxRuntimeOptions.Cuda()));

            if (_hasEncoder && !string.IsNullOrEmpty(dacEncoderPath))
            {
                if (!File.Exists(dacEncoderPath))
                    throw new LoadException($"DAC encoder not found: {dacEncoderPath}", "OuteTTS-DAC", dacEncoderPath);

                _dacEncoder = new DAC(dacEncoderPath, dacDecoderPath, config: DACConfig.DAC24kHz, runtimeOptions: OnnxRuntimeOptions.Resolve(runtimeOptions, OnnxRuntimeOptions.Cuda()));
            }
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load OuteTTS model: {ex.Message}", ex, "OuteTTS", modelPath);
        }
    }

    #region Prompt Formatting

    /// <summary>
    /// Formats a text prompt for OuteTTS generation. OuteTTS v1 format:
    /// &lt;|im_start|&gt;\n&lt;|text_start|&gt;{text}&lt;|text_end|&gt;\n&lt;|audio_start|&gt;\n
    /// When a speaker profile is provided, it includes speaker codes for voice cloning.
    /// </summary>
    /// <param name="text">Text to synthesize (normalized, readable text without newlines recommended)</param>
    /// <param name="language">Language code (e.g., "en", "es", "fr") - optional, model auto-detects</param>
    /// <param name="speaker">Speaker profile for voice cloning - optional</param>
    /// <returns>Formatted prompt string</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public string FormatPrompt(string text, string? language = null, SpeakerProfile? speaker = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        return PromptFormatter.GetCompletionPrompt(text, speaker);
    }

    #endregion Prompt Formatting

    #region Token Generation - Primary API

    /// <summary>
    /// Generates audio tokens from text using the OuteTTS model. Returns ReadOnlyMemory for
    /// efficient, span-backed storage.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="speaker">Optional speaker profile for voice cloning</param>
    /// <returns>ReadOnlyMemory containing generated tokens</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public ReadOnlyMemory<long> GenerateTokens(string text, GenerationOptions? options = null, SpeakerProfile? speaker = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GenerateTokens(text, options, speaker, CancellationToken.None);
    }

    private ReadOnlyMemory<long> GenerateTokens(string text, GenerationOptions? options, SpeakerProfile? speaker, CancellationToken cancellationToken)
    {
        options ??= GenerationOptions.Default;

        string prompt = FormatPrompt(text, options.Language, speaker);

        using var sequences = _tokenizer.Encode(prompt);

        using var generatorParams = new GeneratorParams(_model);
        ConfigureGeneratorParams(generatorParams, options);

        using var generator = new Generator(_model, generatorParams);
        generator.AppendTokenSequences(sequences);

        return OuteTTSSampler.IsRequired(options)
            ? GenerateTokensWithSampler(generator, options, cancellationToken)
            : GenerateTokensOptimized(generator, cancellationToken);
    }

    /// <summary>
    /// Generation loop that samples each token in C# with <see cref="OuteTTSSampler"/>, so min-p
    /// and the windowed repetition penalty apply. Each step reads the logits, picks a token, and
    /// appends it, which runs the model for the next step.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Beam search was requested together with min-p or a penalty window.
    /// </exception>
    private static ReadOnlyMemory<long> GenerateTokensWithSampler(Generator generator, GenerationOptions options, CancellationToken cancellationToken)
    {
        if (options.NumBeams > 1)
            throw new ArgumentException(
                $"{nameof(GenerationOptions.MinP)} and {nameof(GenerationOptions.RepetitionPenaltyRange)} need " +
                $"{nameof(GenerationOptions.NumBeams)} = 1. Set both to 0 to use ONNX Runtime GenAI beam search.");

        var sampler = new OuteTTSSampler(options);
        var tokens = new List<long>(4096);
        Span<int> next = stackalloc int[1];

        while ((int)generator.TokenCount() < options.MaxLength)
        {
            cancellationToken.ThrowIfCancellationRequested();

            int token;
            using (var logits = generator.GetOutput("logits"))
                token = sampler.Next(logits, generator.GetSequence(0));

            tokens.Add(token);
            if (token == OuteTTSConfig.EosTokenId || token == OuteTTSConfig.AudioEndTokenId)
                break;

            // The last token that fits needs no model run.
            if ((int)generator.TokenCount() + 1 >= options.MaxLength)
                break;

            next[0] = token;
            generator.AppendTokens(next);
        }

        return tokens.ToArray();
    }

    /// <summary>
    /// Configures generator parameters efficiently. Enables graph capture for CUDA performance optimization.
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
        if (options.PastPresentShareBuffer is bool share)
            generatorParams.SetSearchOption("past_present_share_buffer", share);

        if (options.Seed is int seed)
            generatorParams.SetSearchOption("random_seed", seed);
    }

    /// <summary>
    /// Optimized token generation loop using ArrayPool and returning ReadOnlyMemory. Updated for
    /// ONNX GenAI v0.11.0+ with GetNextTokens() API - MAJOR PERFORMANCE IMPROVEMENT.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private ReadOnlyMemory<long> GenerateTokensOptimized(Generator generator, CancellationToken cancellationToken)
    {
        const int InitialCapacity = 4096;
        long[] buffer = ArrayPool<long>.Shared.Rent(InitialCapacity);
        int count = 0;
        int step = 0;

        try
        {
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                generator.GenerateNextToken();
                step++;

                if (generator.IsDone())
                {
                    break;
                }

                var newTokens = generator.GetNextTokens();
                if (newTokens.Length > 0)
                {
                    long newToken = newTokens[0];

                    if (count >= buffer.Length)
                    {
                        GrowBuffer(ref buffer, count + 1);
                    }

                    buffer[count++] = newToken;

                    if (newToken == OuteTTSConfig.EosTokenId ||
                        newToken == OuteTTSConfig.AudioEndTokenId)
                    {
                        break;
                    }
                }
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

    /// <summary>
    /// Grows the token buffer aggressively to minimize reallocations.
    /// </summary>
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

    #region Token Generation - Pooled API (Advanced)

    /// <summary>
    /// Generates audio tokens with pooled memory for zero-copy performance. Caller must dispose the
    /// returned IMemoryOwner.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="speaker">Optional speaker profile for voice cloning</param>
    /// <returns>IMemoryOwner containing generated tokens - caller must dispose</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public IMemoryOwner<long> GenerateTokensPooled(string text, GenerationOptions? options = null, SpeakerProfile? speaker = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var tokens = GenerateTokens(text, options, speaker);

        // Rent buffer and copy
        var buffer = ArrayPool<long>.Shared.Rent(tokens.Length);
        tokens.Span.CopyTo(buffer);

        return new PooledMemoryOwner(buffer, tokens.Length);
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

    #endregion Token Generation - Pooled API (Advanced)

    #region Audio Token Extraction

    /// <summary>
    /// Extracts only audio tokens from a sequence of tokens. Audio tokens are those &gt;= OuteTTSTokenConverter.AUDIO_TOKEN_OFFSET.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ReadOnlyMemory<long> ExtractAudioTokens(ReadOnlyMemory<long> allTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return OuteTTSTokenConverter.ExtractAudioTokens(allTokens.Span);
    }

    #endregion Audio Token Extraction

    #region Speech Generation - Primary API

    /// <summary>
    /// Generates speech from text and returns audio samples. When a speaker profile is provided,
    /// the generated voice will match the speaker's characteristics. This is the primary speech
    /// generation method.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="speaker">Optional speaker profile for voice cloning</param>
    /// <returns>Audio samples as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(string text, GenerationOptions? options = null, SpeakerProfile? speaker = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var owner = GenerateSpeechPooled(text, options, speaker);
        return owner.Memory.ToArray();
    }

    #endregion Speech Generation - Primary API

    #region Speech Generation - Pooled API (Advanced)

    /// <summary>
    /// Generates speech with pooled memory for zero-copy performance. Caller must dispose the
    /// returned IMemoryOwner.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="speaker">Optional speaker profile for voice cloning</param>
    /// <returns>IMemoryOwner containing audio samples - caller must dispose</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public IMemoryOwner<float> GenerateSpeechPooled(string text, GenerationOptions? options = null, SpeakerProfile? speaker = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= GenerationOptions.Default;

        try
        {
            return options.GenerationType switch
            {
                GenerationType.Regular => GenerateSpeechRegularPooled(text, options, speaker),
                GenerationType.Chunked => GenerateSpeechChunkedPooled(text, options, speaker),
                GenerationType.Batch => throw new NotSupportedException(
                    "Batch generation requires async API. Use GenerateSpeechBatchAsync instead."),
                _ => throw new ArgumentOutOfRangeException(nameof(options.GenerationType))
            };
        }
        catch (Exception ex) when (ex is not CodecException and not NotSupportedException and not ArgumentException)
        {
            throw new CodecException(
                $"Error generating speech: {ex.Message}",
                "OuteTTS",
                CodecOperation.Encoding,
                innerException: ex);
        }
    }

    /// <summary>
    /// Regular generation for shorter texts (single pass) - pooled version.
    /// </summary>
    private IMemoryOwner<float> GenerateSpeechRegularPooled(string text, GenerationOptions options, SpeakerProfile? speaker)
    {
        var allTokens = GenerateTokens(text, options, speaker);
        return DecodeTokensToAudioPooled(allTokens.Span);
    }

    /// <summary>
    /// Chunked generation for longer texts - pooled version.
    /// </summary>
    private IMemoryOwner<float> GenerateSpeechChunkedPooled(string text, GenerationOptions options, SpeakerProfile? speaker)
    {
        var chunks = TextChunker.ChunkText(text);
        var allAudioChunks = new List<float[]>();

        for (int i = 0; i < chunks.Length; i++)
        {
            var tokens = GenerateTokens(chunks[i], options, speaker);

            using var audioChunkOwner = DecodeTokensToAudioPooled(tokens.Span);
            allAudioChunks.Add(audioChunkOwner.Memory.ToArray());
        }

        var concatenated = ConcatenateAudio([.. allAudioChunks]);
        var buffer = ArrayPool<float>.Shared.Rent(concatenated.Length);
        concatenated.CopyTo(buffer, 0);

        return new PooledFloatMemoryOwner(buffer, concatenated.Length);
    }

    /// <summary>
    /// Decodes tokens to audio samples - pooled version.
    /// </summary>
    private IMemoryOwner<float> DecodeTokensToAudioPooled(ReadOnlySpan<long> allTokens)
    {
        var dacCodes = OuteTTSTokenConverter.ConvertTokensToDacCodes(allTokens);

        if (dacCodes == null || dacCodes.Count == 0)
        {
            throw new CodecException(
                "No audio tokens were generated",
                "OuteTTS",
                CodecOperation.Encoding);
        }

        try
        {
            var audio = _dacDecoder.Decode(dacCodes);

            var buffer = ArrayPool<float>.Shared.Rent(audio.Length);
            audio.CopyTo(buffer, 0);

            return new PooledFloatMemoryOwner(buffer, audio.Length);
        }
        finally
        {
            foreach (var ortValue in dacCodes)
            {
                ortValue.Dispose();
            }
        }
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

        public void Dispose()
        { }
    }

    #endregion Speech Generation - Pooled API (Advanced)

    #region ITextToSpeech

    /// <summary>
    /// Synthesizes speech. The voice is <see cref="GenerationOptions.Speaker"/>. An empty profile,
    /// such as <see cref="SpeakerProfile.None"/>, uses the model's own voice. <see
    /// cref="GenerationOptions.GenerationType"/> selects regular, chunked or batch generation.
    /// </summary>
    public AudioResult Synthesize(string text, GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        options ??= GenerationOptions.Default;
        var speaker = SpeakerFrom(options);

        if (options.GenerationType == GenerationType.Batch)
        {
            var batched = Task.Run(() => GenerateSpeechBatchAsync(text, options, speaker, cancellationToken), cancellationToken)
                .GetAwaiter().GetResult();
            return new AudioResult(batched, SampleRate);
        }

        if (options.GenerationType == GenerationType.Chunked)
        {
            var parts = TextChunker.ChunkText(text)
                .Select(chunk => SynthesizeChunk(chunk, options, speaker, cancellationToken))
                .ToArray();
            return new AudioResult(ConcatenateAudio(parts), SampleRate);
        }

        return new AudioResult(SynthesizeChunk(text, options, speaker, cancellationToken), SampleRate);
    }

    /// <summary>
    /// Streams one result per sentence group. OuteTTS decodes whole utterances through DAC, so each
    /// group is generated and decoded separately. The voice is chosen as in Synthesize.
    /// </summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        options ??= GenerationOptions.Default;
        var speaker = SpeakerFrom(options);
        return TtsStreaming.PerChunk(
            TextChunker.ChunkText(text, StreamChunkCharacters),
            (chunk, token) => SynthesizeChunk(chunk, options, speaker, token),
            SampleRate,
            cancellationToken);
    }

    // About one or two sentences, which keeps the first chunk's latency low.
    private const int StreamChunkCharacters = 300;

    private static SpeakerProfile? SpeakerFrom(GenerationOptions options) =>
        options.Speaker is { } speaker && (speaker.Words.Count > 0 || !string.IsNullOrEmpty(speaker.Text)) ? speaker : null;

    private float[] SynthesizeChunk(string text, GenerationOptions options, SpeakerProfile? speaker, CancellationToken cancellationToken)
    {
        try
        {
            var tokens = GenerateTokens(text, options, speaker, cancellationToken);
            using var audio = DecodeTokensToAudioPooled(tokens.Span);
            return audio.Memory.ToArray();
        }
        catch (Exception ex) when (ex is not CodecException and not OperationCanceledException)
        {
            throw new CodecException($"Error generating speech: {ex.Message}", "OuteTTS", CodecOperation.Encoding, innerException: ex);
        }
    }

    #endregion ITextToSpeech

    #region Batch Generation (Async)

    /// <summary>
    /// Batch generation for processing multiple text chunks in parallel (async). Optimized for
    /// throughput when generating speech from long texts.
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
        ObjectDisposedException.ThrowIf(_disposed, this);
        // Work on a copy so the caller's options keep their GenerationType.
        options = (options ?? GenerationOptions.Default).Clone();
        options.GenerationType = GenerationType.Batch;

        try
        {
            var textChunks = TextChunker.ChunkText(text);

            if (textChunks.Length == 0)
                throw new ArgumentException("Text produced no valid chunks", nameof(text));

            using var batchGenerator = new OuteTTSBatchGenerator(this, options, speaker);

            var results = await batchGenerator.GenerateBatchAsync(textChunks, cancellationToken).ConfigureAwait(false);

            var allC1 = new List<int>();
            var allC2 = new List<int>();

            foreach (var result in results.OrderBy(r => r.Id))
            {
                var (c1, c2) = result.Output;

                if (c1.Length == 0 || c2.Length == 0)
                {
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

            var dacCodes = new int[1, 2, allC1.Count];
            for (int i = 0; i < allC1.Count; i++)
            {
                dacCodes[0, 0, i] = allC1[i];
                dacCodes[0, 1, i] = allC2[i];
            }

            var ortCodes = OuteTTSTokenConverter.ConvertIntArrayToDacCodes(dacCodes);
            float[] audioSamples;
            try
            {
                audioSamples = _dacDecoder.Decode(ortCodes);
            }
            finally
            {
                foreach (var ortValue in ortCodes)
                {
                    ortValue.Dispose();
                }
            }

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
    /// Internal batch generator for OuteTTS.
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
            return await Task.Run(() =>
            {
                var tokens = _parent.GenerateTokens(textChunk, _options, _speaker);
                var audioTokens = _parent.ExtractAudioTokens(tokens);

                if (audioTokens.Length == 0)
                {
                    return (Array.Empty<int>(), Array.Empty<int>());
                }

                var dacCodes = OuteTTSTokenConverter.ConvertTokensToDacCodes(audioTokens.Span);
                try
                {
                    var (c1, c2) = ExtractCodesFromOrtValue(dacCodes);

                    return (c1, c2);
                }
                finally
                {
                    foreach (var ortValue in dacCodes)
                    {
                        ortValue.Dispose();
                    }
                }
            }, cancellationToken).ConfigureAwait(false);
        }

        private static (int[] c1, int[] c2) ExtractCodesFromOrtValue(IReadOnlyCollection<OrtValue> dacCodes)
        {
            if (dacCodes == null || dacCodes.Count == 0)
                return (Array.Empty<int>(), Array.Empty<int>());

            var ortValue = dacCodes.First();
            var tensorData = ortValue.GetTensorDataAsSpan<long>();
            var shape = ortValue.GetTensorTypeAndShape().Shape;

            if (shape.Length != 3 || shape[0] != 1 || shape[1] != 2)
                throw new InvalidOperationException($"Unexpected DAC codes shape: [{string.Join(", ", shape)}]");

            int timeSteps = (int)shape[2];
            var c1 = new int[timeSteps];
            var c2 = new int[timeSteps];

            for (int t = 0; t < timeSteps; t++)
            {
                c1[t] = (int)tensorData[t];
                c2[t] = (int)tensorData[timeSteps + t];
            }

            return (c1, c2);
        }
    }

    #endregion Batch Generation (Async)

    #region Utility Methods

    /// <summary>
    /// Decodes tokens back to text (for debugging).
    /// </summary>
    public string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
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
    /// Validates the language code.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool IsValidLanguage(string language)
    {
        return Languages.All.Contains(language?.ToLower() ?? "");
    }

    /// <summary>
    /// Gets the available languages for speech synthesis.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static string[] GetAvailableLanguages() => Languages.All;

    /// <summary>
    /// Gets token statistics for debugging.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (int totalTokens, int audioTokens, int timeSteps) GetTokenStats(ReadOnlySpan<long> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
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
    public static async Task<SpeakerProfile> LoadSpeakerProfileAsync(string profilePath)
    {
        if (!File.Exists(profilePath))
            throw new FileNotFoundException($"Speaker profile not found: {profilePath}");

        return await SpeakerProfile.LoadFromFileAsync(profilePath).ConfigureAwait(false);
    }

    /// <summary>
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

    #endregion Utility Methods

    #region IDisposable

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

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}

/// <summary>
/// ValueStringBuilder for efficient string building with minimal allocations.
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