using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using NeuralCodecs.Onnx.Utils;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static NeuralCodecs.Onnx.Config.OuteTTSConfig;

namespace NeuralCodecs.Onnx.Models.OuteTTS;

/// <summary>
/// OuteTTS text-to-speech model based on OuteAI/Llama-OuteTTS-1.0-1B. It uses DAC (Descript Audio
/// Codec) for audio generation and supports voice cloning through speaker profiles.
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
    private readonly int[] _endTokenIds;
    // Holds the decoder, and the encoder when one was given.
    private readonly DAC _dac;
    private readonly OuteTTSConfig _config;
    private readonly bool _hasEncoder;
    private bool _disposed = false;

    public IModelConfig Config => _config;

    /// <inheritdoc/>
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
    /// <param name="dacEncoderPath">
    /// Path to the DAC encoder ONNX model. Needed only by <see cref="CreateSpeakerProfile"/>.
    /// Speaking with an existing profile needs no encoder.
    /// </param>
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

        _hasEncoder = !string.IsNullOrEmpty(dacEncoderPath);
        if (_hasEncoder && !File.Exists(dacEncoderPath))
            throw new LoadException($"DAC encoder not found: {dacEncoderPath}", "OuteTTS-DAC", dacEncoderPath!);

        _config = new OuteTTSConfig { ModelPath = modelPath };
        var dacOptions = OnnxRuntimeOptions.Resolve(runtimeOptions, OnnxRuntimeOptions.Cuda());

        try
        {
            _model = global::NeuralCodecs.Onnx.Runtime.GenAiModelLoader.Load(modelPath, runtimeOptions, DeviceConfiguration.CUDA());
            _tokenizer = new Microsoft.ML.OnnxRuntimeGenAI.Tokenizer(_model);
            _endTokenIds = GenAiTokens.EndTokenIds(_tokenizer);
            _dac = _hasEncoder
                ? new DAC(dacEncoderPath!, dacDecoderPath, config: DACConfig.DACSpeech, runtimeOptions: dacOptions)
                : new DAC(dacDecoderPath, config: DACConfig.DACSpeech, runtimeOptions: dacOptions);
        }
        catch (Exception ex)
        {
            _dac?.Dispose();
            _tokenizer?.Dispose();
            _model?.Dispose();

            if (ex is LoadException) throw;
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
    /// <param name="language">
    /// Ignored. OuteTTS 1.0 prompts have no language field, and the model takes the language from
    /// the text.
    /// </param>
    /// <param name="speaker">Speaker profile for voice cloning - optional</param>
    /// <returns>Formatted prompt string</returns>
    /// <exception cref="ArgumentException">The profile fails <see cref="SpeakerProfile.Validate"/>.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public string FormatPrompt(string text, string? language = null, SpeakerProfile? speaker = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrEmpty(text);

        return PromptFormatter.GetCompletionPrompt(text, speaker);
    }

    /// <summary>
    /// Number of prompt tokens <see cref="GenerateTokens"/> sends for these arguments. <see
    /// cref="GenerationOptions.MaxLength"/> must be larger.
    /// </summary>
    internal int CountPromptTokens(string text, GenerationOptions? options = null, SpeakerProfile? speaker = null)
    {
        options ??= GenerationOptions.Default;
        using var sequences = _tokenizer.Encode(FormatPrompt(text, options.Language, ResolveSpeaker(speaker, options)));
        return sequences[0].Length;
    }

    /// <summary>
    /// The profile to speak with: <paramref name="speaker"/>, or else <see
    /// cref="GenerationOptions.Speaker"/>. Null for the model's own voice, which a null or empty
    /// profile selects.
    /// </summary>
    /// <exception cref="ArgumentException">The profile fails <see cref="SpeakerProfile.Validate"/>.</exception>
    internal static SpeakerProfile? ResolveSpeaker(SpeakerProfile? speaker, GenerationOptions options)
    {
        speaker ??= options.Speaker;
        if (speaker is null)
            return null;

        speaker.Validate();
        return speaker.Words.Count > 0 ? speaker : null;
    }

    private static void RequireSingleSequence(GenerationOptions options)
    {
        if (options.NumReturnSequences > 1)
            throw new ArgumentException(
                $"{nameof(GenerationOptions.NumReturnSequences)} is {options.NumReturnSequences}, but this method " +
                $"returns one result. Use {nameof(GenerateTokenSequences)} and {nameof(DecodeAudioTokens)}.",
                nameof(options));
    }

    #endregion Prompt Formatting

    #region Token Generation - Primary API

    /// <summary>
    /// Generates audio tokens from text using the OuteTTS model.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="speaker">
    /// Speaker profile for voice cloning. Null uses <see cref="GenerationOptions.Speaker"/>.
    /// </param>
    /// <param name="cancellationToken">Checked before the prompt run and between tokens.</param>
    /// <returns>ReadOnlyMemory containing generated tokens</returns>
    /// <exception cref="ArgumentException">
    /// <see cref="GenerationOptions.NumReturnSequences"/> is above 1, or the speaker profile is
    /// invalid.
    /// </exception>
    public ReadOnlyMemory<long> GenerateTokens(
        string text, GenerationOptions? options = null, SpeakerProfile? speaker = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= GenerationOptions.Default;
        RequireSingleSequence(options);
        return Generate(text, options, speaker, cancellationToken)[0];
    }

    /// <summary>
    /// Generates <see cref="GenerationOptions.NumReturnSequences"/> candidate token sequences, best
    /// first. More than one needs beam search: <see cref="GenerationOptions.NumBeams"/> at least as
    /// large, with <see cref="GenerationOptions.MinP"/> and <see
    /// cref="GenerationOptions.RepetitionPenaltyRange"/> set to 0. Decode a sequence with <see
    /// cref="DecodeAudioTokens"/>.
    /// </summary>
    /// <inheritdoc cref="GenerateTokens" path="/param"/>
    public IReadOnlyList<ReadOnlyMemory<long>> GenerateTokenSequences(
        string text, GenerationOptions? options = null, SpeakerProfile? speaker = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Generate(text, options ?? GenerationOptions.Default, speaker, cancellationToken);
    }

    private ReadOnlyMemory<long>[] Generate(
        string text, GenerationOptions options, SpeakerProfile? speaker, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        string prompt = FormatPrompt(text, options.Language, ResolveSpeaker(speaker, options));

        using var sequences = _tokenizer.Encode(prompt);
        int promptLength = sequences[0].Length;

        using var generatorParams = new GeneratorParams(_model);
        ConfigureGeneratorParams(generatorParams, options, promptLength);

        using var generator = new Generator(_model, generatorParams);
        generator.AppendTokenSequences(sequences);

        if (OuteTTSSampler.IsRequired(options))
            return [GenerateTokensWithSampler(generator, options, cancellationToken)];

        return options.NumBeams > 1
            ? GenerateTokensWithBeams(generator, options.NumReturnSequences, promptLength, cancellationToken)
            : [GenerateTokensOptimized(generator, cancellationToken)];
    }

    /// <summary>
    /// Beam search. Beams are reordered while they grow, and reading a sequence finalizes the
    /// search, so the sequences are read only after generation is done.
    /// </summary>
    private ReadOnlyMemory<long>[] GenerateTokensWithBeams(
        Generator generator, int count, int promptLength, CancellationToken cancellationToken)
    {
        while (!generator.IsDone())
        {
            cancellationToken.ThrowIfCancellationRequested();
            generator.GenerateNextToken();
        }

        var results = new ReadOnlyMemory<long>[count];
        for (int i = 0; i < count; i++)
            results[i] = TrimSequence(generator.GetSequence((ulong)i), promptLength, _endTokenIds);
        return results;
    }

    /// <summary>
    /// The generated part of a finished sequence. It stops before an end token (finished beams are
    /// padded after it) and after the audio end token, as the step by step loops do.
    /// </summary>
    internal static long[] TrimSequence(ReadOnlySpan<int> sequence, int promptLength, int[] endTokenIds)
    {
        var tokens = new List<long>(Math.Max(0, sequence.Length - promptLength));
        for (int i = promptLength; i < sequence.Length; i++)
        {
            int token = sequence[i];
            if (token == OuteTTSConfig.EosTokenId || Array.IndexOf(endTokenIds, token) >= 0)
                break;

            tokens.Add(token);
            if (token == OuteTTSConfig.AudioEndTokenId)
                break;
        }
        return [.. tokens];
    }

    /// <summary>
    /// Generation loop that samples each token in C# with <see cref="OuteTTSSampler"/>, so min-p
    /// and the windowed repetition penalty apply. Each step reads the logits, picks a token, and
    /// appends it, which runs the model for the next step.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Beam search was requested together with min-p or a penalty window.
    /// </exception>
    private ReadOnlyMemory<long> GenerateTokensWithSampler(Generator generator, GenerationOptions options, CancellationToken cancellationToken)
    {
        if (options.NumBeams > 1)
            throw new ArgumentException(
                $"{nameof(GenerationOptions.MinP)} and {nameof(GenerationOptions.RepetitionPenaltyRange)} need " +
                $"{nameof(GenerationOptions.NumBeams)} = 1. Set both to 0 to use ONNX Runtime GenAI beam search.",
                nameof(options));

        var sampler = new OuteTTSSampler(options);
        var tokens = new List<long>(4096);
        Span<int> next = stackalloc int[1];

        while ((int)generator.TokenCount() < options.MaxLength)
        {
            cancellationToken.ThrowIfCancellationRequested();

            int token;
            using (var logits = generator.GetOutput("logits"))
                token = sampler.Next(logits, generator.GetSequence(0));

            // End tokens are not returned, as in GenerateTokensOptimized.
            if (token == OuteTTSConfig.EosTokenId || Array.IndexOf(_endTokenIds, token) >= 0)
                break;

            tokens.Add(token);
            if (token == OuteTTSConfig.AudioEndTokenId)
                break;

            // The last token that fits needs no model run.
            if ((int)generator.TokenCount() + 1 >= options.MaxLength)
                break;

            next[0] = token;
            generator.AppendTokens(next);
        }

        return tokens.ToArray();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ConfigureGeneratorParams(GeneratorParams generatorParams, GenerationOptions options, int promptLength)
    {
        GenAiSearchOptions.ApplyLengthAndBeams(
            generatorParams, promptLength, options.MaxLength, options.MinLength, options.EarlyStopping, options.LengthPenalty,
            options.NumBeams, options.NumReturnSequences, options.PastPresentShareBuffer);
        GenAiSearchOptions.ApplySampling(generatorParams, options);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private ReadOnlyMemory<long> GenerateTokensOptimized(Generator generator, CancellationToken cancellationToken)
    {
        const int InitialCapacity = 4096;
        long[] buffer = ArrayPool<long>.Shared.Rent(InitialCapacity);
        int count = 0;

        try
        {
            int sequenceLength = generator.GetSequence(0).Length;

            // GenAI stops at max_length (prompt included) or on an end token. The token that
            // fills max_length is kept; end tokens are not returned.
            while (!generator.IsDone())
            {
                cancellationToken.ThrowIfCancellationRequested();
                generator.GenerateNextToken();

                if (!GenAiTokens.TryReadNewToken(generator, _endTokenIds, ref sequenceLength, out long newToken))
                    continue;

                if (newToken == OuteTTSConfig.EosTokenId)
                    break;

                if (count >= buffer.Length)
                {
                    GrowBuffer(ref buffer, count + 1);
                }

                buffer[count++] = newToken;

                if (newToken == OuteTTSConfig.AudioEndTokenId)
                    break;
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
    /// Generates audio tokens with pooled memory. The caller must dispose the returned
    /// IMemoryOwner.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="speaker">
    /// Speaker profile for voice cloning. Null uses <see cref="GenerationOptions.Speaker"/>.
    /// </param>
    /// <param name="cancellationToken">Checked before the prompt run and between tokens.</param>
    /// <returns>IMemoryOwner containing generated tokens - caller must dispose</returns>
    public IMemoryOwner<long> GenerateTokensPooled(
        string text, GenerationOptions? options = null, SpeakerProfile? speaker = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var tokens = GenerateTokens(text, options, speaker, cancellationToken);

        var buffer = ArrayPool<long>.Shared.Rent(tokens.Length);
        tokens.Span.CopyTo(buffer);

        return new PooledMemoryOwner(buffer, tokens.Length);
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
    /// Generates speech from text and returns audio samples. A speaker profile makes the voice
    /// match the profile's characteristics.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="speaker">
    /// Speaker profile for voice cloning. Null uses <see cref="GenerationOptions.Speaker"/>.
    /// </param>
    /// <param name="cancellationToken">Checked between chunks and tokens.</param>
    /// <returns>Audio samples as float array</returns>
    public float[] GenerateSpeech(
        string text, GenerationOptions? options = null, SpeakerProfile? speaker = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var owner = GenerateSpeechPooled(text, options, speaker, cancellationToken);
        return owner.Memory.ToArray();
    }

    /// <summary>
    /// Decodes the audio tokens of a generated sequence to audio.
    /// </summary>
    /// <exception cref="CodecException">The tokens hold no audio frame, or decoding failed.</exception>
    public float[] DecodeAudioTokens(ReadOnlySpan<long> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var audio = DecodeTokensToAudioPooled(tokens);
        return audio.Memory.ToArray();
    }

    #endregion Speech Generation - Primary API

    #region Speaker Profiles

    /// <summary>
    /// Creates a speaker profile for voice cloning from reference audio and the time of each word
    /// in it, as <c>create_speaker</c> of outetts does with its Whisper transcription. The word
    /// times can come from any speech recognizer or aligner, such as the words of a Parakeet
    /// transcription with timestamps.
    /// </summary>
    /// <param name="audio">Mono samples of one speaker, at most 20 s. Up to 15 s works best.</param>
    /// <param name="sampleRate">Sample rate of <paramref name="audio"/> in Hz.</param>
    /// <param name="words">The words spoken in the audio, in order.</param>
    /// <param name="transcript">The transcript. Null joins the words with spaces.</param>
    /// <param name="cancellationToken">Checked between encoder windows and words.</param>
    /// <exception cref="CodecException">The model was created without a DAC encoder.</exception>
    /// <exception cref="ArgumentException">The audio or a word time is invalid.</exception>
    public SpeakerProfile CreateSpeakerProfile(
        ReadOnlyMemory<float> audio,
        int sampleRate,
        IReadOnlyList<SpeakerWord> words,
        string? transcript = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentNullException.ThrowIfNull(words);
        if (!_hasEncoder)
            throw new CodecException(
                "Creating a speaker profile needs the DAC encoder. Pass dacEncoderPath to the constructor.",
                "OuteTTS",
                CodecOperation.Encoding);

        if (sampleRate != SpeakerProfileBuilder.SampleRate)
            audio = AudioResampler.Resample(audio.ToArray(), sampleRate, SpeakerProfileBuilder.SampleRate);

        return SpeakerProfileBuilder.Build(audio, words, transcript, _dac.Encode, cancellationToken);
    }

    /// <summary>
    /// Reads an audio file and creates a speaker profile from it. See <see
    /// cref="CreateSpeakerProfile"/>.
    /// </summary>
    /// <param name="audioPath">A WAV file, or another format <see cref="AudioFile.Load"/> reads.</param>
    /// <param name="words">The words spoken in the audio, in order.</param>
    /// <param name="transcript">The transcript. Null joins the words with spaces.</param>
    /// <param name="cancellationToken">Checked between encoder windows and words.</param>
    public Task<SpeakerProfile> CreateSpeakerProfileAsync(
        string audioPath,
        IReadOnlyList<SpeakerWord> words,
        string? transcript = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrEmpty(audioPath);
        if (!File.Exists(audioPath))
            throw new FileNotFoundException($"Audio file not found: {audioPath}", audioPath);

        return Task.Run(() =>
        {
            // WAV files use the resampler that matches torchaudio, which upstream loads audio with.
            var samples = Path.GetExtension(audioPath).Equals(".wav", StringComparison.OrdinalIgnoreCase)
                ? AudioFile.ReadWavMono(audioPath, SpeakerProfileBuilder.SampleRate)
                : AudioFile.Load(audioPath, SpeakerProfileBuilder.SampleRate);
            return CreateSpeakerProfile(samples, SpeakerProfileBuilder.SampleRate, words, transcript, cancellationToken);
        }, cancellationToken);
    }

    #endregion Speaker Profiles

    #region Speech Generation - Pooled API (Advanced)

    /// <summary>
    /// Generates speech with pooled memory. The caller must dispose the returned IMemoryOwner.
    /// </summary>
    /// <inheritdoc cref="GenerateSpeech" path="/param"/>
    /// <returns>IMemoryOwner containing audio samples - caller must dispose</returns>
    public IMemoryOwner<float> GenerateSpeechPooled(
        string text, GenerationOptions? options = null, SpeakerProfile? speaker = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= GenerationOptions.Default;
        RequireSingleSequence(options);

        try
        {
            return options.GenerationType switch
            {
                GenerationType.Regular => GenerateSpeechRegularPooled(text, options, speaker, cancellationToken),
                GenerationType.Chunked => GenerateSpeechChunkedPooled(text, options, speaker, cancellationToken),
                GenerationType.Batch => throw new NotSupportedException(
                    "Batch generation requires async API. Use GenerateSpeechBatchAsync instead."),
                _ => throw new ArgumentOutOfRangeException(nameof(options.GenerationType))
            };
        }
        catch (Exception ex) when (ex is not CodecException and not NotSupportedException and not ArgumentException
                                       and not OperationCanceledException)
        {
            throw new CodecException(
                $"Error generating speech: {ex.Message}",
                "OuteTTS",
                CodecOperation.Encoding,
                innerException: ex);
        }
    }

    private IMemoryOwner<float> GenerateSpeechRegularPooled(
        string text, GenerationOptions options, SpeakerProfile? speaker, CancellationToken cancellationToken)
    {
        var allTokens = GenerateTokens(text, options, speaker, cancellationToken);
        return DecodeTokensToAudioPooled(allTokens.Span);
    }

    private IMemoryOwner<float> GenerateSpeechChunkedPooled(
        string text, GenerationOptions options, SpeakerProfile? speaker, CancellationToken cancellationToken)
    {
        var chunks = TextChunker.ChunkText(text);
        var allAudioChunks = new List<float[]>();

        for (int i = 0; i < chunks.Length; i++)
        {
            var tokens = GenerateTokens(chunks[i], options, speaker, cancellationToken);

            using var audioChunkOwner = DecodeTokensToAudioPooled(tokens.Span);
            allAudioChunks.Add(audioChunkOwner.Memory.ToArray());
        }

        var concatenated = ConcatenateAudio([.. allAudioChunks]);
        var buffer = ArrayPool<float>.Shared.Rent(concatenated.Length);
        concatenated.CopyTo(buffer, 0);

        return new PooledFloatMemoryOwner(buffer, concatenated.Length);
    }

    private IMemoryOwner<float> DecodeTokensToAudioPooled(ReadOnlySpan<long> allTokens)
    {
        if (OuteTTSTokenConverter.PairCodes(allTokens).C1.Length == 0)
        {
            throw new CodecException(
                "No audio tokens were generated",
                "OuteTTS",
                CodecOperation.Encoding);
        }

        var dacCodes = OuteTTSTokenConverter.ConvertTokensToDacCodes(allTokens);

        try
        {
            var audio = _dac.DecodeOrt(dacCodes);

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
        ArgumentException.ThrowIfNullOrWhiteSpace(text);

        options ??= GenerationOptions.Default;
        options.Validate();
        RequireSingleSequence(options);
        var speaker = ResolveSpeaker(null, options);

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
        ArgumentException.ThrowIfNullOrWhiteSpace(text);

        options ??= GenerationOptions.Default;
        options.Validate();
        RequireSingleSequence(options);
        var speaker = ResolveSpeaker(null, options);
        return TtsStreaming.PerChunk(
            TextChunker.ChunkText(text, StreamChunkCharacters),
            (chunk, token) => SynthesizeChunk(chunk, options, speaker, token),
            SampleRate,
            cancellationToken);
    }

    // This limit keeps the first chunk short enough to reduce initial latency.
    private const int StreamChunkCharacters = 300;

    private float[] SynthesizeChunk(string text, GenerationOptions options, SpeakerProfile? speaker, CancellationToken cancellationToken)
    {
        try
        {
            var tokens = GenerateTokens(text, options, speaker, cancellationToken);
            using var audio = DecodeTokensToAudioPooled(tokens.Span);
            return audio.Memory.ToArray();
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not OperationCanceledException)
        {
            throw new CodecException($"Error generating speech: {ex.Message}", "OuteTTS", CodecOperation.Encoding, innerException: ex);
        }
    }

    #endregion ITextToSpeech

    #region Batch Generation (Async)

    /// <summary>
    /// Generates speech asynchronously from multiple text chunks.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (must have GenerationType.Batch)</param>
    /// <param name="speaker">
    /// Speaker profile for voice cloning. Null uses <see cref="GenerationOptions.Speaker"/>.
    /// </param>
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
        options.Validate();
        RequireSingleSequence(options);
        speaker = ResolveSpeaker(speaker, options);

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

            var ortCodes = OuteTTSTokenConverter.ConvertSeparatedCodebooksToDacCodes(
                CollectionsMarshal.AsSpan(allC1), CollectionsMarshal.AsSpan(allC2));
            float[] audioSamples;
            try
            {
                audioSamples = _dac.DecodeOrt(ortCodes);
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
        catch (Exception ex) when (ex is not CodecException and not ArgumentException and not OperationCanceledException)
        {
            throw new CodecException(
                $"Error in batch speech generation: {ex.Message}",
                "OuteTTS",
                CodecOperation.Encoding,
                innerException: ex);
        }
    }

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
                var tokens = _parent.GenerateTokens(textChunk, _options, _speaker, cancellationToken);
                var (c1, c2) = OuteTTSTokenConverter.PairCodes(tokens.Span);
                return (c1, c2);
            }, cancellationToken).ConfigureAwait(false);
        }
    }

    #endregion Batch Generation (Async)

    #region Utility Methods

    /// <summary>
    /// Decodes token IDs to text with the model tokenizer.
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
    /// Returns whether <paramref name="language"/> is one of <see
    /// cref="OuteTTSConfig.Languages.All"/>, ignoring case.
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
    /// Counts the tokens, the audio code tokens among them, and the audio frames they make (two
    /// codes per frame).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public (int totalTokens, int audioTokens, int timeSteps) GetTokenStats(ReadOnlySpan<long> tokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return OuteTTSTokenConverter.GetTokenStats(tokens);
    }

    /// <summary>
    /// Returns the DAC codebook count and size, and the first token ID of each codebook.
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

    /// <summary>
    /// Releases the managed resources when <paramref name="disposing"/> is true.
    /// </summary>
    /// <param name="disposing">True when called from <see cref="Dispose()"/>.</param>
    protected void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            _model?.Dispose();
            _tokenizer?.Dispose();
            _dac?.Dispose();

            _disposed = true;
        }
    }

    /// <summary>
    /// Releases the model, tokenizer and DAC sessions.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}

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