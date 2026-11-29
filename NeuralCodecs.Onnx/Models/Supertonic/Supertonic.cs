using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Runtime;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models.Supertonic;

/// <summary>
/// Supertonic text-to-speech model using ONNX Runtime.
/// The model has a duration predictor, text encoder, vector estimator, and vocoder.
/// </summary>
/// <remarks>Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch buffers and I/O bindings between calls, so call it from one thread at a time, or create one instance per thread.</remarks>
public class Supertonic : ITextToSpeech<SupertonicConfig.GenerationOptions>
{
    private readonly InferenceSession _dpSession;
    private readonly InferenceSession _textEncSession;
    private readonly InferenceSession _vectorEstSession;
    private readonly InferenceSession _vocoderSession;
    private readonly UnicodeProcessor _textProcessor;
    private readonly SupertonicConfig _config;
    private readonly OnnxSessionManager? _sessionManager;
    private readonly string _modelDirectory;
    private SupertonicConfig.VoiceStyle? _defaultVoiceStyle;
    private bool _disposed;

    public IModelConfig Config => _config;

    /// <inheritdoc/>
    public int SampleRate => _config.SampleRate;

    /// <param name="modelDirectory">Path to the directory containing Supertonic ONNX models and config files</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public Supertonic(string modelDirectory, OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelDirectory))
            throw new ArgumentNullException(nameof(modelDirectory));

        if (!Directory.Exists(modelDirectory))
            throw new LoadException($"Model directory not found: {modelDirectory}", "Supertonic", modelDirectory);

        try
        {
            _modelDirectory = modelDirectory;
            _config = LoadConfig(modelDirectory);
            _config.ModelPath = modelDirectory;

            _sessionManager = new OnnxSessionManager(runtimeOptions);

            var dpPath = Path.Combine(modelDirectory, "duration_predictor.onnx");
            var textEncPath = Path.Combine(modelDirectory, "text_encoder.onnx");
            var vectorEstPath = Path.Combine(modelDirectory, "vector_estimator.onnx");
            var vocoderPath = Path.Combine(modelDirectory, "vocoder.onnx");

            ValidateModelFiles(dpPath, textEncPath, vectorEstPath, vocoderPath);

            _dpSession = _sessionManager.CreateSession(dpPath);
            _textEncSession = _sessionManager.CreateSession(textEncPath);
            _vectorEstSession = _sessionManager.CreateSession(vectorEstPath);
            _vocoderSession = _sessionManager.CreateSession(vocoderPath);

            var unicodeIndexerPath = Path.Combine(modelDirectory, "unicode_indexer.json");
            if (!File.Exists(unicodeIndexerPath))
                throw new LoadException($"Unicode indexer file not found: {unicodeIndexerPath}", "Supertonic", modelDirectory);

            _textProcessor = new UnicodeProcessor(unicodeIndexerPath);
        }
        catch (Exception ex)
        {
            _dpSession?.Dispose();
            _textEncSession?.Dispose();
            _vectorEstSession?.Dispose();
            _vocoderSession?.Dispose();
            _sessionManager?.Dispose();
            if (ex is LoadException)
                throw;
            throw new LoadException($"Failed to load Supertonic model: {ex.Message}", ex, "Supertonic", modelDirectory);
        }
    }

    private static SupertonicConfig LoadConfig(string modelDirectory)
    {
        var cfgPath = Path.Combine(modelDirectory, "tts.json");
        if (!File.Exists(cfgPath))
        {
            return new SupertonicConfig();
        }

        var json = File.ReadAllText(cfgPath);
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;

        var config = new SupertonicConfig();

        if (root.TryGetProperty("ae", out var ae))
        {
            if (ae.TryGetProperty("sample_rate", out var sr))
                config.SampleRate = sr.GetInt32();
            if (ae.TryGetProperty("base_chunk_size", out var bcs))
                config.BaseChunkSize = bcs.GetInt32();
        }

        if (root.TryGetProperty("ttl", out var ttl))
        {
            if (ttl.TryGetProperty("chunk_compress_factor", out var ccf))
                config.ChunkCompressFactor = ccf.GetInt32();
            if (ttl.TryGetProperty("latent_dim", out var ld))
                config.LatentDim = ld.GetInt32();
        }

        return config;
    }

    private static void ValidateModelFiles(params string[] paths)
    {
        var missingFiles = paths.Where(p => !File.Exists(p)).ToList();
        if (missingFiles.Count > 0)
        {
            throw new FileNotFoundException($"Missing required model files: {string.Join(", ", missingFiles)}");
        }
    }

    #region Voice Style Loading

    /// <param name="voiceStylePath">Path to the voice style JSON file</param>
    /// <returns>Voice style containing TTL and DP embeddings</returns>
    public static SupertonicConfig.VoiceStyle LoadVoiceStyle(string voiceStylePath)
    {
        return LoadVoiceStyles([voiceStylePath]);
    }

    /// <param name="voiceStylePaths">Paths to voice style JSON files</param>
    /// <returns>Combined voice style for batch processing</returns>
    public static SupertonicConfig.VoiceStyle LoadVoiceStyles(List<string> voiceStylePaths)
    {
        if (voiceStylePaths == null || voiceStylePaths.Count == 0)
            throw new ArgumentException("At least one voice style path is required", nameof(voiceStylePaths));

        foreach (var path in voiceStylePaths)
        {
            if (!File.Exists(path))
                throw new FileNotFoundException($"Voice style file not found: {path}");
        }

        int bsz = voiceStylePaths.Count;
        long[]? ttlDims = null;
        long[]? dpDims = null;
        float[] ttlFlat = [];
        float[] dpFlat = [];

        for (int i = 0; i < bsz; i++)
        {
            var path = voiceStylePaths[i];
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var root = doc.RootElement;

            var (ttlData, fileTtlDims) = ReadStyleTensor(root, "style_ttl", path);
            var (dpData, fileDpDims) = ReadStyleTensor(root, "style_dp", path);

            if (ttlDims is null || dpDims is null)
            {
                // Each file holds one voice, so the batch buffers are bsz copies of the first file's size.
                ttlDims = fileTtlDims;
                dpDims = fileDpDims;
                ttlFlat = new float[checked(bsz * ttlData.Length)];
                dpFlat = new float[checked(bsz * dpData.Length)];
            }
            else if (!fileTtlDims.AsSpan().SequenceEqual(ttlDims) || !fileDpDims.AsSpan().SequenceEqual(dpDims))
            {
                throw new InvalidDataException(
                    $"Voice style '{path}' has style_ttl [{string.Join(", ", fileTtlDims)}] and style_dp [{string.Join(", ", fileDpDims)}], " +
                    $"but '{voiceStylePaths[0]}' has [{string.Join(", ", ttlDims)}] and [{string.Join(", ", dpDims)}]. All voice styles in a batch must match.");
            }

            ttlData.CopyTo(ttlFlat, i * ttlData.Length);
            dpData.CopyTo(dpFlat, i * dpData.Length);
        }

        var ttlShape = new long[] { bsz, ttlDims![1], ttlDims[2] };
        var dpShape = new long[] { bsz, dpDims![1], dpDims[2] };

        return new SupertonicConfig.VoiceStyle(ttlFlat, ttlShape, dpFlat, dpShape);
    }

    /// <summary>
    /// Reads one style tensor ({"dims": [1, a, b], "data": [[[...]]]}) and checks that its data
    /// matches its dims.
    /// </summary>
    private static (float[] Data, long[] Dims) ReadStyleTensor(JsonElement root, string name, string path)
    {
        if (!root.TryGetProperty(name, out var tensor)
            || !tensor.TryGetProperty("dims", out var dimsElement)
            || !tensor.TryGetProperty("data", out var dataElement))
            throw new InvalidDataException($"Voice style '{path}' has no '{name}' with 'dims' and 'data'.");

        var dims = ParseInt64Array(dimsElement);
        if (dims.Length != 3 || dims[0] != 1 || dims[1] <= 0 || dims[2] <= 0)
            throw new InvalidDataException(
                $"Voice style '{path}' has {name} dims [{string.Join(", ", dims)}]; expected [1, n, m] for a single voice.");

        var data = Flatten(ParseFloat3DArray(dataElement));
        long expected = dims[1] * dims[2];
        if (data.Length != expected)
            throw new InvalidDataException(
                $"Voice style '{path}' has {data.Length} {name} values, but its dims [{string.Join(", ", dims)}] need {expected}.");

        return (data, dims);
    }

    private static float[][][] ParseFloat3DArray(JsonElement element)
    {
        var result = new List<float[][]>();
        foreach (var batch in element.EnumerateArray())
        {
            var batch2D = new List<float[]>();
            foreach (var row in batch.EnumerateArray())
            {
                var rowData = new List<float>();
                foreach (var val in row.EnumerateArray())
                {
                    rowData.Add(val.GetSingle());
                }
                batch2D.Add([.. rowData]);
            }
            result.Add([.. batch2D]);
        }
        return [.. result];
    }

    private static long[] ParseInt64Array(JsonElement element)
    {
        var result = new List<long>();
        foreach (var val in element.EnumerateArray())
        {
            result.Add(val.GetInt64());
        }
        return [.. result];
    }

    #endregion

    #region Speech Generation - Primary API

    /// <summary>
    /// Generates speech from text using the specified voice style.
    /// Long texts are automatically chunked and synthesized with natural pauses.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="voiceStyle">Voice style containing speaker embeddings</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="cancellationToken">Stops between denoising steps and text chunks.</param>
    /// <returns>Audio samples as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(
        string text, SupertonicConfig.VoiceStyle voiceStyle, SupertonicConfig.GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var parts = GenerateParts(text, voiceStyle, options, cancellationToken);
        var audio = new float[TotalLength(parts)];
        CopyParts(parts, audio);
        return audio;
    }

    /// <param name="text">Text to synthesize</param>
    /// <param name="voiceStylePath">Path to voice style JSON file</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="cancellationToken">Stops between denoising steps and text chunks.</param>
    /// <returns>Audio samples as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] GenerateSpeech(
        string text, string voiceStylePath, SupertonicConfig.GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var voiceStyle = LoadVoiceStyle(voiceStylePath);
        return GenerateSpeech(text, voiceStyle, options, cancellationToken);
    }

    #endregion

    #region Speech Generation - Pooled API (Advanced)

    /// <summary>
    /// Generates speech with pooled memory. The caller must dispose the returned IMemoryOwner.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="voiceStyle">Voice style containing speaker embeddings</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="cancellationToken">Stops between denoising steps and text chunks.</param>
    /// <returns>Pooled audio samples</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public IMemoryOwner<float> GenerateSpeechPooled(
        string text, SupertonicConfig.VoiceStyle voiceStyle, SupertonicConfig.GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var parts = GenerateParts(text, voiceStyle, options, cancellationToken);
        var length = TotalLength(parts);
        var buffer = ArrayPool<float>.Shared.Rent(length);
        CopyParts(parts, buffer);
        return new PooledFloatMemoryOwner(buffer, length);
    }

    /// <summary>
    /// Loads the voice style JSON at <paramref name="voiceStylePath"/> and generates speech with it
    /// into a pooled buffer. The caller disposes the result.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IMemoryOwner<float> GenerateSpeechPooled(
        string text, string voiceStylePath, SupertonicConfig.GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var voiceStyle = LoadVoiceStyle(voiceStylePath);
        return GenerateSpeechPooled(text, voiceStyle, options, cancellationToken);
    }

    private List<float[]> GenerateParts(
        string text, SupertonicConfig.VoiceStyle voiceStyle, SupertonicConfig.GenerationOptions? options,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        CheckSingleVoice(voiceStyle, nameof(voiceStyle));

        options ??= SupertonicConfig.GenerationOptions.Default;
        options.Validate();

        return [.. GenerateChunks(text, voiceStyle, options, cancellationToken)];
    }

    private static int TotalLength(List<float[]> parts) => checked((int)parts.Sum(part => (long)part.Length));

    private static void CopyParts(List<float[]> parts, float[] destination)
    {
        var offset = 0;
        foreach (var part in parts)
        {
            part.CopyTo(destination, offset);
            offset += part.Length;
        }
    }

    private void CheckSingleVoice(SupertonicConfig.VoiceStyle voiceStyle, string parameter)
    {
        CheckVoiceStyle(voiceStyle, parameter);
        if (voiceStyle.TtlShape[0] != 1)
            throw new ArgumentException("Single speaker synthesis only supports single voice style", parameter);
    }

    private void CheckVoiceStyle(SupertonicConfig.VoiceStyle voiceStyle, string parameter)
    {
        ArgumentNullException.ThrowIfNull(voiceStyle, parameter);
        voiceStyle.Validate();
        CheckStyleSize(_textEncSession, "style_ttl", voiceStyle.TtlShape, parameter);
        CheckStyleSize(_dpSession, "style_dp", voiceStyle.DpShape, parameter);
    }

    // Sizes the graph leaves dynamic are not checked.
    private static void CheckStyleSize(InferenceSession session, string input, long[] shape, string parameter)
    {
        var expected = session.InputMetadata[input].Dimensions;
        if (expected.Length != shape.Length
            || Enumerable.Range(1, shape.Length - 1).Any(i => expected[i] > 0 && expected[i] != shape[i]))
        {
            throw new ArgumentException(
                $"The model's {input} takes [batch, {string.Join(", ", expected.Skip(1))}], but the voice style has [{string.Join(", ", shape)}].",
                parameter);
        }
    }

    /// <summary>
    /// Synthesizes text chunks in turn, each cut to its predicted duration. Each chunk after the
    /// first starts with <see cref="SupertonicConfig.GenerationOptions.SilenceDuration"/> of silence.
    /// </summary>
    private IEnumerable<float[]> GenerateChunks(
        string text, SupertonicConfig.VoiceStyle voiceStyle, SupertonicConfig.GenerationOptions options, CancellationToken cancellationToken)
    {
        var textChunks = SupertonicTextChunker.ChunkText(text, options.MaxChunkLength);
        var random = CreateRandom(options);
        var silenceLength = (int)(options.SilenceDuration * SampleRate);

        for (var i = 0; i < textChunks.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var silence = i == 0 ? 0 : silenceLength;
            var (wav, _) = InferSingle(
                [textChunks[i]], voiceStyle, options.TotalSteps, options.Speed, random, silence,
                trim: true, cancellationToken);
            yield return wav;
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

    #endregion

    #region Batch Generation

    /// <summary>
    /// Generates speech from multiple texts. Batch mode does not support automatic text chunking.
    /// </summary>
    /// <param name="textList">List of texts to synthesize</param>
    /// <param name="voiceStyle">Voice style (must match batch size)</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <param name="cancellationToken">Stops between denoising steps.</param>
    /// <returns>
    /// The audio of all items padded to one length, [batch, length] row-major, and the duration of
    /// each in seconds. <see cref="ExtractBatchSegments"/> cuts the items apart.
    /// </returns>
    public (float[] wav, float[] duration) GenerateSpeechBatch(
        List<string> textList,
        SupertonicConfig.VoiceStyle voiceStyle,
        SupertonicConfig.GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (textList == null || textList.Count == 0)
            throw new ArgumentException("Text list cannot be null or empty", nameof(textList));

        CheckVoiceStyle(voiceStyle, nameof(voiceStyle));

        if (textList.Count != voiceStyle.TtlShape[0])
            throw new ArgumentException($"Number of texts ({textList.Count}) must match voice style batch size ({voiceStyle.TtlShape[0]})");

        options ??= SupertonicConfig.GenerationOptions.Default;
        options.Validate();

        return InferSingle(
            textList, voiceStyle, options.TotalSteps, options.Speed, CreateRandom(options), leadingSilence: 0,
            trim: false, cancellationToken);
    }

    /// <param name="batchWav">Combined audio from batch inference</param>
    /// <param name="durations">Duration of each segment in seconds</param>
    /// <returns>Array of individual audio segments</returns>
    public float[][] ExtractBatchSegments(float[] batchWav, float[] durations)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(batchWav);
        ArgumentNullException.ThrowIfNull(durations);
        if (durations.Length == 0)
            throw new ArgumentException("At least one duration is required.", nameof(durations));

        // The vocoder pads every item to the longest, so batchWav is [batch, rowLength] row-major.
        int bsz = durations.Length;
        if (batchWav.Length % bsz != 0)
            throw new ArgumentException(
                $"Batch audio length {batchWav.Length} is not a multiple of the batch size {bsz}.", nameof(batchWav));

        int segmentSize = batchWav.Length / bsz;
        var segments = new float[bsz][];

        for (int b = 0; b < bsz; b++)
        {
            if (!float.IsFinite(durations[b]) || durations[b] < 0)
                throw new ArgumentException($"Duration {b} is {durations[b]}; it must be a non-negative number.", nameof(durations));

            int wavLen = SpeechLength(durations[b], segmentSize);
            segments[b] = new float[wavLen];
            Array.Copy(batchWav, b * segmentSize, segments[b], 0, wavLen);
        }

        return segments;
    }

    // A duration can round past the vocoder output, which holds all the audio there is.
    private int SpeechLength(float duration, int available) =>
        (int)Math.Clamp((long)(SampleRate * duration), 0, available);

    #endregion

    #region ITextToSpeech

    /// <summary>
    /// Synthesizes speech. The voice comes from <see cref="SupertonicConfig.GenerationOptions.VoiceStyle"/>,
    /// then <see cref="SupertonicConfig.GenerationOptions.VoiceStylePath"/>, then the default voice
    /// (M1.json in a voice_styles folder inside or next to the model directory).
    /// </summary>
    public AudioResult Synthesize(string text, SupertonicConfig.GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (voiceStyle, resolved) = PrepareSynthesis(text, options);
        return new AudioResult(GenerateSpeech(text, voiceStyle, resolved, cancellationToken), SampleRate);
    }

    /// <summary>Streams one result per text chunk and uses the same voice resolution as Synthesize.</summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, SupertonicConfig.GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (voiceStyle, resolved) = PrepareSynthesis(text, options);
        return TtsStreaming.FromSynchronous(() => GenerateChunks(text, voiceStyle, resolved, cancellationToken), SampleRate, cancellationToken);
    }

    private (SupertonicConfig.VoiceStyle Voice, SupertonicConfig.GenerationOptions Options) PrepareSynthesis(
        string text, SupertonicConfig.GenerationOptions? options)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);

        options ??= SupertonicConfig.GenerationOptions.Default;
        options.Validate();
        var voiceStyle = options.VoiceStyle
            ?? (options.VoiceStylePath is { Length: > 0 } path ? LoadVoiceStyle(path) : GetDefaultVoiceStyle());
        CheckSingleVoice(voiceStyle, nameof(options));
        return (voiceStyle, options);
    }

    private SupertonicConfig.VoiceStyle GetDefaultVoiceStyle()
    {
        if (_defaultVoiceStyle is not null)
            return _defaultVoiceStyle;

        string[] directories =
        [
            Path.Combine(_modelDirectory, "voice_styles"),
            Path.Combine(_modelDirectory, "..", "voice_styles")
        ];
        foreach (var directory in directories)
        {
            if (!Directory.Exists(directory))
                continue;
            var preferred = Path.Combine(directory, "M1.json");
            var path = File.Exists(preferred)
                ? preferred
                : Directory.EnumerateFiles(directory, "*.json").OrderBy(p => p, StringComparer.OrdinalIgnoreCase).FirstOrDefault();
            if (path is not null)
                return _defaultVoiceStyle = LoadVoiceStyle(path);
        }

        throw new InvalidOperationException(
            $"No default Supertonic voice style was found in a voice_styles folder inside or next to '{_modelDirectory}'. " +
            "Set GenerationOptions.VoiceStyle or GenerationOptions.VoiceStylePath.");
    }

    #endregion

    #region Core Inference

    private static Random CreateRandom(SupertonicConfig.GenerationOptions options) =>
        options.Seed is int seed ? new Random(seed) : new Random();

    private static readonly string[] DurationInputs = ["text_ids", "style_dp", "text_mask"];
    private static readonly string[] DurationOutputs = ["duration"];
    private static readonly string[] TextEncoderInputs = ["text_ids", "style_ttl", "text_mask"];
    private static readonly string[] TextEncoderOutputs = ["text_emb"];
    private static readonly string[] VectorEstimatorInputs =
        ["noisy_latent", "text_emb", "style_ttl", "text_mask", "latent_mask", "total_step", "current_step"];
    private static readonly string[] VectorEstimatorOutputs = ["denoised_latent"];
    private static readonly string[] VocoderInputs = ["latent"];
    private static readonly string[] VocoderOutputs = ["wav_tts"];

    /// <summary>
    /// Runs duration prediction, text encoding, denoising, and the vocoder for one batch.
    /// Every input uses an OrtValue backed by a managed buffer reused across denoising steps.
    /// </summary>
    /// <param name="textList">One text per item of the batch.</param>
    /// <param name="style">Voice style with the same batch size.</param>
    /// <param name="totalStep">Number of denoising steps.</param>
    /// <param name="speed">Divides the predicted durations.</param>
    /// <param name="random">Source of the initial noise.</param>
    /// <param name="leadingSilence">Zero samples to put before the audio.</param>
    /// <param name="trim">Cuts the audio of a single item to its predicted duration.</param>
    /// <param name="cancellationToken">Checked before each model run.</param>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private (float[] wav, float[] duration) InferSingle(
        List<string> textList, SupertonicConfig.VoiceStyle style, int totalStep, float speed, Random random,
        int leadingSilence, bool trim, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int bsz = textList.Count;

        var (textIds, textMask) = _textProcessor.Process(textList);
        int textLength = textIds[0].Length;
        int textMaskLength = textMask[0][0].Length;

        using var runOptions = new RunOptions();
        using var textIdsValue = OrtValue.CreateTensorValueFromMemory(Flatten(textIds), [bsz, textLength]);
        using var textMaskValue = OrtValue.CreateTensorValueFromMemory(Flatten(textMask), [bsz, 1, textMaskLength]);
        using var styleTtlValue = OrtValue.CreateTensorValueFromMemory(style.Ttl, style.TtlShape);
        using var styleDpValue = OrtValue.CreateTensorValueFromMemory(style.Dp, style.DpShape);

        float[] duration;
        using (var dpOutputs = _dpSession.Run(runOptions, DurationInputs, [textIdsValue, styleDpValue, textMaskValue], DurationOutputs))
            duration = dpOutputs[0].GetTensorDataAsSpan<float>().ToArray();
        if (duration.Length != bsz)
            throw new InvalidOperationException($"The duration predictor returned {duration.Length} values for {bsz} texts.");

        for (int i = 0; i < duration.Length; i++)
        {
            duration[i] /= speed;
        }

        using var textEncOutputs = _textEncSession.Run(runOptions, TextEncoderInputs, [textIdsValue, styleTtlValue, textMaskValue], TextEncoderOutputs);
        var textEmb = textEncOutputs[0];

        var (xt, latentDim, latentLength, latentMask) = SampleNoisyLatent(duration, bsz, random);

        var totalStepArray = new float[bsz];
        Array.Fill(totalStepArray, totalStep);
        var currentStepArray = new float[bsz];

        // OrtValue pins these arrays, so updating xt and currentStepArray updates the inputs.
        using var latentValue = OrtValue.CreateTensorValueFromMemory(xt, [bsz, latentDim, latentLength]);
        using var latentMaskValue = OrtValue.CreateTensorValueFromMemory(latentMask, [bsz, 1, latentLength]);
        using var totalStepValue = OrtValue.CreateTensorValueFromMemory(totalStepArray, [bsz]);
        using var currentStepValue = OrtValue.CreateTensorValueFromMemory(currentStepArray, [bsz]);
        OrtValue[] vectorEstimatorInputs =
            [latentValue, textEmb, styleTtlValue, textMaskValue, latentMaskValue, totalStepValue, currentStepValue];

        for (int step = 0; step < totalStep; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Array.Fill(currentStepArray, step);
            using var vectorEstOutputs = _vectorEstSession.Run(runOptions, VectorEstimatorInputs, vectorEstimatorInputs, VectorEstimatorOutputs);
            var denoised = vectorEstOutputs[0].GetTensorDataAsSpan<float>();
            if (denoised.Length != xt.Length)
                throw new InvalidOperationException(
                    $"The vector estimator returned {denoised.Length} values for a latent of {xt.Length}.");
            denoised.CopyTo(xt);
        }

        cancellationToken.ThrowIfCancellationRequested();
        using var vocoderOutputs = _vocoderSession.Run(runOptions, VocoderInputs, [latentValue], VocoderOutputs);
        var vocoded = vocoderOutputs[0].GetTensorDataAsSpan<float>();
        if (vocoded.Length % bsz != 0)
            throw new InvalidOperationException($"The vocoder returned {vocoded.Length} samples for {bsz} texts.");
        if (trim)
            vocoded = vocoded[..SpeechLength(duration[0], vocoded.Length)];

        var wav = new float[leadingSilence + vocoded.Length];
        vocoded.CopyTo(wav.AsSpan(leadingSilence));
        return (wav, duration);
    }

    /// <summary>
    /// Samples masked Gaussian noise with layout [batch, latentDim, latentLength].
    /// This matches the reference implementation's value order so seeded output remains unchanged.
    /// </summary>
    private (float[] noisyLatent, int latentDim, int latentLength, float[] latentMask) SampleNoisyLatent(
        float[] duration, int bsz, Random random)
    {
        // The latent length and its mask both come from the whole sample counts.
        var wavLengths = duration.Select(d => (long)(d * SampleRate)).ToArray();
        var (latentMask, latentLen) = GetLatentMask(wavLengths);
        int latentDim = _config.LatentDim * _config.ChunkCompressFactor;

        var noisyLatent = new float[bsz * latentDim * latentLen];
        for (int i = 0; i < noisyLatent.Length; i++)
        {
            double u1 = 1.0 - random.NextDouble();
            double u2 = 1.0 - random.NextDouble();
            noisyLatent[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }

        for (int b = 0; b < bsz; b++)
        {
            var mask = latentMask.AsSpan(b * latentLen, latentLen);
            for (int d = 0; d < latentDim; d++)
            {
                var row = noisyLatent.AsSpan((b * latentDim + d) * latentLen, latentLen);
                for (int t = 0; t < latentLen; t++)
                    row[t] *= mask[t];
            }
        }

        return (noisyLatent, latentDim, latentLen, latentMask);
    }

    private (float[] Mask, int Length) GetLatentMask(long[] wavLengths)
    {
        int latentSize = _config.BaseChunkSize * _config.ChunkCompressFactor;
        var latentLengths = wavLengths.Select(len => (len + latentSize - 1) / latentSize).ToArray();
        return LengthToMask(latentLengths);
    }

    private static (float[] Mask, int Length) LengthToMask(long[] lengths, long maxLen = -1)
    {
        if (maxLen == -1)
        {
            maxLen = lengths.Max();
        }

        int length = checked((int)maxLen);
        var mask = new float[lengths.Length * length];
        for (int i = 0; i < lengths.Length; i++)
        {
            var valid = (int)Math.Clamp(lengths[i], 0, length);
            mask.AsSpan(i * length, valid).Fill(1.0f);
        }
        return (mask, length);
    }

    private static T[] Flatten<T>(T[][] rows)
    {
        var result = new T[rows.Sum(row => row.Length)];
        var offset = 0;
        foreach (var row in rows)
        {
            row.CopyTo(result, offset);
            offset += row.Length;
        }
        return result;
    }

    private static float[] Flatten(float[][][] array)
    {
        var result = new float[array.Sum(batch => batch.Sum(row => row.Length))];
        var offset = 0;
        foreach (var batch in array)
        {
            foreach (var row in batch)
            {
                row.CopyTo(result, offset);
                offset += row.Length;
            }
        }
        return result;
    }

    #endregion

    #region Utility Methods

    /// <param name="filename">Output path.</param>
    /// <param name="audioData">Mono samples.</param>
    /// <param name="sampleRate">Sample rate, or null for <see cref="SampleRate"/>.</param>
    public void WriteWavFile(string filename, float[] audioData, int? sampleRate = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        AudioFile.WriteWav(filename, audioData, sampleRate ?? SampleRate);
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases the managed resources when <paramref name="disposing"/> is true.
    /// </summary>
    /// <param name="disposing">True when called from <see cref="Dispose()"/>.</param>
    protected virtual void Dispose(bool disposing)
    {
        if (!_disposed)
        {
            if (disposing)
            {
                _dpSession?.Dispose();
                _textEncSession?.Dispose();
                _vectorEstSession?.Dispose();
                _vocoderSession?.Dispose();
                _sessionManager?.Dispose();
            }

            _disposed = true;
        }
    }

    /// <summary>
    /// Releases the model sessions.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion
}