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
/// Supertonic Text-to-Speech model using ONNX Runtime.
/// Supertonic is a latent diffusion-based TTS model that uses iterative denoising
/// and a neural vocoder for high-quality speech synthesis.
/// 
/// The model consists of four components:
/// 1. Duration Predictor - predicts speech duration from text
/// 2. Text Encoder - encodes text into embeddings
/// 3. Vector Estimator - iteratively denoises latent vectors
/// 4. Vocoder - converts latent vectors to audio waveform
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

    /// <summary>
    /// Gets the sample rate of the generated audio.
    /// </summary>
    public int SampleRate => _config.SampleRate;

    /// <summary>
    /// Initializes the Supertonic TTS model.
    /// </summary>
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
        catch (Exception ex) when (ex is not LoadException)
        {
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

    /// <summary>
    /// Loads a voice style from a JSON file.
    /// </summary>
    /// <param name="voiceStylePath">Path to the voice style JSON file</param>
    /// <returns>Voice style containing TTL and DP embeddings</returns>
    public static SupertonicConfig.VoiceStyle LoadVoiceStyle(string voiceStylePath)
    {
        return LoadVoiceStyles(new List<string> { voiceStylePath });
    }

    /// <summary>
    /// Loads multiple voice styles from JSON files (for batch processing).
    /// </summary>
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

        var firstJson = File.ReadAllText(voiceStylePaths[0]);
        using var firstDoc = JsonDocument.Parse(firstJson);
        var firstRoot = firstDoc.RootElement;

        var ttlDims = ParseInt64Array(firstRoot.GetProperty("style_ttl").GetProperty("dims"));
        var dpDims = ParseInt64Array(firstRoot.GetProperty("style_dp").GetProperty("dims"));

        long ttlDim1 = ttlDims[1];
        long ttlDim2 = ttlDims[2];
        long dpDim1 = dpDims[1];
        long dpDim2 = dpDims[2];

        int ttlSize = (int)(bsz * ttlDim1 * ttlDim2);
        int dpSize = (int)(bsz * dpDim1 * dpDim2);
        var ttlFlat = new float[ttlSize];
        var dpFlat = new float[dpSize];

        for (int i = 0; i < bsz; i++)
        {
            var json = File.ReadAllText(voiceStylePaths[i]);
            using var doc = JsonDocument.Parse(json);
            var root = doc.RootElement;

            var ttlData3D = ParseFloat3DArray(root.GetProperty("style_ttl").GetProperty("data"));
            var ttlDataFlat = new List<float>();
            foreach (var batch in ttlData3D)
            {
                foreach (var row in batch)
                {
                    ttlDataFlat.AddRange(row);
                }
            }

            var dpData3D = ParseFloat3DArray(root.GetProperty("style_dp").GetProperty("data"));
            var dpDataFlat = new List<float>();
            foreach (var batch in dpData3D)
            {
                foreach (var row in batch)
                {
                    dpDataFlat.AddRange(row);
                }
            }

            int ttlOffset = (int)(i * ttlDim1 * ttlDim2);
            ttlDataFlat.CopyTo(ttlFlat, ttlOffset);

            int dpOffset = (int)(i * dpDim1 * dpDim2);
            dpDataFlat.CopyTo(dpFlat, dpOffset);
        }

        var ttlShape = new long[] { bsz, ttlDim1, ttlDim2 };
        var dpShape = new long[] { bsz, dpDim1, dpDim2 };

        return new SupertonicConfig.VoiceStyle(ttlFlat, ttlShape, dpFlat, dpShape);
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
                batch2D.Add(rowData.ToArray());
            }
            result.Add(batch2D.ToArray());
        }
        return result.ToArray();
    }

    private static long[] ParseInt64Array(JsonElement element)
    {
        var result = new List<long>();
        foreach (var val in element.EnumerateArray())
        {
            result.Add(val.GetInt64());
        }
        return result.ToArray();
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
    /// <returns>Audio samples as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(string text, SupertonicConfig.VoiceStyle voiceStyle, SupertonicConfig.GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var owner = GenerateSpeechPooled(text, voiceStyle, options);
        return owner.Memory.ToArray();
    }

    /// <summary>
    /// Generates speech from text using a voice style file (convenience overload).
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="voiceStylePath">Path to voice style JSON file</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Audio samples as float array</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float[] GenerateSpeech(string text, string voiceStylePath, SupertonicConfig.GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var voiceStyle = LoadVoiceStyle(voiceStylePath);
        return GenerateSpeech(text, voiceStyle, options);
    }

    #endregion

    #region Speech Generation - Pooled API (Advanced)

    /// <summary>
    /// Generates speech with pooled memory for zero-copy performance.
    /// Caller must dispose the returned IMemoryOwner.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="voiceStyle">Voice style containing speaker embeddings</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>IMemoryOwner containing audio samples - caller must dispose</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public IMemoryOwner<float> GenerateSpeechPooled(string text, SupertonicConfig.VoiceStyle voiceStyle, SupertonicConfig.GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (voiceStyle == null)
            throw new ArgumentNullException(nameof(voiceStyle));

        if (voiceStyle.TtlShape[0] != 1)
            throw new ArgumentException("Single speaker synthesis only supports single voice style", nameof(voiceStyle));

        options ??= SupertonicConfig.GenerationOptions.Default;

        var wavCat = new List<float>();
        foreach (var part in GenerateChunks(text, voiceStyle, options, CancellationToken.None))
            wavCat.AddRange(part);

        var buffer = ArrayPool<float>.Shared.Rent(wavCat.Count);
        wavCat.CopyTo(buffer);
        return new PooledFloatMemoryOwner(buffer, wavCat.Count);
    }

    /// <summary>
    /// Generates speech with pooled memory (string path overload).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public IMemoryOwner<float> GenerateSpeechPooled(string text, string voiceStylePath, SupertonicConfig.GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var voiceStyle = LoadVoiceStyle(voiceStylePath);
        return GenerateSpeechPooled(text, voiceStyle, options);
    }

    /// <summary>
    /// Synthesizes each text chunk in turn. Every chunk after the first starts with
    /// <see cref="SupertonicConfig.GenerationOptions.SilenceDuration"/> of silence, so the chunks
    /// concatenate to the same audio as the one-shot methods.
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
            var (wav, _) = InferSingle(new List<string> { textChunks[i] }, voiceStyle, options.TotalSteps, options.Speed, random);
            if (i == 0 || silenceLength == 0)
            {
                yield return wav;
                continue;
            }

            var withSilence = new float[silenceLength + wav.Length];
            wav.CopyTo(withSilence, silenceLength);
            yield return withSilence;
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

    #endregion

    #region Batch Generation

    /// <summary>
    /// Generates speech from multiple texts in batch mode.
    /// Note: Batch mode does not support automatic text chunking.
    /// </summary>
    /// <param name="textList">List of texts to synthesize</param>
    /// <param name="voiceStyle">Voice style (must match batch size)</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Tuple of audio samples and durations</returns>
    public (float[] wav, float[] duration) GenerateSpeechBatch(
        List<string> textList,
        SupertonicConfig.VoiceStyle voiceStyle,
        SupertonicConfig.GenerationOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (textList == null || textList.Count == 0)
            throw new ArgumentException("Text list cannot be null or empty", nameof(textList));

        if (voiceStyle == null)
            throw new ArgumentNullException(nameof(voiceStyle));

        if (textList.Count != voiceStyle.TtlShape[0])
            throw new ArgumentException($"Number of texts ({textList.Count}) must match voice style batch size ({voiceStyle.TtlShape[0]})");

        options ??= SupertonicConfig.GenerationOptions.Default;

        return InferSingle(textList, voiceStyle, options.TotalSteps, options.Speed, CreateRandom(options));
    }

    /// <summary>
    /// Extracts individual audio segments from a batch inference result.
    /// Use this to get separate audio for each text in a batch.
    /// </summary>
    /// <param name="batchWav">Combined audio from batch inference</param>
    /// <param name="durations">Duration of each segment in seconds</param>
    /// <returns>Array of individual audio segments</returns>
    public float[][] ExtractBatchSegments(float[] batchWav, float[] durations)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int bsz = durations.Length;
        var segments = new float[bsz][];
        int segmentSize = batchWav.Length / bsz;

        for (int b = 0; b < bsz; b++)
        {
            int wavLen = (int)(SampleRate * durations[b]);
            segments[b] = new float[wavLen];
            int sourceOffset = b * segmentSize;
            Array.Copy(batchWav, sourceOffset, segments[b], 0, Math.Min(wavLen, segmentSize));
        }

        return segments;
    }

    #endregion

    #region Async Generation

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
        var audio = new List<float>();
        foreach (var part in GenerateChunks(text, voiceStyle, resolved, cancellationToken))
            audio.AddRange(part);
        return new AudioResult(audio.ToArray(), SampleRate);
    }

    /// <summary>Streams one result per text chunk. The voice is chosen as in Synthesize.</summary>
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
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        options ??= SupertonicConfig.GenerationOptions.Default;
        var voiceStyle = options.VoiceStyle
            ?? (options.VoiceStylePath is { Length: > 0 } path ? LoadVoiceStyle(path) : GetDefaultVoiceStyle());
        if (voiceStyle.TtlShape[0] != 1)
            throw new ArgumentException("Single speaker synthesis only supports single voice style", nameof(options));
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
    /// Runs duration prediction, text encoding, the denoising loop and the vocoder for one batch.
    /// Every input is an OrtValue over a managed buffer that is reused across denoising steps.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private (float[] wav, float[] duration) InferSingle(List<string> textList, SupertonicConfig.VoiceStyle style, int totalStep, float speed, Random random)
    {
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

        for (int i = 0; i < duration.Length; i++)
        {
            duration[i] /= speed;
        }

        using var textEncOutputs = _textEncSession.Run(runOptions, TextEncoderInputs, [textIdsValue, styleTtlValue, textMaskValue], TextEncoderOutputs);
        var textEmb = textEncOutputs[0];

        var (xt, latentDim, latentLength, latentMask, latentMaskLength) = SampleNoisyLatent(duration, bsz, random);

        var totalStepArray = new float[bsz];
        Array.Fill(totalStepArray, totalStep);
        var currentStepArray = new float[bsz];

        // The OrtValues pin these arrays, so updating xt and currentStepArray in place updates the inputs.
        using var latentValue = OrtValue.CreateTensorValueFromMemory(xt, [bsz, latentDim, latentLength]);
        using var latentMaskValue = OrtValue.CreateTensorValueFromMemory(latentMask, [bsz, 1, latentMaskLength]);
        using var totalStepValue = OrtValue.CreateTensorValueFromMemory(totalStepArray, [bsz]);
        using var currentStepValue = OrtValue.CreateTensorValueFromMemory(currentStepArray, [bsz]);
        OrtValue[] vectorEstimatorInputs =
            [latentValue, textEmb, styleTtlValue, textMaskValue, latentMaskValue, totalStepValue, currentStepValue];

        for (int step = 0; step < totalStep; step++)
        {
            Array.Fill(currentStepArray, step);
            using var vectorEstOutputs = _vectorEstSession.Run(runOptions, VectorEstimatorInputs, vectorEstimatorInputs, VectorEstimatorOutputs);
            vectorEstOutputs[0].GetTensorDataAsSpan<float>()[..xt.Length].CopyTo(xt);
        }

        using var vocoderOutputs = _vocoderSession.Run(runOptions, VocoderInputs, [latentValue], VocoderOutputs);
        return (vocoderOutputs[0].GetTensorDataAsSpan<float>().ToArray(), duration);
    }

    /// <summary>
    /// Samples masked Gaussian noise with layout [batch, latentDim, latentLength], drawing values in the
    /// same order as the reference implementation so seeded output is unchanged.
    /// </summary>
    private (float[] noisyLatent, int latentDim, int latentLength, float[] latentMask, int latentMaskLength) SampleNoisyLatent(
        float[] duration, int bsz, Random random)
    {
        float wavLenMax = duration.Max() * SampleRate;
        var wavLengths = duration.Select(d => (long)(d * SampleRate)).ToArray();
        int chunkSize = _config.BaseChunkSize * _config.ChunkCompressFactor;
        int latentLen = (int)((wavLenMax + chunkSize - 1) / chunkSize);
        int latentDim = _config.LatentDim * _config.ChunkCompressFactor;

        var noisyLatent = new float[bsz * latentDim * latentLen];
        for (int i = 0; i < noisyLatent.Length; i++)
        {
            double u1 = 1.0 - random.NextDouble();
            double u2 = 1.0 - random.NextDouble();
            noisyLatent[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }

        var (latentMask, maskLength) = GetLatentMask(wavLengths);
        if (maskLength < latentLen)
            throw new InvalidOperationException($"Latent mask length {maskLength} is shorter than the latent length {latentLen}.");

        for (int b = 0; b < bsz; b++)
        {
            var mask = latentMask.AsSpan(b * maskLength, latentLen);
            for (int d = 0; d < latentDim; d++)
            {
                var row = noisyLatent.AsSpan((b * latentDim + d) * latentLen, latentLen);
                for (int t = 0; t < latentLen; t++)
                    row[t] *= mask[t];
            }
        }

        return (noisyLatent, latentDim, latentLen, latentMask, maskLength);
    }

    /// <summary>Builds the [batch, 1, maxLength] latent mask, flattened.</summary>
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

    /// <summary>
    /// Writes audio data to a 16-bit PCM WAV file.
    /// </summary>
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

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }
}

#endregion