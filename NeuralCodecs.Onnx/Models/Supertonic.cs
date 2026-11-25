using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Supertonic;
using NeuralCodecs.Onnx.Utils;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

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
public class Supertonic : INeuralCodec, ITextToSpeech<SupertonicConfig.GenerationOptions>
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
        var (voiceStyle, resolved) = PrepareSynthesis(text, options);
        var audio = new List<float>();
        foreach (var part in GenerateChunks(text, voiceStyle, resolved, cancellationToken))
            audio.AddRange(part);
        return new AudioResult(audio.ToArray(), SampleRate);
    }

    /// <summary>Streams one result per text chunk. The voice is chosen as in Synthesize.</summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, SupertonicConfig.GenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private (float[] wav, float[] duration) InferSingle(List<string> textList, SupertonicConfig.VoiceStyle style, int totalStep, float speed, Random random)
    {
        int bsz = textList.Count;

        var (textIds, textMask) = _textProcessor.Process(textList);
        var textIdsShape = new long[] { bsz, textIds[0].Length };
        var textMaskShape = new long[] { bsz, 1, textMask[0][0].Length };

        var textIdsTensor = IntArrayToTensor(textIds, textIdsShape);
        var textMaskTensor = ArrayToTensor(textMask, textMaskShape);

        var styleTtlTensor = new DenseTensor<float>(style.Ttl, style.TtlShape.Select(x => (int)x).ToArray());
        var styleDpTensor = new DenseTensor<float>(style.Dp, style.DpShape.Select(x => (int)x).ToArray());

        var dpInputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("text_ids", textIdsTensor),
            NamedOnnxValue.CreateFromTensor("style_dp", styleDpTensor),
            NamedOnnxValue.CreateFromTensor("text_mask", textMaskTensor)
        };
        using var dpOutputs = _dpSession.Run(dpInputs);
        var durOnnx = dpOutputs.First(o => o.Name == "duration").AsTensor<float>().ToArray();

        for (int i = 0; i < durOnnx.Length; i++)
        {
            durOnnx[i] /= speed;
        }

        var textEncInputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("text_ids", textIdsTensor),
            NamedOnnxValue.CreateFromTensor("style_ttl", styleTtlTensor),
            NamedOnnxValue.CreateFromTensor("text_mask", textMaskTensor)
        };
        using var textEncOutputs = _textEncSession.Run(textEncInputs);
        var textEmbTensor = textEncOutputs.First(o => o.Name == "text_emb").AsTensor<float>();

        var (xt, latentMask) = SampleNoisyLatent(durOnnx, bsz, random);
        var latentShape = new long[] { bsz, xt[0].Length, xt[0][0].Length };
        var latentMaskShape = new long[] { bsz, 1, latentMask[0][0].Length };

        var totalStepArray = Enumerable.Repeat((float)totalStep, bsz).ToArray();

        for (int step = 0; step < totalStep; step++)
        {
            var currentStepArray = Enumerable.Repeat((float)step, bsz).ToArray();

            var vectorEstInputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("noisy_latent", ArrayToTensor(xt, latentShape)),
                NamedOnnxValue.CreateFromTensor("text_emb", textEmbTensor),
                NamedOnnxValue.CreateFromTensor("style_ttl", styleTtlTensor),
                NamedOnnxValue.CreateFromTensor("text_mask", textMaskTensor),
                NamedOnnxValue.CreateFromTensor("latent_mask", ArrayToTensor(latentMask, latentMaskShape)),
                NamedOnnxValue.CreateFromTensor("total_step", new DenseTensor<float>(totalStepArray, new int[] { bsz })),
                NamedOnnxValue.CreateFromTensor("current_step", new DenseTensor<float>(currentStepArray, new int[] { bsz }))
            };

            using var vectorEstOutputs = _vectorEstSession.Run(vectorEstInputs);
            var denoisedLatent = vectorEstOutputs.First(o => o.Name == "denoised_latent").AsTensor<float>();

            int idx = 0;
            for (int b = 0; b < bsz; b++)
            {
                for (int d = 0; d < xt[b].Length; d++)
                {
                    for (int t = 0; t < xt[b][d].Length; t++)
                    {
                        xt[b][d][t] = denoisedLatent.GetValue(idx++);
                    }
                }
            }
        }

        var vocoderInputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("latent", ArrayToTensor(xt, latentShape))
        };
        using var vocoderOutputs = _vocoderSession.Run(vocoderInputs);
        var wavTensor = vocoderOutputs.First(o => o.Name == "wav_tts").AsTensor<float>();

        return (wavTensor.ToArray(), durOnnx);
    }

    private (float[][][] noisyLatent, float[][][] latentMask) SampleNoisyLatent(float[] duration, int bsz, Random random)
    {
        float wavLenMax = duration.Max() * SampleRate;
        var wavLengths = duration.Select(d => (long)(d * SampleRate)).ToArray();
        int chunkSize = _config.BaseChunkSize * _config.ChunkCompressFactor;
        int latentLen = (int)((wavLenMax + chunkSize - 1) / chunkSize);
        int latentDim = _config.LatentDim * _config.ChunkCompressFactor;

        var noisyLatent = new float[bsz][][];
        for (int b = 0; b < bsz; b++)
        {
            noisyLatent[b] = new float[latentDim][];
            for (int d = 0; d < latentDim; d++)
            {
                noisyLatent[b][d] = new float[latentLen];
                for (int t = 0; t < latentLen; t++)
                {
                    double u1 = 1.0 - random.NextDouble();
                    double u2 = 1.0 - random.NextDouble();
                    noisyLatent[b][d][t] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
                }
            }
        }

        var latentMask = GetLatentMask(wavLengths);

        for (int b = 0; b < bsz; b++)
        {
            for (int d = 0; d < latentDim; d++)
            {
                for (int t = 0; t < latentLen; t++)
                {
                    noisyLatent[b][d][t] *= latentMask[b][0][t];
                }
            }
        }

        return (noisyLatent, latentMask);
    }

    private float[][][] GetLatentMask(long[] wavLengths)
    {
        int latentSize = _config.BaseChunkSize * _config.ChunkCompressFactor;
        var latentLengths = wavLengths.Select(len => (len + latentSize - 1) / latentSize).ToArray();
        return LengthToMask(latentLengths);
    }

    private static float[][][] LengthToMask(long[] lengths, long maxLen = -1)
    {
        if (maxLen == -1)
        {
            maxLen = lengths.Max();
        }

        var mask = new float[lengths.Length][][];
        for (int i = 0; i < lengths.Length; i++)
        {
            mask[i] = new float[1][];
            mask[i][0] = new float[maxLen];
            for (int j = 0; j < maxLen; j++)
            {
                mask[i][0][j] = j < lengths[i] ? 1.0f : 0.0f;
            }
        }
        return mask;
    }

    private static DenseTensor<float> ArrayToTensor(float[][][] array, long[] dims)
    {
        var flat = new List<float>();
        foreach (var batch in array)
        {
            foreach (var row in batch)
            {
                flat.AddRange(row);
            }
        }
        return new DenseTensor<float>(flat.ToArray(), dims.Select(x => (int)x).ToArray());
    }

    private static DenseTensor<long> IntArrayToTensor(long[][] array, long[] dims)
    {
        var flat = new List<long>();
        foreach (var row in array)
        {
            flat.AddRange(row);
        }
        return new DenseTensor<long>(flat.ToArray(), dims.Select(x => (int)x).ToArray());
    }

    #endregion

    #region Utility Methods

    /// <summary>
    /// Writes audio data to a WAV file.
    /// </summary>
    public void WriteWavFile(string filename, float[] audioData, int? sampleRate = null)
    {
        sampleRate ??= SampleRate;
        WriteWavFileStatic(filename, audioData, sampleRate.Value);
    }

    /// <summary>
    /// Writes audio data to a WAV file (static version).
    /// </summary>
    public static void WriteWavFileStatic(string filename, float[] audioData, int sampleRate)
    {
        using var writer = new BinaryWriter(File.Open(filename, FileMode.Create));

        int numChannels = 1;
        int bitsPerSample = 16;
        int byteRate = sampleRate * numChannels * bitsPerSample / 8;
        short blockAlign = (short)(numChannels * bitsPerSample / 8);
        int dataSize = audioData.Length * bitsPerSample / 8;

        writer.Write(Encoding.ASCII.GetBytes("RIFF"));
        writer.Write(36 + dataSize);
        writer.Write(Encoding.ASCII.GetBytes("WAVE"));
        writer.Write(Encoding.ASCII.GetBytes("fmt "));
        writer.Write(16);
        writer.Write((short)1);
        writer.Write((short)numChannels);
        writer.Write(sampleRate);
        writer.Write(byteRate);
        writer.Write(blockAlign);
        writer.Write((short)bitsPerSample);

        writer.Write(Encoding.ASCII.GetBytes("data"));
        writer.Write(dataSize);

        foreach (var sample in audioData)
        {
            float clamped = Math.Max(-1.0f, Math.Min(1.0f, sample));
            short intSample = (short)(clamped * 32767);
            writer.Write(intSample);
        }
    }

    /// <summary>
    /// Sanitizes a filename by replacing invalid characters.
    /// </summary>
    public static string SanitizeFilename(string text, int maxLen = 20)
    {
        var result = new StringBuilder();
        int count = 0;
        foreach (char c in text)
        {
            if (count >= maxLen) break;
            if (char.IsLetterOrDigit(c))
            {
                result.Append(c);
            }
            else
            {
                result.Append('_');
            }
            count++;
        }
        return result.ToString();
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