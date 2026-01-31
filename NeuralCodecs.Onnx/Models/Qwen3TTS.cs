using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Native;
using NeuralCodecs.Onnx.Utils;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Qwen3-TTS Text-to-Speech model using ONNX Runtime.
/// Supports voice cloning via X-Vector only mode or In-Context Learning (ICL) mode.
/// 
/// The model consists of 9 ONNX components:
/// 1. text_project.onnx - Projects text tokens to talker hidden space
/// 2. codec_embed.onnx - Embeds codec token IDs
/// 3. code_predictor_embed.onnx - Embeds sub-codebook tokens by generation step
/// 4. speaker_encoder.onnx - Extracts speaker embedding from mel spectrogram
/// 5. talker_prefill.onnx - Initial prefill pass of talker transformer
/// 6. talker_decode.onnx - Autoregressive decode step with KV cache
/// 7. code_predictor.onnx - Predicts sub-codebook codes (1-15)
/// 8. tokenizer12hz_encode.onnx - Encodes audio to 16-codebook codes
/// 9. tokenizer12hz_decode.onnx - Decodes codes back to audio
/// </summary>
public partial class Qwen3TTS : INeuralCodec
{
    #region Fields

    // ONNX Sessions
    private readonly InferenceSession _textProjectSession;
    private readonly InferenceSession _codecEmbedSession;
    private readonly InferenceSession _codePredictorEmbedSession;
    private readonly InferenceSession _speakerEncoderSession;
    private readonly InferenceSession _talkerPrefillSession;
    private readonly InferenceSession _talkerDecodeSession;
    private readonly InferenceSession _codePredictorSession;
    private readonly InferenceSession _tokenizerEncodeSession;
    private readonly InferenceSession _tokenizerDecodeSession;

    // Configuration
    private readonly Qwen3TTSConfig _config;
    private readonly OnnxSessionManager? _sessionManager;
    private readonly Qwen3TTSTokenizer _textTokenizer;

    // Runtime state
    private readonly Random _random;
    private bool _disposed;

    // Constants
    private const int EncodeDownsampleRate = 1920;
    private const int DecodeUpsampleRate = 1920;
    private const int NumQuantizers = 16;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public IModelConfig Config => _config;

    /// <summary>
    /// Gets the audio sample rate (24000 Hz).
    /// </summary>
    public int SampleRate => _config.SampleRate;

    /// <summary>
    /// Gets the hidden dimension of the talker model.
    /// </summary>
    public int HiddenSize => _config.Talker.HiddenSize;

    /// <summary>
    /// Gets the number of codec codebook groups (16).
    /// </summary>
    public int NumCodeGroups => _config.Talker.NumCodeGroups;

    #endregion

    #region Constructor

    /// <summary>
    /// Initializes the Qwen3-TTS model.
    /// </summary>
    /// <param name="modelDirectory">Path to directory containing config.json, vocab.json, merges.txt.</param>
    /// <param name="onnxDirectory">Path to directory containing ONNX model files (or null to auto-detect).</param>
    /// <param name="useGpu">Whether to use GPU acceleration.</param>
    /// <param name="nativeDllPath">Optional path to qwen3_tts_rust.dll (auto-detected if null).</param>
    public Qwen3TTS(string modelDirectory, string? onnxDirectory = null, bool useGpu = false, string? nativeDllPath = null)
    {
        if (string.IsNullOrEmpty(modelDirectory))
            throw new ArgumentNullException(nameof(modelDirectory));

        if (!Directory.Exists(modelDirectory))
            throw new LoadException($"Model directory not found: {modelDirectory}", "Qwen3TTS", modelDirectory);

        try
        {
            // Initialize native library resolver
            InitializeNativeLibrary(nativeDllPath, onnxDirectory, modelDirectory);
            // Load configuration
            _config = LoadConfig(modelDirectory);
            _config.ModelPath = modelDirectory;

            // Determine ONNX directory
            onnxDirectory ??= Path.Combine(Path.GetDirectoryName(modelDirectory) ?? modelDirectory, _config.OnnxDirSuffix);
            if (!Directory.Exists(onnxDirectory))
            {
                throw new LoadException($"ONNX directory not found: {onnxDirectory}", "Qwen3TTS", onnxDirectory);
            }

            // Create session manager with options
            _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
            {
                Device = useGpu ? DeviceConfiguration.CUDA() : DeviceConfiguration.CPU
            });

            // Validate and load ONNX sessions
            var textProjectPath = Path.Combine(onnxDirectory, "text_project.onnx");
            var codecEmbedPath = Path.Combine(onnxDirectory, "codec_embed.onnx");
            var codePredictorEmbedPath = Path.Combine(onnxDirectory, "code_predictor_embed.onnx");
            var speakerEncoderPath = Path.Combine(onnxDirectory, "speaker_encoder.onnx");
            var talkerPrefillPath = Path.Combine(onnxDirectory, "talker_prefill.onnx");
            var talkerDecodePath = Path.Combine(onnxDirectory, "talker_decode.onnx");
            var codePredictorPath = Path.Combine(onnxDirectory, "code_predictor.onnx");
            var tokenizerEncodePath = Path.Combine(onnxDirectory, "tokenizer12hz_encode.onnx");
            var tokenizerDecodePath = Path.Combine(onnxDirectory, "tokenizer12hz_decode.onnx");

            ValidateModelFiles(
                textProjectPath, codecEmbedPath, codePredictorEmbedPath,
                speakerEncoderPath, talkerPrefillPath, talkerDecodePath,
                codePredictorPath, tokenizerEncodePath, tokenizerDecodePath);

            _textProjectSession = _sessionManager.CreateSession(textProjectPath);
            _codecEmbedSession = _sessionManager.CreateSession(codecEmbedPath);
            _codePredictorEmbedSession = _sessionManager.CreateSession(codePredictorEmbedPath);
            _speakerEncoderSession = _sessionManager.CreateSession(speakerEncoderPath);
            _talkerPrefillSession = _sessionManager.CreateSession(talkerPrefillPath);
            _talkerDecodeSession = _sessionManager.CreateSession(talkerDecodePath);
            _codePredictorSession = _sessionManager.CreateSession(codePredictorPath);
            _tokenizerEncodeSession = _sessionManager.CreateSession(tokenizerEncodePath);
            _tokenizerDecodeSession = _sessionManager.CreateSession(tokenizerDecodePath);

            // Initialize text tokenizer
            var vocabPath = Path.Combine(modelDirectory, "vocab.json");
            var mergesPath = Path.Combine(modelDirectory, "merges.txt");
            var tokenizerConfigPath = Path.Combine(modelDirectory, "tokenizer_config.json");

            ValidateModelFiles(vocabPath, mergesPath, tokenizerConfigPath);
            _textTokenizer = new Qwen3TTSTokenizer(vocabPath, mergesPath, tokenizerConfigPath);

            // Initialize random generator
            _random = new Random();
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load Qwen3-TTS model: {ex.Message}", ex, "Qwen3TTS", modelDirectory);
        }
    }

    private static Qwen3TTSConfig LoadConfig(string modelDirectory)
    {
        var configPath = Path.Combine(modelDirectory, "config.json");
        if (!File.Exists(configPath))
        {
            throw new FileNotFoundException($"config.json not found at {configPath}");
        }

        var json = File.ReadAllText(configPath);
        var config = JsonSerializer.Deserialize<Qwen3TTSConfig>(json, new JsonSerializerOptions
        {
            PropertyNameCaseInsensitive = true
        }) ?? new Qwen3TTSConfig();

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

    private static bool _nativeLibraryInitialized = false;
    private static readonly object _nativeInitLock = new();

    private static void InitializeNativeLibrary(string? explicitPath, string? onnxDirectory, string modelDirectory)
    {
        if (_nativeLibraryInitialized) return;

        lock (_nativeInitLock)
        {
            if (_nativeLibraryInitialized) return;

            // Try to find the DLL in various locations
            var searchPaths = new List<string>();

            // 1. Explicit path
            if (!string.IsNullOrEmpty(explicitPath))
            {
                searchPaths.Add(explicitPath);
            }

            // 2. Next to ONNX files (common distribution layout)
            if (!string.IsNullOrEmpty(onnxDirectory))
            {
                searchPaths.Add(Path.Combine(onnxDirectory, "qwen3_tts_rust.dll"));
                searchPaths.Add(Path.Combine(Path.GetDirectoryName(onnxDirectory) ?? onnxDirectory, "qwen3_tts_rust.dll"));
            }

            // 3. Next to model files
            searchPaths.Add(Path.Combine(modelDirectory, "qwen3_tts_rust.dll"));
            searchPaths.Add(Path.Combine(Path.GetDirectoryName(modelDirectory) ?? modelDirectory, "qwen3_tts_rust.dll"));

            // Find first existing path and set it
            foreach (var path in searchPaths)
            {
                if (File.Exists(path))
                {
                    Qwen3TTSNative.SetDllPath(path);
                    break;
                }
            }

            // Initialize the resolver
            Qwen3TTSNative.Initialize();
            _nativeLibraryInitialized = true;

            // Verify it can be loaded
            Qwen3TTSNative.EnsureLoaded();
        }
    }

    #endregion

    #region Public API - Speech Generation

    /// <summary>
    /// Generates speech from text using a reference audio for voice cloning.
    /// </summary>
    /// <param name="text">Text to synthesize.</param>
    /// <param name="referenceAudioPath">Path to reference audio WAV file.</param>
    /// <param name="referenceText">Transcript of reference audio (required for ICL mode).</param>
    /// <param name="options">Generation options (null for defaults).</param>
    /// <returns>Audio samples at 24kHz.</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(
        string text,
        string referenceAudioPath,
        string? referenceText = null,
        Qwen3TTSGenerationOptions? options = null)
    {
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (string.IsNullOrWhiteSpace(referenceAudioPath))
            throw new ArgumentException("Reference audio path is required", nameof(referenceAudioPath));

        options ??= Qwen3TTSGenerationOptions.Default;

        // Load and process reference audio
        var refAudio = Qwen3TTSAudio.ReadWav(referenceAudioPath, out var refSr);
        var voiceClonePrompt = CreateVoiceClonePrompt(refAudio, refSr, referenceText, options);

        return GenerateSpeechCore(text, voiceClonePrompt, options);
    }

    /// <summary>
    /// Generates speech from text using a pre-created voice clone prompt.
    /// </summary>
    /// <param name="text">Text to synthesize.</param>
    /// <param name="voiceClonePrompt">Voice clone prompt with speaker embedding and optional reference codes.</param>
    /// <param name="options">Generation options (null for defaults).</param>
    /// <returns>Audio samples at 24kHz.</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] GenerateSpeech(
        string text,
        VoiceClonePrompt voiceClonePrompt,
        Qwen3TTSGenerationOptions? options = null)
    {
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (voiceClonePrompt?.SpeakerEmbedding == null)
            throw new ArgumentNullException(nameof(voiceClonePrompt), "Voice clone prompt with speaker embedding is required");

        options ??= Qwen3TTSGenerationOptions.Default;
        return GenerateSpeechCore(text, voiceClonePrompt, options);
    }

    /// <summary>
    /// Generates speech asynchronously.
    /// </summary>
    public Task<float[]> GenerateSpeechAsync(
        string text,
        string referenceAudioPath,
        string? referenceText = null,
        Qwen3TTSGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        return Task.Run(() => GenerateSpeech(text, referenceAudioPath, referenceText, options), cancellationToken);
    }

    /// <summary>
    /// Generates speech asynchronously with voice clone prompt.
    /// </summary>
    public Task<float[]> GenerateSpeechAsync(
        string text,
        VoiceClonePrompt voiceClonePrompt,
        Qwen3TTSGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        return Task.Run(() => GenerateSpeech(text, voiceClonePrompt, options), cancellationToken);
    }

    /// <summary>
    /// Generates speech for multiple texts in batch, reusing the same voice.
    /// More efficient than calling GenerateSpeech multiple times.
    /// </summary>
    /// <param name="texts">Array of texts to synthesize.</param>
    /// <param name="voiceClonePrompt">Voice clone prompt with speaker embedding.</param>
    /// <param name="options">Generation options (null for defaults).</param>
    /// <returns>Array of audio samples at 24kHz, one per input text.</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[][] GenerateSpeechBatch(
        string[] texts,
        VoiceClonePrompt voiceClonePrompt,
        Qwen3TTSGenerationOptions? options = null)
    {
        if (texts == null || texts.Length == 0)
            throw new ArgumentException("Texts array cannot be null or empty", nameof(texts));

        if (voiceClonePrompt?.SpeakerEmbedding == null)
            throw new ArgumentNullException(nameof(voiceClonePrompt), "Voice clone prompt with speaker embedding is required");

        options ??= Qwen3TTSGenerationOptions.Default;

        var results = new float[texts.Length][];
        for (int i = 0; i < texts.Length; i++)
        {
            if (!string.IsNullOrWhiteSpace(texts[i]))
            {
                results[i] = GenerateSpeechCore(texts[i], voiceClonePrompt, options);
            }
            else
            {
                results[i] = Array.Empty<float>();
            }
        }

        return results;
    }

    /// <summary>
    /// Generates speech for multiple texts in batch asynchronously.
    /// </summary>
    /// <param name="texts">Array of texts to synthesize.</param>
    /// <param name="voiceClonePrompt">Voice clone prompt with speaker embedding.</param>
    /// <param name="options">Generation options (null for defaults).</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Array of audio samples at 24kHz, one per input text.</returns>
    public Task<float[][]> GenerateSpeechBatchAsync(
        string[] texts,
        VoiceClonePrompt voiceClonePrompt,
        Qwen3TTSGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        return Task.Run(() => GenerateSpeechBatch(texts, voiceClonePrompt, options), cancellationToken);
    }

    /// <summary>
    /// Generates speech for multiple texts in parallel, reusing the same voice.
    /// Useful when thread safety allows concurrent model inference.
    /// </summary>
    /// <param name="texts">Array of texts to synthesize.</param>
    /// <param name="voiceClonePrompt">Voice clone prompt with speaker embedding.</param>
    /// <param name="options">Generation options (null for defaults).</param>
    /// <param name="maxDegreeOfParallelism">Maximum concurrent operations (null = processor count).</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Array of audio samples at 24kHz, one per input text.</returns>
    public async Task<float[][]> GenerateSpeechParallelAsync(
        string[] texts,
        VoiceClonePrompt voiceClonePrompt,
        Qwen3TTSGenerationOptions? options = null,
        int? maxDegreeOfParallelism = null,
        CancellationToken cancellationToken = default)
    {
        if (texts == null || texts.Length == 0)
            throw new ArgumentException("Texts array cannot be null or empty", nameof(texts));

        if (voiceClonePrompt?.SpeakerEmbedding == null)
            throw new ArgumentNullException(nameof(voiceClonePrompt), "Voice clone prompt with speaker embedding is required");

        options ??= Qwen3TTSGenerationOptions.Default;

        var parallelOptions = new ParallelOptions
        {
            MaxDegreeOfParallelism = maxDegreeOfParallelism ?? Environment.ProcessorCount,
            CancellationToken = cancellationToken
        };

        var results = new float[texts.Length][];

        await Parallel.ForEachAsync(
            Enumerable.Range(0, texts.Length),
            parallelOptions,
            async (i, ct) =>
            {
                if (!string.IsNullOrWhiteSpace(texts[i]))
                {
                    results[i] = await Task.Run(() => GenerateSpeechCore(texts[i], voiceClonePrompt, options), ct);
                }
                else
                {
                    results[i] = Array.Empty<float>();
                }
            });

        return results;
    }

    #endregion

    #region Voice Clone Prompt Creation

    /// <summary>
    /// Creates a voice clone prompt from reference audio.
    /// Can be reused for multiple synthesis calls with the same voice.
    /// </summary>
    /// <param name="referenceAudioPath">Path to reference audio WAV file.</param>
    /// <param name="referenceText">Transcript of reference audio (required for ICL mode).</param>
    /// <param name="mode">Voice cloning mode.</param>
    /// <returns>Voice clone prompt for use in GenerateSpeech.</returns>
    public VoiceClonePrompt CreateVoiceClonePrompt(
        string referenceAudioPath,
        string? referenceText = null,
        VoiceCloneMode mode = VoiceCloneMode.InContextLearning)
    {
        var audio = Qwen3TTSAudio.ReadWav(referenceAudioPath, out var sampleRate);
        return CreateVoiceClonePrompt(audio, sampleRate, referenceText,
            new Qwen3TTSGenerationOptions { Language = "auto" }, mode);
    }

    /// <summary>
    /// Creates a voice clone prompt from audio samples.
    /// </summary>
    public VoiceClonePrompt CreateVoiceClonePrompt(
        float[] audio,
        int sampleRate,
        string? referenceText = null,
        Qwen3TTSGenerationOptions? options = null,
        VoiceCloneMode mode = VoiceCloneMode.InContextLearning)
    {
        options ??= Qwen3TTSGenerationOptions.Default;

        // If ICL mode but no reference text, fall back to X-Vector only
        if (mode == VoiceCloneMode.InContextLearning && string.IsNullOrWhiteSpace(referenceText))
        {
            mode = VoiceCloneMode.XVectorOnly;
        }

        // Extract speaker embedding
        var speakerEmbedding = ExtractSpeakerEmbedding(audio, sampleRate);

        // Encode reference audio to codes if ICL mode
        long[,]? refCodes = null;
        if (mode == VoiceCloneMode.InContextLearning)
        {
            refCodes = EncodeAudio(audio, sampleRate);
        }

        return new VoiceClonePrompt
        {
            SpeakerEmbedding = speakerEmbedding,
            RefCodes = refCodes,
            ReferenceText = referenceText,
            Mode = mode
        };
    }

    #endregion

    #region Speaker Embedding Extraction

    /// <summary>
    /// Extracts speaker embedding from audio samples.
    /// </summary>
    /// <param name="audio">Audio samples.</param>
    /// <param name="sampleRate">Sample rate of the audio.</param>
    /// <returns>Speaker embedding vector.</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] ExtractSpeakerEmbedding(float[] audio, int sampleRate)
    {
        // Resample to 24kHz if needed
        var targetSr = _config.SpeakerEncoder.SampleRate;
        if (sampleRate != targetSr)
        {
            audio = Qwen3TTSAudio.Resample(audio, sampleRate, targetSr);
        }

        // Compute mel spectrogram
        var melConfig = Qwen3TTSNative.MelConfig.FromSpeakerEncoderConfig(
            _config.SpeakerEncoder.SampleRate,
            _config.SpeakerEncoder.NFft,
            _config.SpeakerEncoder.HopSize,
            _config.SpeakerEncoder.WinSize,
            _config.SpeakerEncoder.NumMels,
            _config.SpeakerEncoder.FMin,
            _config.SpeakerEncoder.FMax);

        var mel = Qwen3TTSAudio.ComputeMel(audio, melConfig);

        // Transpose mel to [1, n_frames, n_mels] for speaker encoder
        var nMels = mel.GetLength(0);
        var nFrames = mel.GetLength(1);
        var melTensor = new DenseTensor<float>(new[] { 1, nFrames, nMels });

        for (int f = 0; f < nFrames; f++)
        {
            for (int m = 0; m < nMels; m++)
            {
                melTensor[0, f, m] = mel[m, f];
            }
        }

        // Run speaker encoder
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("mels", melTensor)
        };

        using var outputs = _speakerEncoderSession.Run(inputs);
        var embedding = outputs.First().AsTensor<float>();

        // Return flattened embedding
        return embedding.ToArray();
    }

    #endregion

    #region Audio Codec (12Hz Tokenizer)

    /// <summary>
    /// Encodes audio to 16-codebook codes using the 12Hz tokenizer.
    /// </summary>
    /// <param name="audio">Audio samples at 24kHz.</param>
    /// <param name="sampleRate">Sample rate (will resample if not 24kHz).</param>
    /// <returns>Audio codes [T, 16].</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public long[,] EncodeAudio(float[] audio, int sampleRate)
    {
        // Resample if needed
        if (sampleRate != SampleRate)
        {
            audio = Qwen3TTSAudio.Resample(audio, sampleRate, SampleRate);
        }

        // Prepare input tensors
        var inputValues = new DenseTensor<float>(new[] { 1, audio.Length });
        for (int i = 0; i < audio.Length; i++)
        {
            inputValues[0, i] = audio[i];
        }

        var paddingMask = new DenseTensor<long>(new[] { 1, audio.Length });
        for (int i = 0; i < audio.Length; i++)
        {
            paddingMask[0, i] = 1; // All valid
        }

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_values", inputValues),
            NamedOnnxValue.CreateFromTensor("padding_mask", paddingMask)
        };

        using var outputs = _tokenizerEncodeSession.Run(inputs);
        var audioCodes = outputs.First().AsTensor<long>();

        // Calculate output length
        var outputLen = (int)Math.Ceiling((double)audio.Length / EncodeDownsampleRate);

        // Copy to output array [T, 16]
        var result = new long[outputLen, NumQuantizers];
        for (int t = 0; t < outputLen; t++)
        {
            for (int q = 0; q < NumQuantizers; q++)
            {
                result[t, q] = audioCodes[0, t, q];
            }
        }

        return result;
    }

    /// <summary>
    /// Decodes audio codes back to waveform.
    /// </summary>
    /// <param name="audioCodes">Audio codes [T, 16].</param>
    /// <returns>Audio samples at 24kHz.</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public float[] DecodeAudio(long[,] audioCodes)
    {
        var seqLen = audioCodes.GetLength(0);

        // Prepare input tensor [1, T, 16]
        var codesTensor = new DenseTensor<long>(new[] { 1, seqLen, NumQuantizers });
        for (int t = 0; t < seqLen; t++)
        {
            for (int q = 0; q < NumQuantizers; q++)
            {
                codesTensor[0, t, q] = audioCodes[t, q];
            }
        }

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("audio_codes", codesTensor)
        };

        using var outputs = _tokenizerDecodeSession.Run(inputs);
        var audioValues = outputs.First().AsTensor<float>();

        // Calculate actual output length
        var targetLen = seqLen * DecodeUpsampleRate;
        var actualLen = Math.Min(targetLen, audioValues.Dimensions[1]);

        var result = new float[actualLen];
        for (int i = 0; i < actualLen; i++)
        {
            result[i] = audioValues[0, i];
        }

        return result;
    }

    #endregion

    #region Embedding Functions

    /// <summary>
    /// Projects text token IDs to hidden embeddings.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private DenseTensor<float> TextProject(long[] inputIds)
    {
        var inputTensor = new DenseTensor<long>(inputIds, new[] { 1, inputIds.Length });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputTensor)
        };

        using var outputs = _textProjectSession.Run(inputs);
        return outputs.First().AsTensor<float>().Clone() as DenseTensor<float>
            ?? throw new InvalidOperationException("Failed to get text projection output");
    }

    /// <summary>
    /// Embeds codec token IDs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private DenseTensor<float> CodecEmbed(long[] inputIds)
    {
        var inputTensor = new DenseTensor<long>(inputIds, new[] { 1, inputIds.Length });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputTensor)
        };

        using var outputs = _codecEmbedSession.Run(inputs);
        return outputs.First().AsTensor<float>().Clone() as DenseTensor<float>
            ?? throw new InvalidOperationException("Failed to get codec embedding output");
    }

    /// <summary>
    /// Embeds code predictor tokens by generation step.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private DenseTensor<float> CodePredictorEmbed(long[] inputIds, int generationStep)
    {
        var inputTensor = new DenseTensor<long>(inputIds, new[] { 1, inputIds.Length });
        var stepTensor = new DenseTensor<long>(new[] { (long)generationStep }, new[] { 1 });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputTensor),
            NamedOnnxValue.CreateFromTensor("generation_step", stepTensor)
        };

        using var outputs = _codePredictorEmbedSession.Run(inputs);
        return outputs.First().AsTensor<float>().Clone() as DenseTensor<float>
            ?? throw new InvalidOperationException("Failed to get code predictor embedding output");
    }

    #endregion

    #region Core Inference

    /// <summary>
    /// Core speech generation implementation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private float[] GenerateSpeechCore(
        string text,
        VoiceClonePrompt voiceClonePrompt,
        Qwen3TTSGenerationOptions options)
    {
        if (options.Verbose)
        {
            Console.WriteLine($"Generating speech for: \"{text.Substring(0, Math.Min(50, text.Length))}...\"");
            Console.WriteLine($"Mode: {voiceClonePrompt.Mode}");
        }

        // Build text prompt
        var inputText = Qwen3TTSAudio.BuildAssistantText(text);
        var inputIds = _textTokenizer.Encode(inputText);

        // Build reference prompt if ICL mode
        long[]? refIds = null;
        if (voiceClonePrompt.IsIclMode && !string.IsNullOrEmpty(voiceClonePrompt.ReferenceText))
        {
            var refText = Qwen3TTSAudio.BuildRefText(voiceClonePrompt.ReferenceText);
            refIds = _textTokenizer.Encode(refText);
        }

        // Build talker input embeddings
        var (talkerInputEmbeds, attentionMask, trailingTextHidden, ttsPadEmbed) =
            BuildTalkerInputs(inputIds, refIds, voiceClonePrompt, options.Language, options.NonStreamingMode);

        // Determine suppress tokens
        var vocabSize = _config.Talker.VocabSize;
        var eosTokenId = _config.Talker.CodecEosTokenId;
        var suppressTokens = Enumerable.Range(vocabSize - 1024, 1024)
            .Where(i => i != eosTokenId)
            .ToList();

        // Generate codes
        var (codesList, _) = GenerateCodes(
            talkerInputEmbeds,
            attentionMask,
            trailingTextHidden,
            ttsPadEmbed,
            options,
            eosTokenId,
            suppressTokens);

        if (codesList.Count == 0 || codesList[0].GetLength(0) == 0)
        {
            return Array.Empty<float>();
        }

        // Combine reference codes with generated codes for decoding
        var generatedCodes = codesList[0];
        long[,] codesToDecode;

        if (voiceClonePrompt.IsIclMode && voiceClonePrompt.RefCodes != null)
        {
            var refCodes = voiceClonePrompt.RefCodes;
            var refLen = refCodes.GetLength(0);
            var genLen = generatedCodes.GetLength(0);
            codesToDecode = new long[refLen + genLen, NumQuantizers];

            // Copy ref codes
            for (int t = 0; t < refLen; t++)
            {
                for (int q = 0; q < NumQuantizers; q++)
                {
                    codesToDecode[t, q] = refCodes[t, q];
                }
            }

            // Copy generated codes
            for (int t = 0; t < genLen; t++)
            {
                for (int q = 0; q < NumQuantizers; q++)
                {
                    codesToDecode[refLen + t, q] = generatedCodes[t, q];
                }
            }
        }
        else
        {
            codesToDecode = generatedCodes;
        }

        // Decode to audio
        var audio = DecodeAudio(codesToDecode);

        // Trim reference audio portion if ICL mode
        if (voiceClonePrompt.IsIclMode && voiceClonePrompt.RefCodes != null)
        {
            var refLen = voiceClonePrompt.RefCodes.GetLength(0);
            var totalLen = codesToDecode.GetLength(0);
            if (totalLen > 0)
            {
                var cutSamples = (int)((double)refLen / totalLen * audio.Length);
                audio = audio.Skip(cutSamples).ToArray();
            }
        }

        if (options.Verbose)
        {
            Console.WriteLine($"Generated {audio.Length} samples ({audio.Length / (float)SampleRate:F2}s at {SampleRate}Hz)");
        }

        return audio;
    }

    #endregion

    #region IDisposable

    /// <inheritdoc/>
    protected virtual void Dispose(bool disposing)
    {
        if (!_disposed)
        {
            if (disposing)
            {
                _textProjectSession?.Dispose();
                _codecEmbedSession?.Dispose();
                _codePredictorEmbedSession?.Dispose();
                _speakerEncoderSession?.Dispose();
                _talkerPrefillSession?.Dispose();
                _talkerDecodeSession?.Dispose();
                _codePredictorSession?.Dispose();
                _tokenizerEncodeSession?.Dispose();
                _tokenizerDecodeSession?.Dispose();
                _textTokenizer?.Dispose();
                _sessionManager?.Dispose();
            }

            _disposed = true;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion
}
