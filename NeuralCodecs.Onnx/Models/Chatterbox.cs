using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Chatterbox;
using NeuralCodecs.Onnx.Utils;
using static NeuralCodecs.Onnx.Config.ChatterboxConfig;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Chatterbox TTS model - faithful port of Python reference implementation
/// </summary>
public class Chatterbox : INeuralCodec
{
    private InferenceSession? _speechEncoderSession;
    private InferenceSession? _embedTokensSession;
    private InferenceSession? _languageModelSession;
    private InferenceSession? _conditionalDecoderSession;

    private readonly OnnxSessionManager _sessionManager;
    private readonly ChatterboxTokenizer? _tokenizer;
    private readonly ChatterboxConfig _config;
    private readonly bool _ownsSessions;
    private readonly bool _ownsTokenizer;

    private readonly string _speechEncoderPath;
    private readonly string _embedTokensPath;
    private readonly string _languageModelPath;
    private readonly string _conditionalDecoderPath;

    private readonly object _lockObject = new();
    private readonly Random _random = new();
    private bool _disposed = false;
    private string _modelDirectory;

    public IModelConfig Config => _config;
    public ModelVersion Version => _config.MVersion;
    public bool IsTurbo => _config.MVersion == ModelVersion.Turbo;

    public Chatterbox(string modelDirectory, bool useGpu = true)
    {
        if (string.IsNullOrEmpty(modelDirectory))
            throw new ArgumentNullException(nameof(modelDirectory));

        if (!Directory.Exists(modelDirectory))
            throw new LoadException($"Model directory not found: {modelDirectory}", "Chatterbox", modelDirectory);

        try
        {
            _config = ChatterboxConfig.LoadFromDirectory(modelDirectory);
            _modelDirectory = modelDirectory;

            var onnxDir = Path.Combine(modelDirectory, "onnx");
            _speechEncoderPath = Path.Combine(onnxDir, "speech_encoder.onnx");
            _embedTokensPath = Path.Combine(onnxDir, "embed_tokens.onnx");
            _languageModelPath = Path.Combine(onnxDir, "language_model.onnx");
            _conditionalDecoderPath = Path.Combine(onnxDir, "conditional_decoder.onnx");

            ValidateModelFiles();

            var deviceConfig = useGpu ? DeviceConfiguration.CUDA(0) : DeviceConfiguration.CPU;
            _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
            {
                Device = deviceConfig,
                OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                EnableMemoryPattern = true,
                IntraOpNumThreads = Environment.ProcessorCount
            });

            _ownsSessions = true;
            _ownsTokenizer = true;

            _speechEncoderSession = _sessionManager.CreateSession(_speechEncoderPath);
            _embedTokensSession = _sessionManager.CreateSession(_embedTokensPath);
            _languageModelSession = _sessionManager.CreateSession(_languageModelPath);
            _conditionalDecoderSession = _sessionManager.CreateSession(_conditionalDecoderPath);

            _tokenizer = InitializeTokenizer(modelDirectory);
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load Chatterbox model: {ex.Message}", ex, "Chatterbox", modelDirectory);
        }
    }

    public Chatterbox(
        InferenceSession speechEncoder,
        InferenceSession embedTokens,
        InferenceSession languageModel,
        InferenceSession conditionalDecoder,
        ChatterboxTokenizer? tokenizer,
        ChatterboxConfig config,
        bool ownsSessions = true,
        bool ownsTokenizer = true)
    {
        _speechEncoderSession = speechEncoder ?? throw new ArgumentNullException(nameof(speechEncoder));
        _embedTokensSession = embedTokens ?? throw new ArgumentNullException(nameof(embedTokens));
        _languageModelSession = languageModel ?? throw new ArgumentNullException(nameof(languageModel));
        _conditionalDecoderSession = conditionalDecoder ?? throw new ArgumentNullException(nameof(conditionalDecoder));
        _tokenizer = tokenizer;
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _ownsSessions = ownsSessions;
        _ownsTokenizer = ownsTokenizer;

        _speechEncoderPath = string.Empty;
        _embedTokensPath = string.Empty;
        _languageModelPath = string.Empty;
        _conditionalDecoderPath = string.Empty;
        _sessionManager = null!;
    }

    private void ValidateModelFiles()
    {
        var requiredFiles = new[] { _speechEncoderPath, _embedTokensPath, _languageModelPath, _conditionalDecoderPath };
        var missingFiles = requiredFiles.Where(file => !File.Exists(file)).ToArray();

        if (missingFiles.Any())
            throw new FileNotFoundException($"Missing required model files: {string.Join(", ", missingFiles)}");
    }

    private ChatterboxTokenizer? InitializeTokenizer(string modelDirectory)
    {
        var tokenizerPath = Path.Combine(modelDirectory, "tokenizer.json");
        if (File.Exists(tokenizerPath))
        {
            try
            {
                return new ChatterboxTokenizer(tokenizerPath);
            }
            catch
            {
                return null;
            }
        }
        return null;
    }

    #region Speech Generation

    public Task<float[]> GenerateSpeechAsync(
        string text,
        string? targetVoicePath = null,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        ObjectDisposedException.ThrowIf(_disposed, this);

        options ??= IsTurbo ? GenerationOptions.Turbo : GenerationOptions.Default;

        return Task.Run(() => GenerateSpeechCore(text, targetVoicePath, options, cancellationToken), cancellationToken);
    }

    public float[] GenerateSpeech(
        string text,
        string? targetVoicePath = null,
        GenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        ObjectDisposedException.ThrowIf(_disposed, this);

        options ??= IsTurbo ? GenerationOptions.Turbo : GenerationOptions.Default;

        return GenerateSpeechCore(text, targetVoicePath, options, cancellationToken);
    }

    private float[] GenerateSpeechCore(
        string text,
        string? targetVoicePath,
        GenerationOptions options,
        CancellationToken cancellationToken)
    {
        try
        {
            var audioValues = LoadTargetVoice(targetVoicePath, options);
            var (speechTokens, speakerEmbeddings, speakerFeatures) =
                ExecuteTextToAudioInference(text, audioValues, options, cancellationToken);
            return DecodeToAudio(speechTokens, speakerEmbeddings, speakerFeatures, options);
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException($"Error during speech generation: {ex.Message}", "Chatterbox", CodecOperation.Encoding, innerException: ex);
        }
    }

    #endregion

    #region Core Inference Pipeline

    // output confirmed same as python
    private float[,] LoadTargetVoice(string? targetVoicePath, GenerationOptions options)
    {
        if (string.IsNullOrEmpty(targetVoicePath))
        {
            targetVoicePath = Path.Combine(_modelDirectory, "default_voice.wav");
        }

        if (!File.Exists(targetVoicePath))
        {
            throw new FileNotFoundException($"Target voice file not found: {targetVoicePath}");
        }

        // Load audio using NAudio (similar to librosa.load in Python)
        using var audioFile = new NAudio.Wave.AudioFileReader(targetVoicePath);

        // Resample to target sample rate if needed (librosa.load(path, sr=24000))
        NAudio.Wave.ISampleProvider sampleProvider = audioFile;

        if (audioFile.WaveFormat.SampleRate != _config.SampleRate)
        {
            var resampler = new NAudio.Wave.SampleProviders.WdlResamplingSampleProvider(
                audioFile, _config.SampleRate);
            sampleProvider = resampler;
        }

        // Convert to mono if stereo (librosa loads as mono by default)
        if (sampleProvider.WaveFormat.Channels > 1)
        {
            sampleProvider = new NAudio.Wave.SampleProviders.StereoToMonoSampleProvider(sampleProvider);
        }

        // Read all samples
        var samples = new List<float>();
        var buffer = new float[4096];
        int samplesRead;

        while ((samplesRead = sampleProvider.Read(buffer, 0, buffer.Length)) > 0)
        {
            for (int i = 0; i < samplesRead; i++)
            {
                samples.Add(buffer[i]);
            }
        }
        // Convert to 2D array with shape [1, samples] (equivalent to audio_values[np.newaxis, :])
        var audioValues = new float[1, samples.Count];
        for (int i = 0; i < samples.Count; i++)
        {
            audioValues[0, i] = samples[i];
        }
        if (audioValues.GetLength(1) == 0)
        {
            throw new CodecException("Loaded audio file is empty", "Chatterbox", CodecOperation.Encoding);
        }
        return audioValues;
    }

    /// <summary>
    /// Main inference loop - matches Python reference exactly
    /// </summary>
    private (long[,] speechTokens, float[,] speakerEmbeddings, float[,,] speakerFeatures)
        ExecuteTextToAudioInference(
            string text,
            float[,] audioValues,
            GenerationOptions options,
            CancellationToken cancellationToken)
    {
        if (_tokenizer == null)
            throw new InvalidOperationException("Tokenizer not initialized");

        // Prepare text input
        var inputIds = _tokenizer.EncodeToTensor(text, addBosToken: true, addEosToken: false);

        // Initialize generation
        var repetitionPenaltyProcessor = new RepetitionPenaltyLogitsProcessor(options.RepetitionPenalty);
        var generateTokens = new long[,] { { _config.StartSpeechToken } };

        // Cached values
        float[,,]? condEmb = null;
        long[,]? promptToken = null;
        float[,]? speakerEmbeddings = null;
        float[,,]? speakerFeatures = null;
        Dictionary<string, OrtValue>? pastKeyValues = null;
        long[,]? attentionMask = null;
        long[,]? positionIds = null;

        // Generation loop
        for (int i = 0; i < options.MaxNewTokens; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            // Get embeddings for current input_ids
            float[,,] inputsEmbeds;
            if (IsTurbo)
            {
                // Turbo: simple embedding lookup
                inputsEmbeds = RunEmbedTokens(inputIds);
            }
            else
            {
                // Standard: embedding with position_ids and exaggeration
                var posIds = i == 0 ? CalculatePositionIds(inputIds) : CreatePositionIdsSingle(i + 1);
                inputsEmbeds = RunEmbedTokensStandard(inputIds, posIds, options.Exaggeration);
            }

            // First iteration: encode speech and concatenate
            if (i == 0)
            {
                var (cond, prompt, embed, feat) = RunSpeechEncoder(audioValues);
                condEmb = cond;
                promptToken = prompt;
                speakerEmbeddings = embed;
                speakerFeatures = feat;

                // Concatenate conditioning with text embeddings
                inputsEmbeds = ConcatenateAlongDim1(condEmb, inputsEmbeds);

                // Initialize KV cache and attention mask
                var batchSize = inputsEmbeds.GetLength(0);
                var seqLen = inputsEmbeds.GetLength(1);
                pastKeyValues = InitializeKVCache(batchSize);
                attentionMask = CreateOnes(batchSize, seqLen);

                // Initialize position_ids for Turbo
                if (IsTurbo)
                {
                    positionIds = CreateArange(batchSize, seqLen);
                }
            }

            // Run language model
            var (logits, presentKV) = RunLanguageModel(inputsEmbeds, attentionMask!, pastKeyValues!, positionIds);

            // Extract last token logits
            var lastLogits = ExtractLastToken(logits);

            // Apply repetition penalty
            lastLogits = ApplyRepetitionPenalty(repetitionPenaltyProcessor, generateTokens, lastLogits);

            // Sample next token
            long nextToken;
            if (IsTurbo)
            {
                // Turbo: apply temperature/top-k/top-p sampling
                lastLogits = ApplyTemperature(lastLogits, options.Temperature);
                lastLogits = ApplyTopK(lastLogits, options.TopK);
                lastLogits = ApplyTopP(lastLogits, options.TopP);
                nextToken = SampleMultinomial(lastLogits);
            }
            else
            {
                // Standard: greedy
                nextToken = ArgMax(lastLogits);
            }

            // Append to generated tokens
            generateTokens = AppendTokenToSequence(generateTokens, nextToken);

            // Check for stop token
            if (nextToken == _config.StopSpeechToken)
                break;

            // Update for next iteration
            inputIds = new long[,] { { nextToken } };
            attentionMask = AppendOnes(attentionMask!, 1);

            if (IsTurbo)
            {
                positionIds = IncrementLastPosition(positionIds!);
            }

            // Update KV cache
            DisposeKVCache(pastKeyValues!);
            pastKeyValues = presentKV;
        }

        // Cleanup
        DisposeKVCache(pastKeyValues!);

        // DEBUG: Log generation results
        Console.WriteLine($"[DEBUG] Generation loop completed:");
        Console.WriteLine($"  - generateTokens shape: [{generateTokens.GetLength(0)}, {generateTokens.GetLength(1)}]");
        Console.WriteLine($"  - First 10 tokens: [{string.Join(", ", Enumerable.Range(0, Math.Min(10, generateTokens.GetLength(1))).Select(j => generateTokens[0, j]))}]");
        Console.WriteLine($"  - Last 10 tokens: [{string.Join(", ", Enumerable.Range(Math.Max(0, generateTokens.GetLength(1) - 10), Math.Min(10, generateTokens.GetLength(1))).Select(j => generateTokens[0, j]))}]");
        Console.WriteLine($"  - promptToken shape: [{promptToken!.GetLength(0)}, {promptToken.GetLength(1)}]");

        // Extract speech tokens
        var speechTokens = ExtractSpeechTokens(generateTokens, promptToken!);

        Console.WriteLine($"  - speechTokens after ExtractSpeechTokens: [{speechTokens.GetLength(0)}, {speechTokens.GetLength(1)}]");

        // Post-process for Turbo
        if (IsTurbo)
        {
            speechTokens = FilterOutOfVocabTokens(speechTokens);
            Console.WriteLine($"  - speechTokens after FilterOutOfVocabTokens: [{speechTokens.GetLength(0)}, {speechTokens.GetLength(1)}]");
            speechTokens = AppendSilenceTokens(speechTokens);
            Console.WriteLine($"  - speechTokens after AppendSilenceTokens: [{speechTokens.GetLength(0)}, {speechTokens.GetLength(1)}]");
        }

        Console.WriteLine($"  - Final speechTokens first 10: [{string.Join(", ", Enumerable.Range(0, Math.Min(10, speechTokens.GetLength(1))).Select(j => speechTokens[0, j]))}]");
        Console.WriteLine($"  - Final speechTokens last 10: [{string.Join(", ", Enumerable.Range(Math.Max(0, speechTokens.GetLength(1) - 10), Math.Min(10, speechTokens.GetLength(1))).Select(j => speechTokens[0, j]))}]");

        return (speechTokens, speakerEmbeddings!, speakerFeatures!);
    }

    private float[] DecodeToAudio(
        long[,] speechTokens,
        float[,] speakerEmbeddings,
        float[,,] speakerFeatures,
        GenerationOptions options)
    {
        Console.WriteLine($"[DEBUG] DecodeToAudio:");
        Console.WriteLine($"  - speechTokens shape: [{speechTokens.GetLength(0)}, {speechTokens.GetLength(1)}]");
        Console.WriteLine($"  - speakerEmbeddings shape: [{speakerEmbeddings.GetLength(0)}, {speakerEmbeddings.GetLength(1)}]");
        Console.WriteLine($"  - speakerFeatures shape: [{speakerFeatures.GetLength(0)}, {speakerFeatures.GetLength(1)}, {speakerFeatures.GetLength(2)}]");
        Console.WriteLine($"  - UseMeanflow: {_config.UseMeanflow}, NumCfmTimesteps: {options.NumCfmTimesteps}");

        var inputs = new Dictionary<string, OrtValue>
        {
            ["speech_tokens"] = CreateOrtValue(speechTokens),
            ["speaker_embeddings"] = CreateOrtValue(speakerEmbeddings),
            ["speaker_features"] = CreateOrtValue(speakerFeatures)
        };

        if (_config.UseMeanflow)
        {
            inputs["n_timesteps"] = CreateOrtValue(options.NumCfmTimesteps);
        }

        var outputs = RunSession(_conditionalDecoderSession!, inputs);
        var outputShape = outputs[0].GetTensorTypeAndShape().Shape;
        Console.WriteLine($"  - Decoder raw output shape: [{string.Join(", ", outputShape)}]");
        var wav = ToFloat2D(outputs[0]);
        Console.WriteLine($"  - wav after ToFloat2D: [{wav.GetLength(0)}, {wav.GetLength(1)}]");
        DisposeOrtValues(inputs);
        DisposeOrtValues(outputs);

        return Squeeze(wav);
    }

    #endregion

    #region ONNX Session Runners

    private float[,,] RunEmbedTokens(long[,] inputIds)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["input_ids"] = CreateOrtValue(inputIds)
        };

        var outputs = RunSession(_embedTokensSession!, inputs);
        var result = ToFloat3D(outputs[0]);

        DisposeOrtValues(inputs);
        DisposeOrtValues(outputs);

        return result;
    }

    private float[,,] RunEmbedTokensStandard(long[,] inputIds, long[,] positionIds, float exaggeration)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["input_ids"] = CreateOrtValue(inputIds),
            ["position_ids"] = CreateOrtValue(positionIds),
            ["exaggeration"] = CreateOrtValue(new float[] { exaggeration })
        };

        var outputs = RunSession(_embedTokensSession!, inputs);
        var result = ToFloat3D(outputs[0]);

        DisposeOrtValues(inputs);
        DisposeOrtValues(outputs);

        return result;
    }

    private (float[,,] condEmb, long[,] promptToken, float[,] speakerEmbeddings, float[,,] speakerFeatures)
        RunSpeechEncoder(float[,] audioValues)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["audio_values"] = CreateOrtValue(audioValues)
        };

        var outputs = RunSession(_speechEncoderSession!, inputs);

        var condEmb = ToFloat3D(outputs[0]);
        var promptToken = ToLong2D(outputs[1]);
        var speakerEmbeddings = ToFloat2D(outputs[2]);
        var speakerFeatures = ToFloat3D(outputs[3]);

        DisposeOrtValues(inputs);
        DisposeOrtValues(outputs);

        return (condEmb, promptToken, speakerEmbeddings, speakerFeatures);
    }

    private (float[,] logits, Dictionary<string, OrtValue> presentKV)
        RunLanguageModel(float[,,] inputsEmbeds, long[,] attentionMask, Dictionary<string, OrtValue> pastKV, long[,]? positionIds)
    {
        var inputs = new Dictionary<string, OrtValue>
        {
            ["inputs_embeds"] = CreateOrtValue(inputsEmbeds),
            ["attention_mask"] = CreateOrtValue(attentionMask)
        };

        // Add position_ids for Turbo
        if (IsTurbo && positionIds != null)
        {
            inputs["position_ids"] = CreateOrtValue(positionIds);
        }

        // Add past key values
        foreach (var kvp in pastKV)
        {
            inputs[kvp.Key] = kvp.Value;
        }

        var outputs = RunSession(_languageModelSession!, inputs);

        var logits = ToFloat2D(outputs[0]);

        // Extract present key values
        var presentKV = new Dictionary<string, OrtValue>();
        for (int i = 1; i < outputs.Count; i++)
        {
            var outputName = _languageModelSession!.OutputNames[i];
            presentKV[outputName.Replace("present", "past_key_values")] = outputs[i];
        }

        // Dispose only the inputs we created (not pastKV which was passed in)
        inputs["inputs_embeds"].Dispose();
        inputs["attention_mask"].Dispose();
        if (inputs.ContainsKey("position_ids"))
        {
            inputs["position_ids"].Dispose();
        }

        // Don't dispose outputs - they're being returned as presentKV
        outputs[0].Dispose(); // Only dispose logits output

        return (logits, presentKV);
    }

    private List<OrtValue> RunSession(InferenceSession session, Dictionary<string, OrtValue> inputs)
    {
        lock (_lockObject)
        {
            var inputNames = inputs.Keys.ToList();
            var inputValues = inputs.Values.ToList();

            var results = session.Run(new RunOptions(), inputs, outputNames: session.OutputNames);
            return results.ToList();
        }
    }

    #endregion

    #region Tensor Operations

    private long[,] CalculatePositionIds(long[,] inputIds)
    {
        var batchSize = inputIds.GetLength(0);
        var seqLen = inputIds.GetLength(1);
        var result = new long[batchSize, seqLen];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < seqLen; j++)
            {
                result[i, j] = inputIds[i, j] >= _config.StartSpeechToken ? 0 : Math.Max(0, j);
            }
        }

        return result;
    }

    private long[,] CreatePositionIdsSingle(int position)
    {
        return new long[,] { { position } };
    }

    private long[,] CreateArange(int batchSize, int seqLen)
    {
        var result = new long[batchSize, seqLen];
        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < seqLen; j++)
            {
                result[i, j] = j;
            }
        }
        return result;
    }

    private long[,] IncrementLastPosition(long[,] positionIds)
    {
        var batchSize = positionIds.GetLength(0);
        var lastCol = positionIds.GetLength(1) - 1;
        var result = new long[batchSize, 1];

        for (int i = 0; i < batchSize; i++)
        {
            result[i, 0] = positionIds[i, lastCol] + 1;
        }

        return result;
    }

    private Dictionary<string, OrtValue> InitializeKVCache(int batchSize)
    {
        var cache = new Dictionary<string, OrtValue>();
        var numLayers = _config.NumHiddenLayers;
        var numHeads = _config.NumKeyValueHeads;
        var headDim = _config.HeadDim;

        for (int layer = 0; layer < numLayers; layer++)
        {
            var emptyCache = new float[batchSize, numHeads, 0, headDim];
            cache[$"past_key_values.{layer}.key"] = CreateOrtValue(emptyCache);
            cache[$"past_key_values.{layer}.value"] = CreateOrtValue(emptyCache);
        }

        return cache;
    }

    private void DisposeKVCache(Dictionary<string, OrtValue> cache)
    {
        foreach (var value in cache.Values)
        {
            value.Dispose();
        }
    }

    private long[,] CreateOnes(int dim0, int dim1)
    {
        var result = new long[dim0, dim1];
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                result[i, j] = 1;
            }
        }
        return result;
    }

    private long[,] AppendOnes(long[,] mask, int count)
    {
        var batchSize = mask.GetLength(0);
        var oldLen = mask.GetLength(1);
        var newLen = oldLen + count;
        var result = new long[batchSize, newLen];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < oldLen; j++)
            {
                result[i, j] = mask[i, j];
            }
            for (int j = oldLen; j < newLen; j++)
            {
                result[i, j] = 1;
            }
        }

        return result;
    }

    private float[,,] ConcatenateAlongDim1(float[,,] a, float[,,] b)
    {
        var batch = Math.Max(a.GetLength(0), b.GetLength(0));
        var aSeq = a.GetLength(1);
        var bSeq = b.GetLength(1);
        var hidden = a.GetLength(2);
        var result = new float[batch, aSeq + bSeq, hidden];

        for (int i = 0; i < batch; i++)
        {
            for (int j = 0; j < aSeq; j++)
            {
                for (int k = 0; k < hidden; k++)
                {
                    result[i, j, k] = i < a.GetLength(0) ? a[i, j, k] : 0f;
                }
            }
            for (int j = 0; j < bSeq; j++)
            {
                for (int k = 0; k < hidden; k++)
                {
                    result[i, aSeq + j, k] = i < b.GetLength(0) ? b[i, j, k] : 0f;
                }
            }
        }

        return result;
    }

    private float[,] ExtractLastToken(float[,] logits)
    {
        var batchSize = logits.GetLength(0);
        var vocabSize = logits.GetLength(1);
        var result = new float[1, vocabSize];

        for (int j = 0; j < vocabSize; j++)
        {
            result[0, j] = logits[batchSize - 1, j];
        }

        return result;
    }

    private float[,] ApplyRepetitionPenalty(RepetitionPenaltyLogitsProcessor processor, long[,] generateTokens, float[,] logits)
    {
        var vocabSize = logits.GetLength(1);
        var tokenCount = generateTokens.GetLength(1);

        var prevTokens = new long[tokenCount];
        for (int t = 0; t < tokenCount; t++)
        {
            prevTokens[t] = generateTokens[0, t];
        }

        var logitsArray = new float[vocabSize];
        for (int v = 0; v < vocabSize; v++)
        {
            logitsArray[v] = logits[0, v];
        }

        var processed = processor.ProcessLogits(prevTokens, logitsArray);

        var result = new float[1, vocabSize];
        for (int v = 0; v < vocabSize; v++)
        {
            result[0, v] = processed[v];
        }

        return result;
    }

    private float[,] ApplyTemperature(float[,] logits, float temperature)
    {
        if (temperature <= 0 || Math.Abs(temperature - 1.0f) < 1e-6f)
            return logits;

        var vocabSize = logits.GetLength(1);
        var result = new float[1, vocabSize];

        for (int j = 0; j < vocabSize; j++)
        {
            result[0, j] = logits[0, j] / temperature;
        }

        return result;
    }

    private float[,] ApplyTopK(float[,] logits, int topK)
    {
        if (topK <= 0)
            return logits;

        var vocabSize = logits.GetLength(1);
        var indices = Enumerable.Range(0, vocabSize).ToArray();

        Array.Sort(indices, (a, b) => logits[0, b].CompareTo(logits[0, a]));

        var threshold = logits[0, indices[Math.Min(topK - 1, vocabSize - 1)]];
        var result = new float[1, vocabSize];

        for (int i = 0; i < vocabSize; i++)
        {
            result[0, i] = logits[0, i] < threshold ? float.NegativeInfinity : logits[0, i];
        }

        return result;
    }

    private float[,] ApplyTopP(float[,] logits, float topP)
    {
        if (topP >= 1.0f)
            return logits;

        var vocabSize = logits.GetLength(1);

        // Compute softmax
        float maxLogit = float.NegativeInfinity;
        for (int i = 0; i < vocabSize; i++)
        {
            if (logits[0, i] > maxLogit) maxLogit = logits[0, i];
        }

        double expSum = 0;
        var probs = new float[vocabSize];
        for (int i = 0; i < vocabSize; i++)
        {
            probs[i] = (float)Math.Exp(logits[0, i] - maxLogit);
            expSum += probs[i];
        }
        for (int i = 0; i < vocabSize; i++)
        {
            probs[i] /= (float)expSum;
        }

        // Sort by probability descending
        var indices = Enumerable.Range(0, vocabSize).ToArray();
        Array.Sort(indices, (a, b) => probs[b].CompareTo(probs[a]));

        // Find cutoff
        float cumProb = 0f;
        int cutoffIdx = vocabSize - 1;
        for (int i = 0; i < vocabSize; i++)
        {
            cumProb += probs[indices[i]];
            if (cumProb >= topP)
            {
                cutoffIdx = i;
                break;
            }
        }

        // Create result
        var allowed = new HashSet<int>(indices.Take(cutoffIdx + 1));
        var result = new float[1, vocabSize];
        for (int i = 0; i < vocabSize; i++)
        {
            result[0, i] = allowed.Contains(i) ? logits[0, i] : float.NegativeInfinity;
        }

        return result;
    }

    private long ArgMax(float[,] logits)
    {
        var vocabSize = logits.GetLength(1);
        int maxIdx = 0;
        float maxVal = logits[0, 0];

        for (int i = 1; i < vocabSize; i++)
        {
            if (logits[0, i] > maxVal)
            {
                maxVal = logits[0, i];
                maxIdx = i;
            }
        }

        return maxIdx;
    }

    private long SampleMultinomial(float[,] logits)
    {
        var vocabSize = logits.GetLength(1);

        // Compute softmax
        float maxLogit = float.NegativeInfinity;
        for (int i = 0; i < vocabSize; i++)
        {
            if (logits[0, i] > maxLogit) maxLogit = logits[0, i];
        }

        double expSum = 0;
        for (int i = 0; i < vocabSize; i++)
        {
            expSum += Math.Exp(logits[0, i] - maxLogit);
        }

        var sample = _random.NextDouble();
        double cumProb = 0;

        for (int i = 0; i < vocabSize; i++)
        {
            cumProb += Math.Exp(logits[0, i] - maxLogit) / expSum;
            if (sample <= cumProb)
            {
                return i;
            }
        }

        return vocabSize - 1;
    }

    private long[,] AppendTokenToSequence(long[,] tokens, long newToken)
    {
        var batchSize = tokens.GetLength(0);
        var oldLen = tokens.GetLength(1);
        var result = new long[batchSize, oldLen + 1];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < oldLen; j++)
            {
                result[i, j] = tokens[i, j];
            }
            result[i, oldLen] = newToken;
        }

        return result;
    }

    private long[,] ExtractSpeechTokens(long[,] generateTokens, long[,] promptToken)
    {
        var genLen = generateTokens.GetLength(1);

        // Extract tokens from index 1 onwards (skip START token at index 0)
        // Stop when we hit STOP token
        // Python: speech_tokens = generate_tokens[:, 1:-1]
        var tokenList = new List<long>();
        for (int i = 1; i < genLen; i++)
        {
            var token = generateTokens[0, i];
            if (token == _config.StopSpeechToken)
                break;
            // Include ALL tokens (they're valid speech tokens)
            tokenList.Add(token);
        }

        // Concatenate prompt + generated tokens
        // Python: speech_tokens = np.concatenate([prompt_token, speech_tokens], axis=1)
        var promptLen = promptToken.GetLength(1);
        var totalLen = promptLen + tokenList.Count;
        var result = new long[1, totalLen];

        for (int i = 0; i < promptLen; i++)
        {
            result[0, i] = promptToken[0, i];
        }
        for (int i = 0; i < tokenList.Count; i++)
        {
            result[0, promptLen + i] = tokenList[i];
        }

        return result;
    }

    private long[,] FilterOutOfVocabTokens(long[,] speechTokens)
    {
        var seqLen = speechTokens.GetLength(1);
        var validTokens = new List<long>();

        for (int i = 0; i < seqLen; i++)
        {
            var token = speechTokens[0, i];
            if (token < _config.StartSpeechToken)
            {
                validTokens.Add(token);
            }
        }

        if (validTokens.Count == 0)
            validTokens.Add(0);

        var result = new long[1, validTokens.Count];
        for (int i = 0; i < validTokens.Count; i++)
        {
            result[0, i] = validTokens[i];
        }

        return result;
    }

    private long[,] AppendSilenceTokens(long[,] speechTokens)
    {
        var oldLen = speechTokens.GetLength(1);
        var result = new long[1, oldLen + 3];

        for (int i = 0; i < oldLen; i++)
        {
            result[0, i] = speechTokens[0, i];
        }

        result[0, oldLen] = _config.SilenceToken;
        result[0, oldLen + 1] = _config.SilenceToken;
        result[0, oldLen + 2] = _config.SilenceToken;

        return result;
    }

    private float[] Squeeze(float[,] array)
    {
        var cols = array.GetLength(1);
        var result = new float[cols];
        for (int i = 0; i < cols; i++)
        {
            result[i] = array[0, i];
        }
        return result;
    }

    #endregion

    #region OrtValue Helpers

    private OrtValue CreateOrtValue(long[,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var flat = new long[dim0 * dim1];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(long));
        return OrtValue.CreateTensorValueFromMemory(flat, new long[] { dim0, dim1 });
    }

    private OrtValue CreateOrtValue(float[,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var flat = new float[dim0 * dim1];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(float));
        return OrtValue.CreateTensorValueFromMemory(flat, new long[] { dim0, dim1 });
    }

    private OrtValue CreateOrtValue(float[,,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var dim2 = array.GetLength(2);
        var flat = new float[dim0 * dim1 * dim2];
        Buffer.BlockCopy(array, 0, flat, 0, flat.Length * sizeof(float));
        return OrtValue.CreateTensorValueFromMemory(flat, new long[] { dim0, dim1, dim2 });
    }

    private OrtValue CreateOrtValue(float[,,,] array)
    {
        var dim0 = array.GetLength(0);
        var dim1 = array.GetLength(1);
        var dim2 = array.GetLength(2);
        var dim3 = array.GetLength(3);
        var flat = new float[dim0 * dim1 * dim2 * dim3];

        int idx = 0;
        for (int i = 0; i < dim0; i++)
        {
            for (int j = 0; j < dim1; j++)
            {
                for (int k = 0; k < dim2; k++)
                {
                    for (int l = 0; l < dim3; l++)
                    {
                        flat[idx++] = array[i, j, k, l];
                    }
                }
            }
        }

        return OrtValue.CreateTensorValueFromMemory(flat, new long[] { dim0, dim1, dim2, dim3 });
    }

    private OrtValue CreateOrtValue(float[] array)
    {
        return OrtValue.CreateTensorValueFromMemory(array, new long[] { array.Length });
    }

    private OrtValue CreateOrtValue(int value)
    {
        return OrtValue.CreateTensorValueFromMemory(new int[] { value }, new long[] { 1 });
    }

    private float[,,] ToFloat3D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<float>();

        if (shape.Length == 3)
        {
            var result = new float[shape[0], shape[1], shape[2]];
            int idx = 0;
            for (int i = 0; i < shape[0]; i++)
            {
                for (int j = 0; j < shape[1]; j++)
                {
                    for (int k = 0; k < shape[2]; k++)
                    {
                        result[i, j, k] = data[idx++];
                    }
                }
            }
            return result;
        }
        else if (shape.Length == 2)
        {
            // Expand to 3D: [batch, seq] -> [1, batch, seq] or [batch, 1, seq]
            var result = new float[1, shape[0], shape[1]];
            int idx = 0;
            for (int j = 0; j < shape[0]; j++)
            {
                for (int k = 0; k < shape[1]; k++)
                {
                    result[0, j, k] = data[idx++];
                }
            }
            return result;
        }

        throw new ArgumentException($"Cannot convert shape [{string.Join(", ", shape)}] to 3D");
    }

    private float[,] ToFloat2D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<float>();

        if (shape.Length == 1)
        {
            var result = new float[1, shape[0]];
            for (int i = 0; i < shape[0]; i++)
            {
                result[0, i] = data[i];
            }
            return result;
        }
        else if (shape.Length == 2)
        {
            var result = new float[shape[0], shape[1]];
            int idx = 0;
            for (int i = 0; i < shape[0]; i++)
            {
                for (int j = 0; j < shape[1]; j++)
                {
                    result[i, j] = data[idx++];
                }
            }
            return result;
        }
        else if (shape.Length == 3)
        {
            // Flatten first two dimensions
            var dim0 = shape[0] * shape[1];
            var dim1 = shape[2];
            var result = new float[dim0, dim1];
            int idx = 0;
            for (int i = 0; i < dim0; i++)
            {
                for (int j = 0; j < dim1; j++)
                {
                    result[i, j] = data[idx++];
                }
            }
            return result;
        }

        throw new ArgumentException($"Unsupported shape: [{string.Join(", ", shape)}]");
    }

    private long[,] ToLong2D(OrtValue value)
    {
        var shape = value.GetTensorTypeAndShape().Shape;
        var data = value.GetTensorDataAsSpan<long>();

        if (shape.Length == 1)
        {
            var result = new long[1, shape[0]];
            for (int i = 0; i < shape[0]; i++)
            {
                result[0, i] = data[i];
            }
            return result;
        }
        else if (shape.Length == 2)
        {
            var result = new long[shape[0], shape[1]];
            int idx = 0;
            for (int i = 0; i < shape[0]; i++)
            {
                for (int j = 0; j < shape[1]; j++)
                {
                    result[i, j] = data[idx++];
                }
            }
            return result;
        }

        throw new ArgumentException($"Unsupported shape: [{string.Join(", ", shape)}]");
    }

    private void DisposeOrtValues(Dictionary<string, OrtValue> values)
    {
        foreach (var value in values.Values)
        {
            value.Dispose();
        }
    }

    private void DisposeOrtValues(List<OrtValue> values)
    {
        foreach (var value in values)
        {
            value.Dispose();
        }
    }

    #endregion

    #region IDisposable

    private void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            lock (_lockObject)
            {
                if (_ownsSessions)
                {
                    _speechEncoderSession?.Dispose();
                    _embedTokensSession?.Dispose();
                    _languageModelSession?.Dispose();
                    _conditionalDecoderSession?.Dispose();
                    _sessionManager?.Dispose();
                }

                if (_ownsTokenizer)
                {
                    _tokenizer?.Dispose();
                }

                _speechEncoderSession = null;
                _embedTokensSession = null;
                _languageModelSession = null;
                _conditionalDecoderSession = null;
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