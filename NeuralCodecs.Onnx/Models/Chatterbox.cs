using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Chatterbox;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using static NeuralCodecs.Onnx.Config.ChatterboxConfig;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Chatterbox TTS model implementation based on onnx-community/chatterbox-onnx.
/// This model uses multiple ONNX sessions for speech synthesis with voice cloning capabilities.
/// 
/// This implementation follows the Python example structure:
/// 1. Load multiple ONNX models (speech_encoder, embed_tokens, language_model, conditional_decoder)
/// 2. Process input text through tokenization and embedding  
/// 3. Generate speech tokens using language model with KV caching
/// 4. Decode speech tokens to audio waveform
/// 
/// Usage:
/// var chatterbox = new Chatterbox("path/to/chatterbox-onnx");
/// var audio = await chatterbox.GenerateSpeechAsync("Hello world!", targetVoicePath: "voice.wav");
/// </summary>
public class Chatterbox : IDisposable
{
    // ONNX inference sessions for the different model components
    private InferenceSession? _speechEncoderSession;
    private InferenceSession? _embedTokensSession; 
    private InferenceSession? _languageModelSession;
    private InferenceSession? _conditionalDecoderSession;

    // Model paths
    private string _speechEncoderPath = string.Empty;
    private string _embedTokensPath = string.Empty;
    private string _languageModelPath = string.Empty;
    private string _conditionalDecoderPath = string.Empty;

    private readonly object _lockObject = new();
    private bool _disposed = false;

    /// <summary>
    /// Initializes the Chatterbox TTS model.
    /// </summary>
    /// <param name="modelDirectory">Path to the directory containing Chatterbox ONNX model files</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    public Chatterbox(string modelDirectory, bool useGpu = true)
    {
        if (string.IsNullOrEmpty(modelDirectory))
            throw new ArgumentNullException(nameof(modelDirectory));

        if (!Directory.Exists(modelDirectory))
            throw new DirectoryNotFoundException($"Model directory not found: {modelDirectory}");

        try
        {
            Console.WriteLine($"Loading Chatterbox TTS model from: {modelDirectory}");
            
            // Set up model file paths
            var onnxDir = Path.Combine(modelDirectory, "onnx");
            _speechEncoderPath = Path.Combine(onnxDir, "speech_encoder.onnx");
            _embedTokensPath = Path.Combine(onnxDir, "embed_tokens.onnx");
            _languageModelPath = Path.Combine(onnxDir, "language_model.onnx");
            _conditionalDecoderPath = Path.Combine(onnxDir, "conditional_decoder.onnx");

            // Validate required files exist
            ValidateModelFiles();

            // Create ONNX session options
            var sessionOptions = new SessionOptions();
            if (useGpu)
            {
                // Try to use DirectML (Windows) or CUDA if available
                try
                {
                    sessionOptions.AppendExecutionProvider_DML();
                }
                catch
                {
                    try
                    {
                        sessionOptions.AppendExecutionProvider_CUDA();
                    }
                    catch
                    {
                        Console.WriteLine("GPU acceleration not available, falling back to CPU");
                    }
                }
            }

            // Initialize ONNX inference sessions
            _speechEncoderSession = new InferenceSession(_speechEncoderPath, sessionOptions);
            _embedTokensSession = new InferenceSession(_embedTokensPath, sessionOptions);
            _languageModelSession = new InferenceSession(_languageModelPath, sessionOptions);
            _conditionalDecoderSession = new InferenceSession(_conditionalDecoderPath, sessionOptions);

            // Initialize tokenizer
            InitializeTokenizer(modelDirectory);

            // Load and validate configuration if config.json exists
            var configPath = Path.Combine(modelDirectory, "config.json");
            if (File.Exists(configPath))
            {
                ValidateConfiguration(configPath);
            }

            Console.WriteLine("Chatterbox TTS model loaded successfully");
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to load Chatterbox model: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Validates the model configuration against config.json
    /// </summary>
    /// <param name="configPath">Path to config.json file</param>
    private void ValidateConfiguration(string configPath)
    {
        try
        {
            var config = ChatterboxConfig.FullModelConfig.FromConfigFile(configPath);
            
            Console.WriteLine($"Loaded configuration: {config.ModelType}");
            Console.WriteLine($"Text model: {config.TextConfig.ModelType}");
            Console.WriteLine($"Hidden layers: {config.TextConfig.NumHiddenLayers}");
            Console.WriteLine($"Attention heads: {config.TextConfig.NumAttentionHeads}");
            Console.WriteLine($"Vocabulary size: {config.TextConfig.VocabSize}");
            Console.WriteLine($"Max position embeddings: {config.TextConfig.MaxPositionEmbeddings}");
            
            // Validate critical parameters match our constants
            if (config.TextConfig.NumHiddenLayers != ModelConstants.NumHiddenLayers)
            {
                Console.WriteLine($"Warning: Config num_hidden_layers ({config.TextConfig.NumHiddenLayers}) " +
                                $"differs from ModelConstants ({ModelConstants.NumHiddenLayers})");
            }
            
            if (config.TextConfig.NumKeyValueHeads != ModelConstants.NumKeyValueHeads)
            {
                Console.WriteLine($"Warning: Config num_key_value_heads ({config.TextConfig.NumKeyValueHeads}) " +
                                $"differs from ModelConstants ({ModelConstants.NumKeyValueHeads})");
            }
            
            if (config.TextConfig.HeadDim != ModelConstants.HeadDim)
            {
                Console.WriteLine($"Warning: Config head_dim ({config.TextConfig.HeadDim}) " +
                                $"differs from ModelConstants ({ModelConstants.HeadDim})");
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Warning: Could not validate config.json: {ex.Message}");
        }
    }

    /// <summary>
    /// Validates that all required model files exist.
    /// </summary>
    private void ValidateModelFiles()
    {
        var requiredFiles = new[]
        {
            _speechEncoderPath,
            _embedTokensPath, 
            _languageModelPath,
            _conditionalDecoderPath
        };

        var missingFiles = requiredFiles.Where(file => !File.Exists(file)).ToArray();
        
        if (missingFiles.Any())
        {
            throw new FileNotFoundException($"Missing required model files: {string.Join(", ", missingFiles)}");
        }
    }

    /// <summary>
    /// Generates speech from text using voice cloning.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="targetVoicePath">Path to target voice audio file for cloning (WAV format recommended)</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Audio samples as float array</returns>
    public async Task<float[]> GenerateSpeechAsync(
        string text, 
        string? targetVoicePath = null,
        GenerationOptions? options = null)
    {
        options ??= GenerationOptions.Default;

        Console.WriteLine($"\n=== Chatterbox Text-to-Speech Generation ===");
        Console.WriteLine($"Text: \"{text}\"");
        Console.WriteLine($"Target voice: {targetVoicePath ?? "default"}");

        try
        {
            // Step 1: Load and preprocess target voice audio
            var audioValues = await LoadTargetVoiceAsync(targetVoicePath, options);

            // Step 2: Execute text-to-audio inference
            var (speechTokens, speakerEmbeddings, speakerFeatures) = 
                await ExecuteTextToAudioInferenceAsync(text, audioValues, options);

            // Step 3: Decode speech tokens to audio waveform
            var audioWaveform = await DecodeToAudioAsync(speechTokens, speakerEmbeddings, speakerFeatures);

            Console.WriteLine($"Audio generated: {audioWaveform.Length} samples ({audioWaveform.Length / (double)ModelConstants.SampleRate:F2} seconds)");
            Console.WriteLine("=== Generation Complete ===\n");

            return audioWaveform;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error during speech generation: {ex.Message}");
            throw;
        }
    }

    /// <summary>
    /// Loads and preprocesses target voice audio for voice cloning.
    /// </summary>
    private async Task<float[,]> LoadTargetVoiceAsync(string? targetVoicePath, GenerationOptions options)
    {

        // you would use NAudio or similar library to load the audio file
        // and resample it to the required sample rate (24kHz)
        
        if (string.IsNullOrEmpty(targetVoicePath))
        {
            // Use default voice - create a small silence buffer as placeholder
            return new float[1, ModelConstants.SampleRate]; // 1 second of silence
        }

        // TODO: Implement actual audio loading using NAudio
        // var audioData = LoadAudioFile(targetVoicePath, ModelConstants.SampleRate);
        // return audioData.AsSpan().ToArray();
        
        throw new NotImplementedException("Audio file loading not yet implemented. Please provide audio data directly or use the default voice.");
    }

    /// <summary>
    /// Executes the main text-to-audio inference pipeline.
    /// </summary>
    private async Task<(long[,] speechTokens, float[,] speakerEmbeddings, float[,] speakerFeatures)> 
        ExecuteTextToAudioInferenceAsync(string text, float[,] audioValues, GenerationOptions options)
    {
        Console.WriteLine("Starting text-to-audio inference...");

        // TODO: Implement tokenization - for now using placeholder

        var inputIds = TokenizeText(text);
        
        var positionIds = CalculatePositionIds(inputIds);

        // Prepare embed tokens inputs
        var embedTokensInputs = new Dictionary<string, object>
        {
            ["input_ids"] = inputIds,
            ["position_ids"] = positionIds,
            ["exaggeration"] = new float[] { options.Exaggeration }
        };

        // Initialize repetition penalty processor
        var repetitionPenaltyProcessor = new RepetitionPenaltyLogitsProcessor(options.RepetitionPenalty);

        // Initialize generation tokens with START_SPEECH_TOKEN
        var generateTokens = new long[,] { { SpeechTokens.StartSpeechToken } };

        // Generation loop
        float[,]? condEmb = null;
        long[,]? promptToken = null;
        float[,]? refXVector = null;
        float[,]? promptFeat = null;
        
        Dictionary<string, float[,,]>? pastKeyValues = null;
        long[,]? attentionMask = null;

        for (int i = 0; i < options.MaxNewTokens; i++)
        {
            // Get embeddings for current tokens
            var inputsEmbeds = await RunEmbedTokensSessionAsync(embedTokensInputs);

            // On first iteration, process speech encoder
            if (i == 0)
            {
                var speechEncoderInputs = new Dictionary<string, object>
                {
                    ["audio_values"] = audioValues
                };

                var speechEncoderResults = await RunSpeechEncoderSessionAsync(speechEncoderInputs);
                condEmb = speechEncoderResults.condEmb;
                promptToken = speechEncoderResults.promptToken;
                refXVector = speechEncoderResults.refXVector;
                promptFeat = speechEncoderResults.promptFeat;

                // Concatenate condition embedding with input embeddings
                inputsEmbeds = ConcatenateEmbeddings(condEmb, inputsEmbeds);

                // Initialize KV cache and attention mask
                var (batchSize, seqLen, _) = GetTensorShape(inputsEmbeds);
                pastKeyValues = InitializePastKeyValues(batchSize);
                attentionMask = CreateAttentionMask(batchSize, seqLen);
            }

            // Run language model
            var languageModelInputs = CreateLanguageModelInputs(inputsEmbeds, attentionMask!, pastKeyValues!);
            var (logits, presentKeyValues) = await RunLanguageModelSessionAsync(languageModelInputs);

            // Apply repetition penalty and sample next token
            var nextTokenLogits = ApplyRepetitionPenalty(repetitionPenaltyProcessor, generateTokens, logits);
            var nextToken = SampleNextToken(nextTokenLogits);

            // Update generation tokens
            generateTokens = AppendToken(generateTokens, nextToken);

            // Check for stop condition
            if (nextToken[0, 0] == SpeechTokens.StopSpeechToken)
            {
                Console.WriteLine($"Generation stopped at token {i + 1} (STOP_SPEECH_TOKEN)");
                break;
            }

            // Update inputs for next iteration
            embedTokensInputs["input_ids"] = nextToken;
            embedTokensInputs["position_ids"] = CreatePositionIds(1, i + 1);

            // Update attention mask and past key values  
            if (attentionMask != null)
                attentionMask = UpdateAttentionMask(attentionMask, 1);
            if (pastKeyValues != null)
                pastKeyValues = UpdatePastKeyValues(pastKeyValues, presentKeyValues);
        }

        // Extract speech tokens (remove start/stop tokens)
        var speechTokens = ExtractSpeechTokens(generateTokens, promptToken!);

        Console.WriteLine($"Generated {speechTokens.GetLength(1)} speech tokens");

        return (speechTokens, refXVector!, promptFeat!);
    }

    /// <summary>
    /// Decodes speech tokens to audio waveform using the conditional decoder.
    /// </summary>
    private async Task<float[]> DecodeToAudioAsync(
        long[,] speechTokens, 
        float[,] speakerEmbeddings, 
        float[,] speakerFeatures)
    {
        var conditionalDecoderInputs = new Dictionary<string, object>
        {
            ["speech_tokens"] = speechTokens,
            ["speaker_embeddings"] = speakerEmbeddings,
            ["speaker_features"] = speakerFeatures
        };

        var results = await RunConditionalDecoderSessionAsync(conditionalDecoderInputs);
        
        // Squeeze the output to remove batch dimension
        return SqueezeArray(results);
    }

    #region ONNX Session Wrappers

    private async Task<float[,]> RunEmbedTokensSessionAsync(Dictionary<string, object> inputs)
    {
        return await Task.Run(() =>
        {
            lock (_lockObject)
            {
                if (_embedTokensSession == null)
                    throw new InvalidOperationException("Embed tokens session not initialized");

                var results = _embedTokensSession.Run(ConvertToNamedOnnxValues(inputs));
                return ConvertToFloatArray2D(results.First().AsTensor<float>());
            }
        });
    }

    private async Task<(float[,] condEmb, long[,] promptToken, float[,] refXVector, float[,] promptFeat)> 
        RunSpeechEncoderSessionAsync(Dictionary<string, object> inputs)
    {
        return await Task.Run(() =>
        {
            lock (_lockObject)
            {
                if (_speechEncoderSession == null)
                    throw new InvalidOperationException("Speech encoder session not initialized");

                var results = _speechEncoderSession.Run(ConvertToNamedOnnxValues(inputs)).ToArray();
                
                return (
                    ConvertToFloatArray2D(results[0].AsTensor<float>()),  // condEmb
                    ConvertToLongArray2D(results[1].AsTensor<long>()),   // promptToken
                    ConvertToFloatArray2D(results[2].AsTensor<float>()), // refXVector
                    ConvertToFloatArray2D(results[3].AsTensor<float>())  // promptFeat
                );
            }
        });
    }

    private async Task<(float[,] logits, Dictionary<string, float[,,]> presentKeyValues)> 
        RunLanguageModelSessionAsync(Dictionary<string, object> inputs)
    {
        return await Task.Run(() =>
        {
            lock (_lockObject)
            {
                if (_languageModelSession == null)
                    throw new InvalidOperationException("Language model session not initialized");

                var results = _languageModelSession.Run(ConvertToNamedOnnxValues(inputs)).ToArray();
                
                var logits = ConvertToFloatArray2D(results[0].AsTensor<float>());
                
                var presentKeyValues = new Dictionary<string, float[,,]>();
                for (int i = 1; i < results.Length; i++)
                {
                    // Map results back to key-value pairs
                    var keyName = $"present.{(i - 1) / 2}.{((i - 1) % 2 == 0 ? "key" : "value")}";
                    presentKeyValues[keyName] = ConvertToFloatArray3D(results[i].AsTensor<float>());
                }

                return (logits, presentKeyValues);
            }
        });
    }

    private async Task<float[,]> RunConditionalDecoderSessionAsync(Dictionary<string, object> inputs)
    {
        return await Task.Run(() =>
        {
            lock (_lockObject)
            {
                if (_conditionalDecoderSession == null)
                    throw new InvalidOperationException("Conditional decoder session not initialized");

                var results = _conditionalDecoderSession.Run(ConvertToNamedOnnxValues(inputs));
                return ConvertToFloatArray2D(results.First().AsTensor<float>());
            }
        });
    }

    #endregion

    #region Helper Methods

    // Tokenizer instance
    private ChatterboxTokenizer? _tokenizer;

    /// <summary>
    /// Initializes the tokenizer from the model directory.
    /// </summary>
    private void InitializeTokenizer(string modelDirectory)
    {
        var tokenizerPath = Path.Combine(modelDirectory, "tokenizer.json");
        if (File.Exists(tokenizerPath))
        {
            _tokenizer = new ChatterboxTokenizer(tokenizerPath);
            Console.WriteLine($"Tokenizer loaded: {_tokenizer.VocabSize} tokens");
        }
        else
        {
            Console.WriteLine($"Warning: tokenizer.json not found at {tokenizerPath}");
        }
    }

    /// <summary>
    /// Tokenizes input text using the Chatterbox tokenizer.
    /// </summary>
    private long[,] TokenizeText(string text)
    {
        if (_tokenizer == null)
            throw new InvalidOperationException("Tokenizer not initialized");

        return _tokenizer.EncodeToTensor(text, addBosToken: true, addEosToken: false);
    }
     private long[,] CalculatePositionIds(long[,] inputIds)
    {
        var batchSize = inputIds.GetLength(0);
        var seqLen = inputIds.GetLength(1);
        var positionIds = new long[batchSize, seqLen];

        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < seqLen; j++)
            {
                // Position IDs are sequential for text tokens, reset for speech tokens
                if (inputIds[i, j] >= SpeechTokens.StartSpeechToken)
                {
                    positionIds[i, j] = 0;
                }
                else
                {
                    // For text tokens, use sequential position (0-based, matching Python implementation)
                    positionIds[i, j] = Math.Max(0, j);
                }
            }
        }

        return positionIds;
    }

    private Dictionary<string, float[,,]> InitializePastKeyValues(int batchSize)
    {
        var pastKeyValues = new Dictionary<string, float[,,]>();
        
        for (int layer = 0; layer < ModelConstants.NumHiddenLayers; layer++)
        {
            pastKeyValues[$"past_key_values.{layer}.key"] = 
                new float[batchSize, ModelConstants.NumKeyValueHeads, 0];
            pastKeyValues[$"past_key_values.{layer}.value"] = 
                new float[batchSize, ModelConstants.NumKeyValueHeads, 0];
        }

        return pastKeyValues;
    }

    private long[,] CreateAttentionMask(int batchSize, int seqLen)
    {
        var mask = new long[batchSize, seqLen];
        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < seqLen; j++)
            {
                mask[i, j] = 1;
            }
        }
        return mask;
    }

    private long[,] CreatePositionIds(int batchSize, int position)
    {
        var positionIds = new long[batchSize, 1];
        for (int i = 0; i < batchSize; i++)
        {
            positionIds[i, 0] = position;
        }
        return positionIds;
    }

    // Additional helper methods would go here...
    // (Simplified for brevity - full implementation would need proper tensor operations)

    private IReadOnlyCollection<NamedOnnxValue> ConvertToNamedOnnxValues(Dictionary<string, object> inputs)
    {
        var namedValues = new List<NamedOnnxValue>();
        
        foreach (var kvp in inputs)
        {
            var name = kvp.Key;
            var value = kvp.Value;
            
            NamedOnnxValue namedValue = value switch
            {
                long[,] longArray2D => NamedOnnxValue.CreateFromTensor(name, 
                    new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<long>(
                        longArray2D.Cast<long>().ToArray(),
                        new[] { longArray2D.GetLength(0), longArray2D.GetLength(1) })),
                        
                float[,] floatArray2D => NamedOnnxValue.CreateFromTensor(name,
                    new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(
                        floatArray2D.Cast<float>().ToArray(),
                        new[] { floatArray2D.GetLength(0), floatArray2D.GetLength(1) })),
                        
                float[] floatArray1D => NamedOnnxValue.CreateFromTensor(name,
                    new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(
                        floatArray1D, new[] { floatArray1D.Length })),
                        
                long[] longArray1D => NamedOnnxValue.CreateFromTensor(name,
                    new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<long>(
                        longArray1D, new[] { longArray1D.Length })),
                        
                int[] intArray1D => NamedOnnxValue.CreateFromTensor(name,
                    new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<int>(
                        intArray1D, new[] { intArray1D.Length })),
                        
                _ => throw new ArgumentException($"Unsupported input type: {value.GetType()} for input '{name}'")
            };
            
            namedValues.Add(namedValue);
        }
        
        return namedValues;
    }

    private float[,] ConvertToFloatArray2D<T>(Microsoft.ML.OnnxRuntime.Tensors.Tensor<T> tensor)
    {
        var shape = tensor.Dimensions.ToArray();
        
        // Handle different tensor shapes
        if (shape.Length == 1)
        {
            // 1D tensor - reshape to [1, N]
            var result = new float[1, shape[0]];
            var data = tensor.AsEnumerable().ToArray();
            for (int i = 0; i < shape[0]; i++)
            {
                result[0, i] = Convert.ToSingle(data[i]);
            }
            return result;
        }
        else if (shape.Length == 2)
        {
            // 2D tensor
            var result = new float[shape[0], shape[1]];
            var data = tensor.AsEnumerable().ToArray();
            int index = 0;
            for (int i = 0; i < shape[0]; i++)
            {
                for (int j = 0; j < shape[1]; j++)
                {
                    result[i, j] = Convert.ToSingle(data[index++]);
                }
            }
            return result;
        }
        else if (shape.Length >= 3)
        {
            // 3D+ tensor - flatten to 2D by combining all dimensions except the last
            var outerDim = shape.Take(shape.Length - 1).Aggregate(1, (acc, dim) => acc * dim);
            var innerDim = shape.Last();
            var result = new float[outerDim, innerDim];
            var data = tensor.AsEnumerable().ToArray();
            int index = 0;
            for (int i = 0; i < outerDim; i++)
            {
                for (int j = 0; j < innerDim; j++)
                {
                    result[i, j] = Convert.ToSingle(data[index++]);
                }
            }
            return result;
        }
        
        throw new ArgumentException($"Unsupported tensor shape: [{string.Join(", ", shape)}]");
    }

    private long[,] ConvertToLongArray2D<T>(Microsoft.ML.OnnxRuntime.Tensors.Tensor<T> tensor)
    {
        var shape = tensor.Dimensions.ToArray();
        
        // Handle different tensor shapes
        if (shape.Length == 1)
        {
            // 1D tensor - reshape to [1, N]
            var result = new long[1, shape[0]];
            var data = tensor.AsEnumerable().ToArray();
            for (int i = 0; i < shape[0]; i++)
            {
                result[0, i] = Convert.ToInt64(data[i]);
            }
            return result;
        }
        else if (shape.Length == 2)
        {
            // 2D tensor
            var result = new long[shape[0], shape[1]];
            var data = tensor.AsEnumerable().ToArray();
            int index = 0;
            for (int i = 0; i < shape[0]; i++)
            {
                for (int j = 0; j < shape[1]; j++)
                {
                    result[i, j] = Convert.ToInt64(data[index++]);
                }
            }
            return result;
        }
        else if (shape.Length >= 3)
        {
            // 3D+ tensor - flatten to 2D by combining all dimensions except the last
            var outerDim = shape.Take(shape.Length - 1).Aggregate(1, (acc, dim) => acc * dim);
            var innerDim = shape.Last();
            var result = new long[outerDim, innerDim];
            var data = tensor.AsEnumerable().ToArray();
            int index = 0;
            for (int i = 0; i < outerDim; i++)
            {
                for (int j = 0; j < innerDim; j++)
                {
                    result[i, j] = Convert.ToInt64(data[index++]);
                }
            }
            return result;
        }
        
        throw new ArgumentException($"Unsupported tensor shape: [{string.Join(", ", shape)}]");
    }

    // ... other helper methods

    #endregion

    #region IDisposable Implementation

    /// <summary>
    /// Releases all resources used by the Chatterbox model.
    /// </summary>
    public void Dispose()
    {
        if (!_disposed)
        {
            lock (_lockObject)
            {
                _speechEncoderSession?.Dispose();
                _embedTokensSession?.Dispose();
                _languageModelSession?.Dispose();
                _conditionalDecoderSession?.Dispose();
                _tokenizer?.Dispose();

                _speechEncoderSession = null;
                _embedTokensSession = null;
                _languageModelSession = null;
                _conditionalDecoderSession = null;
                _tokenizer = null;
            }

            _disposed = true;
        }
    }

    #endregion

    // Additional helper methods for model inference
    private float[,] ConcatenateEmbeddings(float[,] condEmb, float[,] inputsEmbeds)
    {
        var condRows = condEmb.GetLength(0);
        var condCols = condEmb.GetLength(1);
        var inputRows = inputsEmbeds.GetLength(0);
        var inputCols = inputsEmbeds.GetLength(1);
        
        // Concatenate along sequence dimension (axis 1)
        var result = new float[Math.Max(condRows, inputRows), condCols + inputCols];
        
        for (int i = 0; i < result.GetLength(0); i++)
        {
            // Copy condition embeddings
            for (int j = 0; j < condCols; j++)
            {
                result[i, j] = i < condRows ? condEmb[i, j] : 0f;
            }
            // Copy input embeddings
            for (int j = 0; j < inputCols; j++)
            {
                result[i, condCols + j] = i < inputRows ? inputsEmbeds[i, j] : 0f;
            }
        }
        
        return result;
    }
    
    private (int, int, int) GetTensorShape(float[,] tensor) 
        => (tensor.GetLength(0), tensor.GetLength(1), 1);
    
    private Dictionary<string, object> CreateLanguageModelInputs(float[,] inputsEmbeds, long[,] attentionMask, Dictionary<string, float[,,]> pastKeyValues)
    {
        var inputs = new Dictionary<string, object>
        {
            ["inputs_embeds"] = inputsEmbeds,
            ["attention_mask"] = attentionMask
        };
        
        // Add past key values
        foreach (var kvp in pastKeyValues)
        {
            inputs[kvp.Key] = kvp.Value;
        }
        
        return inputs;
    }
    
    private float[,] ApplyRepetitionPenalty(RepetitionPenaltyLogitsProcessor processor, long[,] generateTokens, float[,] logits)
    {
        // Convert 2D arrays to 1D for processing
        var batchSize = logits.GetLength(0);
        var vocabSize = logits.GetLength(1);
        
        for (int batch = 0; batch < batchSize; batch++)
        {
            // Extract logits for this batch
            var batchLogits = new float[vocabSize];
            for (int v = 0; v < vocabSize; v++)
            {
                batchLogits[v] = logits[batch, v];
            }
            
            // Extract previous tokens for this batch
            var tokenCount = generateTokens.GetLength(1);
            var prevTokens = new long[tokenCount];
            for (int t = 0; t < tokenCount; t++)
            {
                prevTokens[t] = generateTokens[batch, t];
            }
            
            // Apply repetition penalty
            var processedLogits = processor.ProcessLogits(prevTokens, batchLogits);
            
            // Copy back to 2D array
            for (int v = 0; v < vocabSize; v++)
            {
                logits[batch, v] = processedLogits[v];
            }
        }
        
        return logits;
    }
    
    private long[,] SampleNextToken(float[,] logits)
    {
        var batchSize = logits.GetLength(0);
        var vocabSize = logits.GetLength(1);
        var result = new long[batchSize, 1];
        
        var random = new Random();
        
        for (int batch = 0; batch < batchSize; batch++)
        {
            // Apply softmax and sample
            var batchLogits = new float[vocabSize];
            for (int i = 0; i < vocabSize; i++)
            {
                batchLogits[i] = logits[batch, i];
            }
            
            // Simple greedy sampling (take argmax) - could be enhanced with temperature sampling
            var maxIndex = 0;
            var maxValue = batchLogits[0];
            for (int i = 1; i < vocabSize; i++)
            {
                if (batchLogits[i] > maxValue)
                {
                    maxValue = batchLogits[i];
                    maxIndex = i;
                }
            }
            
            result[batch, 0] = maxIndex;
        }
        
        return result;
    }
    
    private long[,] AppendToken(long[,] generateTokens, long[,] nextToken)
    {
        var batchSize = generateTokens.GetLength(0);
        var currentLength = generateTokens.GetLength(1);
        var newLength = currentLength + 1;
        
        var result = new long[batchSize, newLength];
        
        // Copy existing tokens
        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < currentLength; j++)
            {
                result[i, j] = generateTokens[i, j];
            }
            // Append new token
            result[i, currentLength] = nextToken[i, 0];
        }
        
        return result;
    }
    
    private long[,] UpdateAttentionMask(long[,] attentionMask, int newTokens)
    {
        var batchSize = attentionMask.GetLength(0);
        var currentLength = attentionMask.GetLength(1);
        var newLength = currentLength + newTokens;
        
        var result = new long[batchSize, newLength];
        
        // Copy existing mask and extend with 1s for new tokens
        for (int i = 0; i < batchSize; i++)
        {
            for (int j = 0; j < currentLength; j++)
            {
                result[i, j] = attentionMask[i, j];
            }
            for (int j = currentLength; j < newLength; j++)
            {
                result[i, j] = 1; // Attend to new tokens
            }
        }
        
        return result;
    }
    
    private Dictionary<string, float[,,]> UpdatePastKeyValues(Dictionary<string, float[,,]> pastKeyValues, Dictionary<string, float[,,]> presentKeyValues)
    {

        return new Dictionary<string, float[,,]>(presentKeyValues);
    }
    
    private long[,] ExtractSpeechTokens(long[,] generateTokens, long[,] promptToken)
    {
        var batchSize = generateTokens.GetLength(0);
        var totalLength = generateTokens.GetLength(1);
        
        // Find speech tokens (skip start token, extract until stop or end)
        var speechTokensList = new List<List<long>>();
        
        for (int batch = 0; batch < batchSize; batch++)
        {
            var batchSpeechTokens = new List<long>();
            
            for (int i = 1; i < totalLength; i++) // Skip first token (START_SPEECH_TOKEN)
            {
                var token = generateTokens[batch, i];
                
                if (token == SpeechTokens.StopSpeechToken)
                    break;
                    
                if (token >= SpeechTokens.StartSpeechToken)
                    batchSpeechTokens.Add(token);
            }
            
            speechTokensList.Add(batchSpeechTokens);
        }
        
        // Convert to 2D array (pad if needed)
        var maxLength = speechTokensList.Max(tokens => tokens.Count);
        if (maxLength == 0) maxLength = 1;
        
        var result = new long[batchSize, maxLength];
        for (int batch = 0; batch < batchSize; batch++)
        {
            var tokens = speechTokensList[batch];
            for (int i = 0; i < maxLength; i++)
            {
                result[batch, i] = i < tokens.Count ? tokens[i] : 0;
            }
        }
        
        return result;
    }
    
    private float[] SqueezeArray(float[,] array)
    {
        var rows = array.GetLength(0);
        var cols = array.GetLength(1);
        
        if (rows == 1)
        {
            // Squeeze first dimension
            var result = new float[cols];
            for (int i = 0; i < cols; i++)
            {
                result[i] = array[0, i];
            }
            return result;
        }
        else
        {
            // Flatten to 1D
            var result = new float[rows * cols];
            int index = 0;
            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < cols; j++)
                {
                    result[index++] = array[i, j];
                }
            }
            return result;
        }
    }
    
    private float[,,] ConvertToFloatArray3D<T>(Microsoft.ML.OnnxRuntime.Tensors.Tensor<T> tensor)
    {
        var shape = tensor.Dimensions.ToArray();
        
        if (shape.Length == 3)
        {
            var result = new float[shape[0], shape[1], shape[2]];
            var data = tensor.AsEnumerable().ToArray();
            int index = 0;
            for (int i = 0; i < shape[0]; i++)
            {
                for (int j = 0; j < shape[1]; j++)
                {
                    for (int k = 0; k < shape[2]; k++)
                    {
                        result[i, j, k] = Convert.ToSingle(data[index++]);
                    }
                }
            }
            return result;
        }
        else if (shape.Length == 4)
        {
            // 4D tensor - combine first two dimensions
            var newDim0 = shape[0] * shape[1];
            var result = new float[newDim0, shape[2], shape[3]];
            var data = tensor.AsEnumerable().ToArray();
            int index = 0;
            for (int i = 0; i < newDim0; i++)
            {
                for (int j = 0; j < shape[2]; j++)
                {
                    for (int k = 0; k < shape[3]; k++)
                    {
                        result[i, j, k] = Convert.ToSingle(data[index++]);
                    }
                }
            }
            return result;
        }
        
        throw new ArgumentException($"Cannot convert tensor shape [{string.Join(", ", shape)}] to 3D array");
    }
}