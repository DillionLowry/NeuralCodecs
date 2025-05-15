using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using System.Text;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Base class for TTS models using ONNXRuntime GenAI architecture.
    /// Adapts the GenAI pattern for audio synthesis instead of text generation.
    /// </summary>
    public abstract class OnnxGenAiTTSModelBase : NeuralCodecBase, ITTSModel
    {
        private Model? _model;
        private Tokenizer? _tokenizer;
        private MultiModalProcessor? _processor;
        private bool _isMultiModal;

        /// <summary>
        /// Initializes a new instance of the <see cref="OnnxGenAiTTSModelBase"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        protected OnnxGenAiTTSModelBase(IModelConfig config) 
            : base(config, "ONNX-GenAI")
        {
        }

        /// <summary>
        /// Gets the ONNXRuntime GenAI model.
        /// </summary>
        protected Model Model => _model ?? throw new InvalidOperationException("Model not loaded.");

        /// <summary>
        /// Gets the tokenizer.
        /// </summary>
        protected Tokenizer Tokenizer => _tokenizer ?? throw new InvalidOperationException("Tokenizer not loaded.");

        /// <summary>
        /// Gets the multimodal processor (if available).
        /// </summary>
        protected MultiModalProcessor? Processor => _processor;

        /// <summary>
        /// Gets whether the model supports multimodal processing.
        /// </summary>
        protected bool IsMultiModal => _isMultiModal;

        /// <summary>
        /// Loads an ONNXRuntime GenAI model for TTS.
        /// </summary>
        /// <param name="modelPath">Path to the model directory.</param>
        public virtual void LoadGenAiModel(string modelPath)
        {
            if (!Directory.Exists(modelPath))
            {
                throw new DirectoryNotFoundException($"Model directory not found: {modelPath}");
            }

            _model?.Dispose();
            _tokenizer?.Dispose();
            _processor?.Dispose();

            _model = new Model(modelPath);
            
            // Try to create multimodal processor first, fall back to tokenizer
            try
            {
                _processor = _model.CreateMultiModalProcessor();
                _isMultiModal = true;
            }
            catch
            {
                _tokenizer = new Tokenizer(_model);
                _isMultiModal = false;
            }

            OnModelLoaded();
        }

        /// <summary>
        /// Called when the model is loaded.
        /// </summary>
        protected virtual void OnModelLoaded()
        {
        }

        /// <summary>
        /// Creates generator parameters for audio synthesis.
        /// </summary>
        /// <param name="maxLength">Maximum audio length to generate.</param>
        /// <returns>Generator parameters configured for audio synthesis.</returns>
        protected virtual GeneratorParams CreateAudioGeneratorParams(int maxLength = 22050 * 10) // 10 seconds at 22kHz
        {
            var generatorParams = new GeneratorParams(_model!);
            
            // Configure for audio generation
            generatorParams.SetSearchOption("max_length", maxLength);
            generatorParams.SetSearchOption("do_sample", true);
            generatorParams.SetSearchOption("temperature", 0.7);
            generatorParams.SetSearchOption("top_p", 0.9);
            
            return generatorParams;
        }

        /// <summary>
        /// Tokenizes input text.
        /// </summary>
        /// <param name="text">Input text to tokenize.</param>
        /// <returns>Tokenized input as numpy array.</returns>
        protected virtual ReadOnlySpan<int> TokenizeText(string text)
        {
            if (_isMultiModal && _processor != null)
            {
                // For multimodal models, we might need special handling
                return ProcessMultiModalInput(text);
            }
            else
            {
                return _tokenizer!.Encode(text);
            }
        }

        /// <summary>
        /// Processes multimodal input (text + potentially other modalities).
        /// </summary>
        /// <param name="text">Input text.</param>
        /// <returns>Processed tokens.</returns>
        protected virtual ReadOnlySpan<int> ProcessMultiModalInput(string text)
        {
            // Default implementation for text-only
            // Override in derived classes for actual multimodal processing
            var tokenSequences = _processor!.ProcessText(text);
            return tokenSequences.Input_ids;
        }

        /// <summary>
        /// Converts generated tokens to audio waveform.
        /// This is model-specific and must be implemented by derived classes.
        /// </summary>
        /// <param name="tokens">Generated audio tokens.</param>
        /// <returns>Audio waveform as float array.</returns>
        protected abstract float[] TokensToAudio(ReadOnlySpan<int> tokens);

        /// <summary>
        /// Generates speech from text using the GenAI pattern.
        /// </summary>
        /// <param name="text">Input text to synthesize.</param>
        /// <returns>Generated audio waveform.</returns>
        public virtual float[] GenerateSpeech(string text)
        {
            if (string.IsNullOrWhiteSpace(text))
                throw new ArgumentException("Text cannot be null or empty.", nameof(text));

            var inputTokens = TokenizeText(text);
            var generatorParams = CreateAudioGeneratorParams();
            
            using var generator = new Generator(_model!, generatorParams);
            
            // Append input tokens
            generator.AppendTokens(inputTokens);

            var audioTokens = new List<int>();
            
            // Generate audio tokens
            while (!generator.IsDone())
            {
                generator.GenerateNextToken();
                var newTokens = generator.GetSequence(0);
                
                // Extract new tokens (skip input tokens)
                var newTokensStart = inputTokens.Length;
                if (newTokens.Length > newTokensStart)
                {
                    for (int i = newTokensStart; i < newTokens.Length; i++)
                    {
                        audioTokens.Add(newTokens[i]);
                    }
                }
            }

            // Convert tokens to audio
            return TokensToAudio(audioTokens.ToArray());
        }

        /// <summary>
        /// Asynchronously generates speech from text.
        /// </summary>
        /// <param name="text">Input text to synthesize.</param>
        /// <returns>Task containing generated audio waveform.</returns>
        public virtual async Task<float[]> GenerateSpeechAsync(string text)
        {
            return await Task.Run(() => GenerateSpeech(text));
        }

        /// <summary>
        /// Generates speech with streaming output.
        /// </summary>
        /// <param name="text">Input text to synthesize.</param>
        /// <returns>Async enumerable of audio chunks.</returns>
        public virtual async IAsyncEnumerable<float[]> GenerateSpeechStreaming(string text)
        {
            if (string.IsNullOrWhiteSpace(text))
                throw new ArgumentException("Text cannot be null or empty.", nameof(text));

            var inputTokens = TokenizeText(text);
            var generatorParams = CreateAudioGeneratorParams();
            
            using var generator = new Generator(_model!, generatorParams);
            generator.AppendTokens(inputTokens);

            var tokenBuffer = new List<int>();
            const int chunkSize = 1024; // Process in chunks

            while (!generator.IsDone())
            {
                generator.GenerateNextToken();
                var newTokens = generator.GetSequence(0);
                
                // Extract new tokens
                var newTokensStart = inputTokens.Length + tokenBuffer.Count;
                if (newTokens.Length > newTokensStart)
                {
                    for (int i = newTokensStart; i < newTokens.Length; i++)
                    {
                        tokenBuffer.Add(newTokens[i]);
                    }
                }

                // Yield audio chunks when buffer is large enough
                if (tokenBuffer.Count >= chunkSize)
                {
                    var chunk = TokensToAudio(tokenBuffer.ToArray().AsSpan(0, chunkSize));
                    tokenBuffer.RemoveRange(0, chunkSize);
                    yield return chunk;
                }

                await Task.Yield(); // Allow other tasks to run
            }

            // Yield remaining tokens
            if (tokenBuffer.Count > 0)
            {
                var finalChunk = TokensToAudio(tokenBuffer.ToArray());
                yield return finalChunk;
            }
        }

        /// <inheritdoc />
        public override void LoadWeights(string path)
        {
            LoadGenAiModel(path);
        }

        /// <inheritdoc />
        public override void Dispose()
        {
            _processor?.Dispose();
            _tokenizer?.Dispose();
            _model?.Dispose();
            
            _processor = null;
            _tokenizer = null;
            _model = null;
            
            GC.SuppressFinalize(this);
        }
    }

    /// <summary>
    /// Configuration for TTS models using LLM backbones.
    /// </summary>
    public class LLMBackedTTSConfig : IModelConfig
    {
        public string ModelName { get; set; } = "LLM-TTS";
        public string ModelPath { get; set; } = "";
        public int SampleRate { get; set; } = 22050;
        public int AudioTokenVocabSize { get; set; } = 1024;
        public string AudioTokenizerPath { get; set; } = "";
        public Dictionary<string, object> Parameters { get; set; } = new();
        public DeviceConfiguration Device { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }
        public string Architecture { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }
        public string Version { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }
        public IDictionary<string, string> Metadata { get => throw new NotImplementedException(); set => throw new NotImplementedException(); }
    }

    /// <summary>
    /// Base class for TTS models that use LLM backbones (like Llama3, Qwen) for text understanding
    /// and separate audio tokenizers for speech synthesis.
    /// </summary>
    public abstract class LLMBackedTTSModel : OnnxGenAiTTSModelBase
    {
        private readonly LLMBackedTTSConfig _ttsConfig;

        /// <summary>
        /// Initializes a new instance of the <see cref="LLMBackedTTSModel"/> class.
        /// </summary>
        /// <param name="config">TTS configuration.</param>
        protected LLMBackedTTSModel(LLMBackedTTSConfig config) : base(config)
        {
            _ttsConfig = config;
        }

        /// <summary>
        /// Gets the TTS-specific configuration.
        /// </summary>
        protected LLMBackedTTSConfig TTSConfig => _ttsConfig;

        /// <summary>
        /// Creates generator parameters optimized for LLM-based TTS.
        /// </summary>
        /// <param name="maxLength">Maximum length for generation.</param>
        /// <returns>Generator parameters.</returns>
        protected override GeneratorParams CreateAudioGeneratorParams(int maxLength = 22050 * 10)
        {
            var generatorParams = base.CreateAudioGeneratorParams(maxLength);
            
            // LLM-specific parameters
            generatorParams.SetSearchOption("temperature", 0.8);
            generatorParams.SetSearchOption("top_p", 0.95);
            generatorParams.SetSearchOption("repetition_penalty", 1.1);
            
            return generatorParams;
        }

        /// <summary>
        /// Processes text using the LLM backbone to generate semantic representations.
        /// </summary>
        /// <param name="text">Input text.</param>
        /// <returns>Semantic tokens that can be converted to audio.</returns>
        protected virtual ReadOnlySpan<int> ProcessTextWithLLM(string text)
        {
            // Add special tokens for TTS tasks
            var ttsPrompt = $"<|tts_start|>{text}<|tts_end|>";
            return TokenizeText(ttsPrompt);
        }

        /// <summary>
        /// Converts LLM-generated semantic tokens to audio tokens.
        /// </summary>
        /// <param name="semanticTokens">Semantic tokens from LLM.</param>
        /// <returns>Audio tokens ready for vocoding.</returns>
        protected abstract ReadOnlySpan<int> SemanticToAudioTokens(ReadOnlySpan<int> semanticTokens);

        /// <summary>
        /// Converts audio tokens to waveform using a neural vocoder.
        /// </summary>
        /// <param name="audioTokens">Audio tokens.</param>
        /// <returns>Audio waveform.</returns>
        protected abstract float[] AudioTokensToWaveform(ReadOnlySpan<int> audioTokens);

        /// <summary>
        /// Converts generated tokens to audio for LLM-backed models.
        /// </summary>
        /// <param name="tokens">Generated tokens from the LLM.</param>
        /// <returns>Audio waveform.</returns>
        protected override float[] TokensToAudio(ReadOnlySpan<int> tokens)
        {
            // For LLM-backed TTS, we have a two-stage process:
            // 1. LLM generates semantic tokens
            // 2. Audio tokenizer converts to waveform
            
            var audioTokens = SemanticToAudioTokens(tokens);
            return AudioTokensToWaveform(audioTokens);
        }
    }
}
