using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using System.Text;

namespace NeuralCodecs.Onnx
{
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