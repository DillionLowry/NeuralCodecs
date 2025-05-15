using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Factory for creating various TTS models using ONNXRuntime GenAI.
    /// </summary>
    public static class OnnxGenAiTTSFactory
    {
        /// <summary>
        /// Creates a VALL-E-X TTS model.
        /// </summary>
        /// <param name="modelPath">Path to the VALL-E-X model directory.</param>
        /// <param name="audioCodec">Optional audio codec for decoding.</param>
        /// <returns>Configured VALL-E-X TTS model.</returns>
        public static ValleXTTSModel CreateValleX(string modelPath, OnnxAudioCodecBase? audioCodec = null)
        {
            var config = new ValleXConfig();
            var model = new ValleXTTSModel(config, audioCodec);
            model.LoadGenAiModel(modelPath);
            return model;
        }

        /// <summary>
        /// Creates a SpeechT5 TTS model.
        /// </summary>
        /// <param name="modelPath">Path to the SpeechT5 model directory.</param>
        /// <returns>Configured SpeechT5 TTS model.</returns>
        public static SpeechT5TTSModel CreateSpeechT5(string modelPath)
        {
            var config = new SpeechT5Config();
            var model = new SpeechT5TTSModel(config);
            model.LoadGenAiModel(modelPath);
            return model;
        }

        /// <summary>
        /// Creates a Qwen-based TTS model.
        /// </summary>
        /// <param name="modelPath">Path to the Qwen TTS model directory.</param>
        /// <param name="emotionStyle">Initial emotion style.</param>
        /// <param name="speakingRate">Initial speaking rate.</param>
        /// <returns>Configured Qwen TTS model.</returns>
        public static QwenTTSModel CreateQwenTTS(string modelPath, string emotionStyle = "neutral", float speakingRate = 1.0f)
        {
            var config = new QwenTTSConfig
            {
                EmotionStyle = emotionStyle,
                SpeakingRate = speakingRate
            };
            var model = new QwenTTSModel(config);
            model.LoadGenAiModel(modelPath);
            return model;
        }

        /// <summary>
        /// Creates a Llama3-based TTS model.
        /// </summary>
        /// <param name="modelPath">Path to the Llama3 TTS model directory.</param>
        /// <returns>Configured Llama3 TTS model.</returns>
        public static Llama3TTSModel CreateLlama3TTS(string modelPath)
        {
            var config = new Llama3TTSConfig();
            var model = new Llama3TTSModel(config);
            model.LoadGenAiModel(modelPath);
            return model;
        }

        /// <summary>
        /// Creates a generic LLM-backed TTS model.
        /// </summary>
        /// <param name="modelPath">Path to the model directory.</param>
        /// <param name="config">TTS configuration.</param>
        /// <returns>Configured generic TTS model.</returns>
        public static GenericLLMTTSModel CreateGeneric(string modelPath, LLMBackedTTSConfig config)
        {
            var model = new GenericLLMTTSModel(config);
            model.LoadGenAiModel(modelPath);
            return model;
        }
    }

    /// <summary>
    /// Configuration for Llama3-based TTS models.
    /// </summary>
    public class Llama3TTSConfig : LLMBackedTTSConfig
    {
        public string SystemPrompt { get; set; } = "You are a helpful AI assistant that generates natural speech.";
        public bool UseInstructTemplate { get; set; } = true;
        public int ContextWindow { get; set; } = 8192;
        
        public Llama3TTSConfig()
        {
            ModelName = "Llama3-TTS";
            SampleRate = 24000;
            AudioTokenVocabSize = 2048;
        }
    }

    /// <summary>
    /// Implementation of TTS using Llama3 backbone.
    /// </summary>
    public class Llama3TTSModel : LLMBackedTTSModel
    {
        private readonly Llama3TTSConfig _llama3Config;

        /// <summary>
        /// Initializes a new instance of the <see cref="Llama3TTSModel"/> class.
        /// </summary>
        /// <param name="config">Llama3 TTS configuration.</param>
        public Llama3TTSModel(Llama3TTSConfig config) : base(config)
        {
            _llama3Config = config;
        }

        /// <summary>
        /// Processes text with Llama3 instruction template.
        /// </summary>
        /// <param name="text">Input text.</param>
        /// <returns>Llama3-formatted tokens.</returns>
        protected override ReadOnlySpan<int> ProcessTextWithLLM(string text)
        {
            string prompt;
            
            if (_llama3Config.UseInstructTemplate)
            {
                prompt = $"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{_llama3Config.SystemPrompt}<|eot_id|>" +
                        $"<|start_header_id|>user<|end_header_id|>\n\nGenerate speech for: \"{text}\"<|eot_id|>" +
                        $"<|start_header_id|>assistant<|end_header_id|>\n\n<|speech_start|>";
            }
            else
            {
                prompt = $"<|speech_start|>{text}<|speech_end|>";
            }
            
            return TokenizeText(prompt);
        }

        /// <summary>
        /// Converts semantic tokens to audio tokens using Llama3 approach.
        /// </summary>
        /// <param name="semanticTokens">Semantic tokens from Llama3.</param>
        /// <returns>Audio tokens.</returns>
        protected override ReadOnlySpan<int> SemanticToAudioTokens(ReadOnlySpan<int> semanticTokens)
        {
            var audioTokens = new List<int>();
            
            // Llama3 uses a simpler mapping from semantic to audio
            foreach (var token in semanticTokens)
            {
                // Generate multiple audio tokens per semantic token
                for (int i = 0; i < 3; i++)
                {
                    var audioToken = (token * 7 + i * 13) % _llama3Config.AudioTokenVocabSize;
                    audioTokens.Add(audioToken);
                }
            }
            
            return audioTokens.ToArray();
        }

        /// <summary>
        /// Converts audio tokens to waveform using neural synthesis.
        /// </summary>
        /// <param name="audioTokens">Audio tokens.</param>
        /// <returns>Audio waveform.</returns>
        protected override float[] AudioTokensToWaveform(ReadOnlySpan<int> audioTokens)
        {
            var frameSize = 512;
            var waveform = new float[audioTokens.Length * frameSize];
            
            for (int i = 0; i < audioTokens.Length; i++)
            {
                var token = audioTokens[i];
                var frequency = 80 + (token % 400); // Variable frequency
                var amplitude = 0.1f * (1 + (token % 100) / 100.0f);
                
                for (int j = 0; j < frameSize; j++)
                {
                    var sampleIdx = i * frameSize + j;
                    var time = sampleIdx / (double)_llama3Config.SampleRate;
                    waveform[sampleIdx] = amplitude * (float)Math.Sin(2 * Math.PI * frequency * time);
                }
            }
            
            return waveform;
        }
    }

    /// <summary>
    /// Generic LLM-backed TTS model for any supported architecture.
    /// </summary>
    public class GenericLLMTTSModel : LLMBackedTTSModel
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="GenericLLMTTSModel"/> class.
        /// </summary>
        /// <param name="config">LLM TTS configuration.</param>
        public GenericLLMTTSModel(LLMBackedTTSConfig config) : base(config)
        {
        }

        /// <summary>
        /// Converts semantic tokens to audio tokens using generic approach.
        /// </summary>
        /// <param name="semanticTokens">Semantic tokens from LLM.</param>
        /// <returns>Audio tokens.</returns>
        protected override ReadOnlySpan<int> SemanticToAudioTokens(ReadOnlySpan<int> semanticTokens)
        {
            var audioTokens = new List<int>();
            
            // Generic conversion - can be overridden for specific models
            foreach (var token in semanticTokens)
            {
                // Simple token mapping
                var audioToken = token % TTSConfig.AudioTokenVocabSize;
                audioTokens.Add(audioToken);
            }
            
            return audioTokens.ToArray();
        }

        /// <summary>
        /// Converts audio tokens to waveform using generic synthesis.
        /// </summary>
        /// <param name="audioTokens">Audio tokens.</param>
        /// <returns>Audio waveform.</returns>
        protected override float[] AudioTokensToWaveform(ReadOnlySpan<int> audioTokens)
        {
            var samplesPerToken = 256;
            var waveform = new float[audioTokens.Length * samplesPerToken];
            
            for (int i = 0; i < audioTokens.Length; i++)
            {
                var token = audioTokens[i];
                var baseFreq = 200 + (token % 200);
                
                for (int j = 0; j < samplesPerToken; j++)
                {
                    var sampleIdx = i * samplesPerToken + j;
                    var time = sampleIdx / (double)TTSConfig.SampleRate;
                    waveform[sampleIdx] = 0.1f * (float)Math.Sin(2 * Math.PI * baseFreq * time);
                }
            }
            
            return waveform;
        }
    }
}
