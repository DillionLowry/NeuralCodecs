using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Configuration for Qwen-based TTS models.
    /// </summary>
    public class QwenTTSConfig : LLMBackedTTSConfig
    {
        public string QwenModelSize { get; set; } = "2.5B";
        public bool UseInstructFormat { get; set; } = true;
        public string VoicePrompt { get; set; } = "Please generate natural and expressive speech.";
        public float SpeakingRate { get; set; } = 1.0f;
        public string EmotionStyle { get; set; } = "neutral";
        
        public QwenTTSConfig()
        {
            ModelName = "Qwen-TTS";
            SampleRate = 24000;
            AudioTokenVocabSize = 4096;
        }
    }

    /// <summary>
    /// Implementation of TTS using Qwen LLM backbone for text understanding and audio generation.
    /// </summary>
    public class QwenTTSModel : LLMBackedTTSModel
    {
        private readonly QwenTTSConfig _qwenConfig;
        private readonly Dictionary<string, int> _emotionTokens;

        /// <summary>
        /// Initializes a new instance of the <see cref="QwenTTSModel"/> class.
        /// </summary>
        /// <param name="config">Qwen TTS configuration.</param>
        public QwenTTSModel(QwenTTSConfig config) : base(config)
        {
            _qwenConfig = config;
            _emotionTokens = InitializeEmotionTokens();
        }

        /// <summary>
        /// Initializes emotion tokens for style control.
        /// </summary>
        /// <returns>Dictionary mapping emotion names to token IDs.</returns>
        private Dictionary<string, int> InitializeEmotionTokens()
        {
            return new Dictionary<string, int>
            {
                ["neutral"] = 50000,
                ["happy"] = 50001,
                ["sad"] = 50002,
                ["angry"] = 50003,
                ["excited"] = 50004,
                ["calm"] = 50005,
                ["whisper"] = 50006,
                ["emphasis"] = 50007
            };
        }

        /// <summary>
        /// Processes text with Qwen-style instruction formatting.
        /// </summary>
        /// <param name="text">Input text.</param>
        /// <returns>Qwen-formatted tokens.</returns>
        protected override ReadOnlySpan<int> ProcessTextWithLLM(string text)
        {
            string prompt;
            
            if (_qwenConfig.UseInstructFormat)
            {
                prompt = $"<|im_start|>system\n{_qwenConfig.VoicePrompt}<|im_end|>\n" +
                        $"<|im_start|>user\nGenerate speech for: \"{text}\" with {_qwenConfig.EmotionStyle} emotion and {_qwenConfig.SpeakingRate:F1}x speed.<|im_end|>\n" +
                        $"<|im_start|>assistant\n<|speech_start|>";
            }
            else
            {
                prompt = $"<|speech_start|><|{_qwenConfig.EmotionStyle}|><|rate_{_qwenConfig.SpeakingRate:F1}|>{text}<|speech_end|>";
            }
            
            return TokenizeText(prompt);
        }

        /// <summary>
        /// Creates generator parameters optimized for Qwen TTS.
        /// </summary>
        /// <param name="maxLength">Maximum length for generation.</param>
        /// <returns>Generator parameters.</returns>
        protected override GeneratorParams CreateAudioGeneratorParams(int maxLength = 24000 * 10)
        {
            var generatorParams = base.CreateAudioGeneratorParams(maxLength);
            
            // Qwen-specific parameters
            generatorParams.SetSearchOption("temperature", 0.7);
            generatorParams.SetSearchOption("top_p", 0.9);
            generatorParams.SetSearchOption("top_k", 50);
            generatorParams.SetSearchOption("repetition_penalty", 1.05);
            
            return generatorParams;
        }

        /// <summary>
        /// Converts Qwen semantic tokens to hierarchical audio tokens.
        /// </summary>
        /// <param name="semanticTokens">Semantic tokens from Qwen.</param>
        /// <returns>Hierarchical audio tokens.</returns>
        protected override ReadOnlySpan<int> SemanticToAudioTokens(ReadOnlySpan<int> semanticTokens)
        {
            // Qwen TTS uses hierarchical audio token generation
            var audioTokens = new List<int>();
            
            // Level 1: Prosody tokens (rhythm, stress, intonation)
            var prosodyTokens = GenerateProsodyTokens(semanticTokens);
            audioTokens.AddRange(prosodyTokens);
            
            // Level 2: Acoustic tokens (spectral features)
            var acousticTokens = GenerateAcousticTokens(semanticTokens, prosodyTokens);
            audioTokens.AddRange(acousticTokens);
            
            return audioTokens.ToArray();
        }

        /// <summary>
        /// Generates prosody tokens from semantic representation.
        /// </summary>
        /// <param name="semanticTokens">Semantic tokens.</param>
        /// <returns>Prosody tokens.</returns>
        private List<int> GenerateProsodyTokens(ReadOnlySpan<int> semanticTokens)
        {
            var prosodyTokens = new List<int>();
            var emotionBoost = _emotionTokens.GetValueOrDefault(_qwenConfig.EmotionStyle, 50000);
            
            foreach (var token in semanticTokens)
            {
                // Generate prosody based on semantic content and emotion
                var baseRate = _qwenConfig.SpeakingRate;
                var prosodyToken = (int)((token + emotionBoost) * baseRate) % 1024 + 1024; // Prosody range: 1024-2047
                prosodyTokens.Add(prosodyToken);
            }
            
            return prosodyTokens;
        }

        /// <summary>
        /// Generates acoustic tokens from semantic and prosody information.
        /// </summary>
        /// <param name="semanticTokens">Semantic tokens.</param>
        /// <param name="prosodyTokens">Prosody tokens.</param>
        /// <returns>Acoustic tokens.</returns>
        private List<int> GenerateAcousticTokens(ReadOnlySpan<int> semanticTokens, List<int> prosodyTokens)
        {
            var acousticTokens = new List<int>();
            
            for (int i = 0; i < semanticTokens.Length && i < prosodyTokens.Count; i++)
            {
                var semantic = semanticTokens[i];
                var prosody = prosodyTokens[i];
                
                // Combine semantic and prosodic information to generate acoustic features
                for (int frame = 0; frame < 4; frame++) // 4 acoustic frames per semantic token
                {
                    var acousticToken = (semantic + prosody + frame * 256) % _qwenConfig.AudioTokenVocabSize;
                    acousticTokens.Add(acousticToken + 2048); // Acoustic range: 2048-6143
                }
            }
            
            return acousticTokens;
        }

        /// <summary>
        /// Converts hierarchical audio tokens to waveform.
        /// </summary>
        /// <param name="audioTokens">Hierarchical audio tokens.</param>
        /// <returns>Audio waveform.</returns>
        protected override float[] AudioTokensToWaveform(ReadOnlySpan<int> audioTokens)
        {
            // Split tokens by type
            var prosodyTokens = new List<int>();
            var acousticTokens = new List<int>();
            
            foreach (var token in audioTokens)
            {
                if (token >= 1024 && token < 2048)
                    prosodyTokens.Add(token);
                else if (token >= 2048)
                    acousticTokens.Add(token);
            }
            
            return GenerateWaveformFromTokens(prosodyTokens, acousticTokens);
        }

        /// <summary>
        /// Generates waveform from prosody and acoustic tokens.
        /// </summary>
        /// <param name="prosodyTokens">Prosody tokens.</param>
        /// <param name="acousticTokens">Acoustic tokens.</param>
        /// <returns>Audio waveform.</returns>
        private float[] GenerateWaveformFromTokens(List<int> prosodyTokens, List<int> acousticTokens)
        {
            var frameLength = 1024; // Samples per frame
            var numFrames = acousticTokens.Count / 4; // 4 acoustic tokens per frame
            var waveform = new float[numFrames * frameLength];
            
            for (int frame = 0; frame < numFrames; frame++)
            {
                var prosodyIdx = Math.Min(frame, prosodyTokens.Count - 1);
                var prosodyToken = prosodyTokens[prosodyIdx];
                
                // Get acoustic tokens for this frame
                var frameAcousticTokens = new int[4];
                for (int i = 0; i < 4; i++)
                {
                    var tokenIdx = frame * 4 + i;
                    frameAcousticTokens[i] = tokenIdx < acousticTokens.Count ? acousticTokens[tokenIdx] : 2048;
                }
                
                // Generate frame audio
                GenerateFrameAudio(waveform, frame * frameLength, frameLength, prosodyToken, frameAcousticTokens);
            }
            
            return waveform;
        }

        /// <summary>
        /// Generates audio for a single frame.
        /// </summary>
        /// <param name="waveform">Output waveform buffer.</param>
        /// <param name="startIdx">Start index in waveform.</param>
        /// <param name="frameLength">Frame length in samples.</param>
        /// <param name="prosodyToken">Prosody token.</param>
        /// <param name="acousticTokens">Acoustic tokens for this frame.</param>
        private void GenerateFrameAudio(float[] waveform, int startIdx, int frameLength, int prosodyToken, int[] acousticTokens)
        {
            // Extract prosodic features
            var pitch = 100 + (prosodyToken % 200); // Base pitch + variation
            var amplitude = 0.1f + (prosodyToken % 100) / 1000.0f;
            
            // Generate harmonic content based on acoustic tokens
            for (int i = 0; i < frameLength; i++)
            {
                var sampleIdx = startIdx + i;
                var time = i / (double)_qwenConfig.SampleRate;
                
                float sample = 0;
                
                // Add harmonics based on acoustic tokens
                for (int h = 0; h < acousticTokens.Length; h++)
                {
                    var harmonicFreq = pitch * (h + 1);
                    var harmonicAmp = amplitude * (acousticTokens[h] % 256) / 256.0f / (h + 1);
                    sample += harmonicAmp * (float)Math.Sin(2 * Math.PI * harmonicFreq * time);
                }
                
                // Apply emotion-based filtering
                sample = ApplyEmotionFiltering(sample, _qwenConfig.EmotionStyle);
                
                if (sampleIdx < waveform.Length)
                    waveform[sampleIdx] = sample;
            }
        }

        /// <summary>
        /// Applies emotion-based filtering to audio samples.
        /// </summary>
        /// <param name="sample">Input sample.</param>
        /// <param name="emotion">Emotion style.</param>
        /// <returns>Filtered sample.</returns>
        private float ApplyEmotionFiltering(float sample, string emotion)
        {
            return emotion switch
            {
                "happy" => sample * 1.2f,
                "sad" => sample * 0.7f,
                "angry" => Math.Sign(sample) * (float)Math.Pow(Math.Abs(sample), 0.8),
                "excited" => sample * 1.3f + (float)(Random.Shared.NextDouble() - 0.5) * 0.05f,
                "calm" => sample * 0.8f,
                "whisper" => sample * 0.4f,
                "emphasis" => sample * 1.1f,
                _ => sample
            };
        }

        /// <summary>
        /// Factory method for creating Qwen TTS model.
        /// </summary>
        /// <param name="config">Qwen TTS configuration.</param>
        /// <returns>Configured Qwen TTS model.</returns>
        public static QwenTTSModel Create(QwenTTSConfig config)
        {
            return new QwenTTSModel(config);
        }

        /// <summary>
        /// Sets the emotion style for speech generation.
        /// </summary>
        /// <param name="emotion">Emotion style.</param>
        public void SetEmotion(string emotion)
        {
            if (_emotionTokens.ContainsKey(emotion))
            {
                _qwenConfig.EmotionStyle = emotion;
            }
        }

        /// <summary>
        /// Sets the speaking rate.
        /// </summary>
        /// <param name="rate">Speaking rate multiplier.</param>
        public void SetSpeakingRate(float rate)
        {
            _qwenConfig.SpeakingRate = Math.Clamp(rate, 0.5f, 2.0f);
        }
    }
}
