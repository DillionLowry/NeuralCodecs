using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using System.Text;

namespace NeuralCodecs.Onnx
{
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
    }
}