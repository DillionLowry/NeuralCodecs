using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Provides a base implementation for ONNX-based text-to-speech models.
    /// </summary>
    public abstract class OnnxTTSModelBase : OnnxModelBase, ITTSModel
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="OnnxTTSModelBase"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        protected OnnxTTSModelBase(IModelConfig config) 
            : base(config)
        {
        }
        
        /// <inheritdoc />
        public abstract float[] GenerateSpeech(string text);
        
        /// <inheritdoc />
        public virtual async Task<float[]> GenerateSpeechAsync(string text)
        {
            return await Task.Run(() => GenerateSpeech(text));
        }
        
        /// <inheritdoc />
        public abstract IAsyncEnumerable<float[]> GenerateSpeechStreaming(string text);
    }
}