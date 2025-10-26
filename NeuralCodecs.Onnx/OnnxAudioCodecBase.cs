using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Provides a base implementation for ONNX-based audio encoder-decoder models.
    /// </summary>
    public abstract class OnnxAudioCodecBase : OnnxModelBase, IAudioCodec
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="OnnxAudioCodecBase"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        protected OnnxAudioCodecBase(IModelConfig config) 
            : base(config)
        {
        }
        
        /// <inheritdoc />
        public abstract object Encode(float[] audio);
        
        /// <inheritdoc />
        public abstract float[] Decode(object latent);
        
        /// <inheritdoc />
        public virtual async Task<object> EncodeAsync(float[] audio)
        {
            return await Task.Run(() => Encode(audio));
        }
        
        /// <inheritdoc />
        public virtual async Task<float[]> DecodeAsync(object latent)
        {
            return await Task.Run(() => Decode(latent));
        }
    }
}