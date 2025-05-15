using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Core
{
    /// <summary>
    /// Provides a base implementation for neural codec models.
    /// </summary>
    public abstract class NeuralCodecBase : INeuralCodec
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="NeuralCodecBase"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        /// <param name="backendName">The name of the backend provider.</param>
        protected NeuralCodecBase(IModelConfig config, string backendName)
        {
            Config = config;
            BackendName = backendName;
        }
        
        /// <inheritdoc />
        public IModelConfig Config { get; }
        
        /// <inheritdoc />
        public string BackendName { get; }
        
        /// <inheritdoc />
        public abstract void LoadWeights(string path);
        
        /// <inheritdoc />
        public abstract void Dispose();
    }
    
    /// <summary>
    /// Provides a base implementation for text-to-speech models.
    /// </summary>
    public abstract class TTSModelBase : NeuralCodecBase, ITTSModel
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="TTSModelBase"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        /// <param name="backendName">The name of the backend provider.</param>
        protected TTSModelBase(IModelConfig config, string backendName) 
            : base(config, backendName)
        {
        }
        
        /// <inheritdoc />
        public abstract float[] GenerateSpeech(string text);
        
        /// <inheritdoc />
        public virtual Task<float[]> GenerateSpeechAsync(string text)
        {
            return Task.FromResult(GenerateSpeech(text));
        }
        
        /// <inheritdoc />
        public abstract IAsyncEnumerable<float[]> GenerateSpeechStreaming(string text);
    }
    
    /// <summary>
    /// Provides a base implementation for audio encoder-decoder models.
    /// </summary>
    public abstract class AudioCodecBase : NeuralCodecBase, IAudioCodec
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="AudioCodecBase"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        /// <param name="backendName">The name of the backend provider.</param>
        protected AudioCodecBase(IModelConfig config, string backendName) 
            : base(config, backendName)
        {
        }
        
        /// <inheritdoc />
        public abstract object Encode(float[] audio);
        
        /// <inheritdoc />
        public abstract float[] Decode(object latent);
        
        /// <inheritdoc />
        public virtual Task<object> EncodeAsync(float[] audio)
        {
            return Task.FromResult(Encode(audio));
        }
        
        /// <inheritdoc />
        public virtual Task<float[]> DecodeAsync(object latent)
        {
            return Task.FromResult(Decode(latent));
        }
    }
}