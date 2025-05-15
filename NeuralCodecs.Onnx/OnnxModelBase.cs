using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Provides a base implementation for ONNX-based neural codec models.
    /// </summary>
    public abstract class OnnxModelBase : NeuralCodecBase
    {
        private InferenceSession? _session;
        
        /// <summary>
        /// Initializes a new instance of the <see cref="OnnxModelBase"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        protected OnnxModelBase(IModelConfig config) 
            : base(config, "ONNX")
        {
        }

        /// <summary>
        /// Gets the inference session for the ONNX model.
        /// </summary>
        protected InferenceSession Session => _session ?? throw new InvalidOperationException("ONNX model not loaded.");
        
        /// <summary>
        /// Loads an ONNX model from the specified path.
        /// </summary>
        /// <param name="path">The path to the ONNX model file.</param>
        /// <param name="sessionOptions">Optional session options.</param>
        public virtual void LoadOnnxModel(string path, SessionOptions? sessionOptions = null)
        {
            if (!File.Exists(path))
            {
                throw new FileNotFoundException("ONNX model file not found.", path);
            }

            _session?.Dispose();
            _session = new InferenceSession(path, sessionOptions ?? new SessionOptions());
            OnModelLoaded();
        }
        
        /// <summary>
        /// Asynchronously loads an ONNX model from the specified path.
        /// </summary>
        /// <param name="path">The path to the ONNX model file.</param>
        /// <param name="sessionOptions">Optional session options.</param>
        public virtual Task LoadOnnxModelAsync(string path, SessionOptions? sessionOptions = null)
        {
            LoadOnnxModel(path, sessionOptions);
            return Task.CompletedTask;
        }
        
        /// <summary>
        /// Called when the ONNX model is loaded.
        /// </summary>
        protected virtual void OnModelLoaded()
        {
        }
        
        /// <inheritdoc />
        public override void LoadWeights(string path)
        {
            LoadOnnxModel(path);
        }
        
        /// <inheritdoc />
        public override void Dispose()
        {
            _session?.Dispose();
            _session = null;
            GC.SuppressFinalize(this);
        }
    }
    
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