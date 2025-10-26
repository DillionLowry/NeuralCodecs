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
}