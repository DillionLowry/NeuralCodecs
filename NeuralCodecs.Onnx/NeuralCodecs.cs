using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Static class for creating and working with ONNX models.
    /// </summary>
    public static class NeuralCodecs
    {
        private static readonly OnnxBackendProvider _provider = new();
        
        static NeuralCodecs()
        {
            // Auto-register the ONNX provider
            Core.BackendRegistry.RegisterProvider(_provider);
        }
        
        /// <summary>
        /// Initializes the ONNX backend with the specified configuration.
        /// </summary>
        /// <param name="config">The backend configuration.</param>
        public static void Initialize(IBackendConfig config)
        {
            _provider.Initialize(config);
        }
        
        /// <summary>
        /// Creates an ONNX model of the specified type.
        /// </summary>
        /// <typeparam name="T">The type of model to create.</typeparam>
        /// <param name="config">The model configuration.</param>
        /// <returns>A new instance of the requested model type.</returns>
        public static T CreateModel<T>(IModelConfig config) where T : INeuralCodec
        {
            return _provider.CreateModel<T>(config);
        }
        
        /// <summary>
        /// Loads an ONNX model of the specified type from the specified path.
        /// </summary>
        /// <typeparam name="T">The type of model to load.</typeparam>
        /// <param name="path">The path to the model file.</param>
        /// <param name="config">Optional model configuration. If not provided, will attempt to load from model metadata.</param>
        /// <returns>The loaded model instance.</returns>
        public static T LoadModel<T>(string path, IModelConfig? config = null) where T : INeuralCodec
        {
            return _provider.LoadModel<T>(path, config);
        }
        
        /// <summary>
        /// Asynchronously loads an ONNX model of the specified type from the specified path.
        /// </summary>
        /// <typeparam name="T">The type of model to load.</typeparam>
        /// <param name="path">The path to the model file.</param>
        /// <param name="config">Optional model configuration. If not provided, will attempt to load from model metadata.</param>
        /// <returns>A task that represents the asynchronous operation. The value of the TResult parameter contains the loaded model instance.</returns>
        public static Task<T> LoadModelAsync<T>(string path, IModelConfig? config = null) where T : INeuralCodec
        {
            return _provider.LoadModelAsync<T>(path, config);
        }
        
        /// <summary>
        /// Registers a model factory for creating ONNX models of the specified type.
        /// </summary>
        /// <typeparam name="T">The type of model to register.</typeparam>
        /// <param name="factory">A factory function that creates models of the specified type.</param>
        public static void RegisterModelFactory<T>(Func<IModelConfig, T> factory) where T : INeuralCodec
        {
            OnnxBackendProvider.RegisterModelFactory(factory);
        }
    }
}