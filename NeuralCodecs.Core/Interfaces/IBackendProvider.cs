using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Core.Interfaces
{
    /// <summary>
    /// Defines a provider for neural network model backends.
    /// </summary>
    public interface IBackendProvider
    {
        /// <summary>
        /// Gets the name of the backend provider.
        /// </summary>
        string Name { get; }
        
        /// <summary>
        /// Gets a value indicating whether this backend is available on the current system.
        /// </summary>
        bool IsAvailable { get; }
        
        /// <summary>
        /// Gets the supported device types for this backend.
        /// </summary>
        IEnumerable<DeviceType> SupportedDeviceTypes { get; }
        
        /// <summary>
        /// Initializes the backend with the specified configuration.
        /// </summary>
        /// <param name="config">The backend configuration.</param>
        void Initialize(IBackendConfig config);
        
        /// <summary>
        /// Creates a neural codec model of the specified type.
        /// </summary>
        /// <typeparam name="T">The type of neural codec to create.</typeparam>
        /// <param name="config">The model configuration.</param>
        /// <returns>A new instance of the requested neural codec type.</returns>
        T CreateModel<T>(IModelConfig config) where T : INeuralCodec;
        
        /// <summary>
        /// Asynchronously creates a neural codec model of the specified type.
        /// </summary>
        /// <typeparam name="T">The type of neural codec to create.</typeparam>
        /// <param name="config">The model configuration.</param>
        /// <returns>A task that represents the asynchronous operation. The value of the TResult parameter contains the created model.</returns>
        Task<T> CreateModelAsync<T>(IModelConfig config) where T : INeuralCodec;
        
        /// <summary>
        /// Loads a neural codec model from the specified path.
        /// </summary>
        /// <typeparam name="T">The type of neural codec to load.</typeparam>
        /// <param name="path">The path to the model file or directory.</param>
        /// <param name="config">Optional model configuration. If not provided, will attempt to load from model metadata.</param>
        /// <returns>The loaded neural codec model.</returns>
        T LoadModel<T>(string path, IModelConfig? config = null) where T : INeuralCodec;
        
        /// <summary>
        /// Asynchronously loads a neural codec model from the specified path.
        /// </summary>
        /// <typeparam name="T">The type of neural codec to load.</typeparam>
        /// <param name="path">The path to the model file or directory.</param>
        /// <param name="config">Optional model configuration. If not provided, will attempt to load from model metadata.</param>
        /// <returns>A task that represents the asynchronous operation. The value of the TResult parameter contains the loaded model.</returns>
        Task<T> LoadModelAsync<T>(string path, IModelConfig? config = null) where T : INeuralCodec;
    }
}