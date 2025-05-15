using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Interfaces;

namespace NeuralCodecs.Core
{
    /// <summary>
    /// Provides a base implementation for backend providers.
    /// </summary>
    public abstract class BackendProviderBase : IBackendProvider
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="BackendProviderBase"/> class.
        /// </summary>
        /// <param name="name">The name of the backend provider.</param>
        protected BackendProviderBase(string name)
        {
            Name = name;
        }
        
        /// <inheritdoc />
        public string Name { get; }
        
        /// <inheritdoc />
        public abstract bool IsAvailable { get; }
        
        /// <inheritdoc />
        public abstract IEnumerable<DeviceType> SupportedDeviceTypes { get; }
        
        /// <inheritdoc />
        public abstract void Initialize(IBackendConfig config);        /// <inheritdoc />
        public abstract T CreateModel<T>(IModelConfig config) where T : INeuralCodec;
        
        /// <inheritdoc />
        public virtual Task<T> CreateModelAsync<T>(IModelConfig config) where T : INeuralCodec
        {
            return Task.FromResult(CreateModel<T>(config));
        }

        /// <inheritdoc />
        public abstract T LoadModel<T>(string path, IModelConfig? config = null) where T : INeuralCodec;
        
        /// <inheritdoc />
        public virtual Task<T> LoadModelAsync<T>(string path, IModelConfig? config = null) where T : INeuralCodec
        {
            return Task.FromResult(LoadModel<T>(path, config));
        }

        // Extended methods with additional type parameters for backward compatibility
        public abstract T CreateModel<T, U>(IModelConfig config) where T : INeuralCodec where U : IModelConfig;
        public abstract T CreateModel<T>() where T : INeuralCodec;
        public abstract T LoadModel<T, U>(string path, U config) where T : INeuralCodec where U : IModelConfig;

        public virtual Task<T> CreateModelAsync<T, U>(IModelConfig config) where T : INeuralCodec where U : IModelConfig
        {
            return Task.FromResult(CreateModel<T, U>(config));
        }

        public virtual Task<T> LoadModelAsync<T, U>(string path, U config) where T : INeuralCodec where U : IModelConfig
        {
            return Task.FromResult(LoadModel<T, U>(path, config));
        }
    }
}