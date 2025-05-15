using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Interfaces;
using System.Collections.Concurrent;

namespace NeuralCodecs.Core
{
    /// <summary>
    /// Provides a central registry for neural network backend providers.
    /// </summary>
    public static class BackendRegistry
    {
        private static readonly ConcurrentDictionary<string, IBackendProvider> _providers = new(StringComparer.OrdinalIgnoreCase);
        
        /// <summary>
        /// Gets all registered backend providers.
        /// </summary>
        public static IEnumerable<IBackendProvider> Providers => _providers.Values;
        
        /// <summary>
        /// Registers a backend provider.
        /// </summary>
        /// <param name="provider">The backend provider to register.</param>
        /// <exception cref="ArgumentException">Thrown if a provider with the same name is already registered.</exception>
        public static void RegisterProvider(IBackendProvider provider)
        {
            if (!_providers.TryAdd(provider.Name, provider))
            {
                throw new ArgumentException($"A provider with the name '{provider.Name}' is already registered.", nameof(provider));
            }
        }
        
        /// <summary>
        /// Gets a backend provider by name.
        /// </summary>
        /// <param name="name">The name of the provider.</param>
        /// <returns>The requested backend provider, or null if not found.</returns>
        public static IBackendProvider? GetProvider(string name)
        {
            _providers.TryGetValue(name, out var provider);
            return provider;
        }
        
        /// <summary>
        /// Gets all available backend providers that support the specified device type.
        /// </summary>
        /// <param name="deviceType">The device type to check support for.</param>
        /// <returns>A collection of backend providers that support the specified device type.</returns>
        public static IEnumerable<IBackendProvider> GetAvailableProviders(DeviceType deviceType)
        {
            return _providers.Values.Where(p => p.IsAvailable && p.SupportedDeviceTypes.Contains(deviceType));
        }
        
        /// <summary>
        /// Creates a model using the specified backend provider.
        /// </summary>
        /// <typeparam name="T">The type of neural codec to create.</typeparam>
        /// <param name="providerName">The name of the backend provider.</param>
        /// <param name="config">The model configuration.</param>
        /// <returns>A new instance of the requested neural codec type.</returns>
        /// <exception cref="ArgumentException">Thrown if the specified provider is not found.</exception>
        public static T CreateModel<T>(string providerName, IModelConfig config) where T : INeuralCodec
        {
            var provider = GetProvider(providerName) ?? 
                throw new ArgumentException($"No provider registered with the name '{providerName}'.", nameof(providerName));
            
            return provider.CreateModel<T>(config);
        }
        
        /// <summary>
        /// Asynchronously creates a model using the specified backend provider.
        /// </summary>
        /// <typeparam name="T">The type of neural codec to create.</typeparam>
        /// <param name="providerName">The name of the backend provider.</param>
        /// <param name="config">The model configuration.</param>
        /// <returns>A task that represents the asynchronous operation. The value of the TResult parameter contains the created model.</returns>
        /// <exception cref="ArgumentException">Thrown if the specified provider is not found.</exception>
        public static Task<T> CreateModelAsync<T>(string providerName, IModelConfig config) where T : INeuralCodec
        {
            var provider = GetProvider(providerName) ?? 
                throw new ArgumentException($"No provider registered with the name '{providerName}'.", nameof(providerName));
            
            return provider.CreateModelAsync<T>(config);
        }
        
        /// <summary>
        /// Loads a model from the specified path using the specified backend provider.
        /// </summary>
        /// <typeparam name="T">The type of neural codec to load.</typeparam>
        /// <param name="providerName">The name of the backend provider.</param>
        /// <param name="path">The path to the model file or directory.</param>
        /// <param name="config">Optional model configuration. If not provided, will attempt to load from model metadata.</param>
        /// <returns>The loaded neural codec model.</returns>
        /// <exception cref="ArgumentException">Thrown if the specified provider is not found.</exception>
        public static T LoadModel<T>(string providerName, string path, IModelConfig? config = null) where T : INeuralCodec
        {
            var provider = GetProvider(providerName) ?? 
                throw new ArgumentException($"No provider registered with the name '{providerName}'.", nameof(providerName));
            
            return provider.LoadModel<T>(path, config);
        }
        
        /// <summary>
        /// Asynchronously loads a model from the specified path using the specified backend provider.
        /// </summary>
        /// <typeparam name="T">The type of neural codec to load.</typeparam>
        /// <param name="providerName">The name of the backend provider.</param>
        /// <param name="path">The path to the model file or directory.</param>
        /// <param name="config">Optional model configuration. If not provided, will attempt to load from model metadata.</param>
        /// <returns>A task that represents the asynchronous operation. The value of the TResult parameter contains the loaded model.</returns>
        /// <exception cref="ArgumentException">Thrown if the specified provider is not found.</exception>
        public static Task<T> LoadModelAsync<T>(string providerName, string path, IModelConfig? config = null) where T : INeuralCodec
        {
            var provider = GetProvider(providerName) ?? 
                throw new ArgumentException($"No provider registered with the name '{providerName}'.", nameof(providerName));
            
            return provider.LoadModelAsync<T>(path, config);
        }
    }
}