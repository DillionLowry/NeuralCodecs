using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;
using System.Collections.Concurrent;
using TorchSharp;
using DeviceType = NeuralCodecs.Core.Configuration.DeviceType;

namespace NeuralCodecs.Torch
{
    /// <summary>
    /// Provides a PyTorch backend implementation for neural network models.
    /// </summary>
    public class TorchBackendProvider : BackendProviderBase
    {
        private static readonly ConcurrentDictionary<Type, Func<IModelConfig, INeuralCodec>> _modelFactories = new();
        private IBackendConfig? _config;
        
        /// <summary>
        /// Initializes a new instance of the <see cref="TorchBackendProvider"/> class.
        /// </summary>
        public TorchBackendProvider() : base("Torch")
        {
        }
          /// <inheritdoc />
        public override bool IsAvailable 
        { 
            get
            {
                try
                {
                    // Try to access torch to see if it's available
                    _ = torch.rand(1);
                    return true;
                }
                catch
                {
                    return false;
                }
            }
        }
          /// <inheritdoc />
        public override IEnumerable<DeviceType> SupportedDeviceTypes 
        { 
            get
            {
                var supported = new List<DeviceType> { DeviceType.CPU };
                
                try
                {
                    if (torch.cuda.is_available())
                    {
                        supported.Add(DeviceType.CUDA);
                    }
                }
                catch
                {
                    // CUDA not available, ignore
                }
                
                return supported;
            }
        }
        
        /// <inheritdoc />
        public override void Initialize(IBackendConfig config)
        {
            _config = config;

            // Apply any torch-specific initialization
            if (config.Device.Type == DeviceType.CUDA)
            {
                if (!torch.cuda.is_available())
                {
                    throw new InvalidOperationException("CUDA requested but not available.");
                }
                
                //// Set the current CUDA device if specified
                //if (config.Device.Index.HasValue)
                //{
                //    torch.cuda.de(config.Device.Index.Value);
                //}
            }
        }
          /// <summary>
        /// Registers a model factory for creating models of the specified type.
        /// </summary>
        /// <typeparam name="T">The type of model to register.</typeparam>
        /// <param name="factory">A factory function that creates models of the specified type.</param>
        /// <exception cref="ArgumentNullException">Thrown when factory is null.</exception>
        public static void RegisterModelFactory<T>(Func<IModelConfig, T> factory) where T : INeuralCodec
        {
            if (factory == null)
                throw new ArgumentNullException(nameof(factory));
                
            _modelFactories[typeof(T)] = config => factory(config);
        }
        
        /// <summary>
        /// Checks if a model factory is registered for the specified type.
        /// </summary>
        /// <typeparam name="T">The type of model to check.</typeparam>
        /// <returns>True if a factory is registered, false otherwise.</returns>
        public static bool IsModelFactoryRegistered<T>() where T : INeuralCodec
        {
            return _modelFactories.ContainsKey(typeof(T));
        }/// <inheritdoc />
        public override T CreateModel<T, U>(IModelConfig config)
        {
            if (_modelFactories.TryGetValue(typeof(T), out var factory))
            {
                return (T)factory(config);
            }
            
            throw new ArgumentException($"No factory registered for model type '{typeof(T).Name}'.");
        }
        
        /// <inheritdoc />
        public override T CreateModel<T>(IModelConfig config)
        {
            if (_modelFactories.TryGetValue(typeof(T), out var factory))
            {
                return (T)factory(config);
            }
            
            throw new ArgumentException($"No factory registered for model type '{typeof(T).Name}'.");
        }
        
        /// <inheritdoc />
        public override T CreateModel<T>()
        {
            // Try to create with default constructor
            try
            {
                return Activator.CreateInstance<T>();
            }
            catch (Exception ex)
            {
                throw new ArgumentException($"Cannot create model type '{typeof(T).Name}' without configuration. Model must have a parameterless constructor or be registered with a factory.", ex);
            }
        }
          /// <inheritdoc />
        public override T LoadModel<T, U>(string path, U config)
        {
            if (string.IsNullOrEmpty(path))
                throw new ArgumentException("Path cannot be null or empty.", nameof(path));
            if (config == null)
                throw new ArgumentNullException(nameof(config));
                
            try
            {
                // Create the model first using our factory
                var model = CreateModel<T, U>(config);
                
                // Load weights using the model's LoadWeights method
                model.LoadWeights(path);
                
                return model;
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException($"Failed to load model from '{path}' with config type '{typeof(U).Name}'.", ex);
            }
        }
        
        /// <inheritdoc />
        public override T LoadModel<T>(string path, IModelConfig? config = null)
        {
            if (string.IsNullOrEmpty(path))
                throw new ArgumentException("Path cannot be null or empty.", nameof(path));
                
            try
            {
                T model;
                if (config != null)
                {
                    // Create the model using the provided configuration
                    model = CreateModel<T>(config);
                }
                else
                {
                    // Create the model with default constructor if no config provided
                    model = CreateModel<T>();
                }
                
                // Load weights using the model's LoadWeights method
                model.LoadWeights(path);
                
                return model;
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException($"Failed to load model from '{path}' with config.", ex);
            }
        }
    }
}