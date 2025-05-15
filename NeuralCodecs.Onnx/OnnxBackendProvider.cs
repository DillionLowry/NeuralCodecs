using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Provides an ONNX Runtime backend implementation for neural network models.
    /// </summary>
    public class OnnxBackendProvider : BackendProviderBase
    {
        private IBackendConfig? _config;
        private static readonly Dictionary<Type, Func<IModelConfig, INeuralCodec>> _modelFactories = new();
        
        /// <summary>
        /// Initializes a new instance of the <see cref="OnnxBackendProvider"/> class.
        /// </summary>
        public OnnxBackendProvider() : base("ONNX")
        {
        }
          /// <inheritdoc />
        public override bool IsAvailable 
        { 
            get
            {
                try
                {
                    // Try to create a simple session to verify ONNX Runtime is available
                    using var options = new SessionOptions();
                    return true;
                }
                catch
                {
                    return false;
                }
            }
        }
        
        /// <inheritdoc />
        public override IEnumerable<DeviceType> SupportedDeviceTypes => new[]
        {
            DeviceType.CPU,
            DeviceType.CUDA
        };
        
        /// <inheritdoc />
        public override void Initialize(IBackendConfig config)
        {
            _config = config;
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
        }
          /// <inheritdoc />
        public override T CreateModel<T, U>(IModelConfig config)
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
                
            // Create a session options object based on device configuration
            var sessionOptions = CreateSessionOptions(config as IBackendConfig ?? _config);
            
            var model = CreateModel<T, U>(config);
            
            if (model is OnnxModelBase onnxModel)
            {
                onnxModel.LoadOnnxModel(path, sessionOptions);
            }
            else
            {
                throw new ArgumentException($"Model type '{typeof(T).Name}' is not an ONNX model.");
            }
              return model;
        }

        // ...existing code...
        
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
        public override T LoadModel<T>(string path, IModelConfig? config = null)
        {
            if (string.IsNullOrEmpty(path))
                throw new ArgumentException("Path cannot be null or empty.", nameof(path));
                
            // Create a session options object based on device configuration
            var sessionOptions = CreateSessionOptions(config as IBackendConfig ?? _config);
            
            T model;
            if (config != null)
            {
                model = CreateModel<T>(config);
            }
            else
            {
                model = CreateModel<T>();
            }
            
            if (model is OnnxModelBase onnxModel)
            {
                onnxModel.LoadOnnxModel(path, sessionOptions);
            }
            else
            {
                throw new ArgumentException($"Model type '{typeof(T).Name}' is not an ONNX model.");
            }
            
            return model;
        }

        private SessionOptions CreateSessionOptions(IBackendConfig? config)
        {
            var options = new SessionOptions();
            
            if (config != null)
            {
                switch (config.Device.Type)
                {
                    case DeviceType.CPU:
                        options.AppendExecutionProvider_CPU();
                        break;                    case DeviceType.CUDA:
                        options.AppendExecutionProvider_CUDA(config.Device.Index);
                        break;
                    default:
                        options.AppendExecutionProvider_CPU();
                        break;
                }
                
                // Apply any additional ONNX-specific options from the config
                if (config.Options != null)
                {
                    if (config.Options.TryGetValue("EnableMemoryPattern", out var enableMemoryPattern) && enableMemoryPattern is bool memPattern)
                    {
                        options.EnableMemoryPattern = memPattern;
                    }
                    
                    if (config.Options.TryGetValue("GraphOptimizationLevel", out var graphOptLevel) && graphOptLevel is string optLevelStr)
                    {
                        if (Enum.TryParse<GraphOptimizationLevel>(optLevelStr, out var optLevel))
                        {
                            options.GraphOptimizationLevel = optLevel;
                        }
                    }
                }
            }
            
            return options;
        }
    }
}