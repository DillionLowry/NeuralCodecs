using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Core
{
    /// <summary>
    /// Provides configuration for backend selection and initialization.
    /// </summary>
    public class BackendConfig : IBackendConfig
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="BackendConfig"/> class.
        /// </summary>
        public BackendConfig()
        {
            Device = new DeviceConfiguration { Type = DeviceType.CPU };
            Options = new Dictionary<string, object>();
        }
        
        /// <summary>
        /// Initializes a new instance of the <see cref="BackendConfig"/> class with the specified device type.
        /// </summary>
        /// <param name="deviceType">The device type to use.</param>
        public BackendConfig(DeviceType deviceType)
        {
            Device = new DeviceConfiguration { Type = deviceType };
            Options = new Dictionary<string, object>();
        }
        
        /// <summary>
        /// Initializes a new instance of the <see cref="BackendConfig"/> class with the specified device type and index.
        /// </summary>
        /// <param name="deviceType">The device type to use.</param>
        /// <param name="deviceIndex">The device index to use.</param>
        public BackendConfig(DeviceType deviceType, int deviceIndex)
        {
            Device = new DeviceConfiguration { Type = deviceType, Index = deviceIndex };
            Options = new Dictionary<string, object>();
        }
        
        /// <inheritdoc />
        public DeviceConfiguration Device { get; set; }
        
        /// <inheritdoc />
        public IDictionary<string, object> Options { get; set; }
        
        /// <summary>
        /// Adds or updates an option in the configuration.
        /// </summary>
        /// <param name="key">The option key.</param>
        /// <param name="value">The option value.</param>
        /// <returns>This instance for method chaining.</returns>
        public BackendConfig WithOption(string key, object value)
        {
            Options[key] = value;
            return this;
        }
        
        /// <summary>
        /// Creates a configuration for CPU execution.
        /// </summary>
        /// <returns>A new backend configuration for CPU execution.</returns>
        public static BackendConfig CPU()
        {
            return new BackendConfig(DeviceType.CPU);
        }
        
        /// <summary>
        /// Creates a configuration for CUDA execution.
        /// </summary>
        /// <param name="deviceIndex">Optional CUDA device index. If not specified, uses the default device (0).</param>
        /// <returns>A new backend configuration for CUDA execution.</returns>
        public static BackendConfig CUDA(int deviceIndex = 0)
        {
            return new BackendConfig(DeviceType.CUDA, deviceIndex);
        }
        
        /// <summary>
        /// Creates a configuration for the specified device type.
        /// </summary>
        /// <param name="deviceType">The device type to use.</param>
        /// <param name="deviceIndex">Optional device index. If not specified, uses the default device (0).</param>
        /// <returns>A new backend configuration for the specified device type.</returns>
        public static BackendConfig ForDevice(DeviceType deviceType, int? deviceIndex = null)
        {
            return new BackendConfig
            {
                Device = new DeviceConfiguration { Type = deviceType, Index = deviceIndex ?? 0 }
            };
        }
    }
}