namespace NeuralCodecs.Core.Configuration
{
    /// <summary>
    /// Defines configuration settings for neural network backends.
    /// </summary>
    public interface IBackendConfig
    {
        /// <summary>
        /// Gets or sets the device configuration for backend execution.
        /// </summary>
        DeviceConfiguration Device { get; set; }
        
        /// <summary>
        /// Gets or sets additional configuration options specific to each backend.
        /// </summary>
        IDictionary<string, object> Options { get; set; }
    }
}