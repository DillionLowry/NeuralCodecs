using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Core.Loading
{
    /// <summary>
    /// Configuration options for model loading
    /// </summary>
    public record ModelLoadOptions
    {
        /// <summary>
        /// Target device for the model. Defaults to CPU.
        /// </summary>
        public DeviceConfiguration? Device { get; set; }

        /// <summary>
        /// Model revision/tag to load. Defaults to "main".
        /// </summary>
        public string Revision { get; set; } = "main";

        /// <summary>
        /// Whether to validate model state after loading. Default true.
        /// </summary>
        public bool ValidateModel { get; set; } = true;

        /// <summary>
        /// Whether to force redownload even if cached. Default false.
        /// </summary>
        public bool ForceReload { get; set; } = false;

        /// <summary>
        /// Optional authentication token for private models
        /// </summary>
        public string? AuthToken { get; set; }

        // TODO
        public bool HasConfigFile { get; set; }
        public bool RequireConfig { get; set; }

        /// <summary>
        /// Indicates the config is in a multi-file directory structure
        /// </summary>
        public bool IsMultiFileConfig { get; set; } = false;

        /// <summary>
        /// Specific config file name to prioritize (e.g., "generation_config.json")
        /// </summary>
        public string? PreferredConfigFile { get; set; } = null;

        /// <summary>
        /// Use auto-detection for config version and structure
        /// </summary>
        public bool AutoDetectConfig { get; set; } = true;

        /// <summary>
        /// Specific model file name to load (e.g., "pytorch_model.bin", "model.safetensors")
        /// </summary>
        public string? PreferredModelFile { get; set; } = null;

        /// <summary>
        /// Use the default model path from configuration if no path is provided
        /// </summary>
        public bool UseDefaultModelPath { get; set; } = false;

        /// <summary>
        /// Indicates the model uses sharded checkpoint format
        /// </summary>
        public bool IsShardedCheckpoint { get; set; } = false;

        /// <summary>
        /// Specific checkpoint filename (e.g., "model.safetensors.index.json")
        /// </summary>
        public string? CheckpointName { get; set; } = null;

        /// <summary>
        /// Strict loading mode for checkpoint parameters
        /// </summary>
        public bool StrictLoading { get; set; } = true;

        /// <summary>
        /// Parameters to skip during checkpoint loading
        /// </summary>
        public IList<string>? SkipParameters { get; set; } = null;

        /// <summary>
        /// Display progress bar during sharded loading
        /// </summary>
        public bool UseTqdm { get; set; } = true;
    }
}