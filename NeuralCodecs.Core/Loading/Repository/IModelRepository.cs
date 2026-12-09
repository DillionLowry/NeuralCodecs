namespace NeuralCodecs.Core.Loading.Repository
{
    /// <summary>
    /// Defines operations for interacting with a model repository.
    /// </summary>
    public interface IModelRepository
    {
        /// <summary>
        /// Gets the path to a model file in the repository.
        /// </summary>
        /// <param name="modelId">Model identifier</param>
        /// <param name="revision">Model revision</param>
        /// <returns>Path to the model file</returns>
        Task<string> GetModelPath(string modelId, string revision);

        /// <summary>
        /// Retrieves metadata for a model.
        /// </summary>
        /// <param name="modelId">Model identifier</param>
        /// <param name="revision">Branch, tag, or commit to read</param>
        /// <returns>Model metadata</returns>
        Task<ModelMetadata> GetModelInfo(string modelId, string revision);

        /// <summary>
        /// Downloads a model from the repository.
        /// </summary>
        /// <param name="modelId">Model identifier</param>
        /// <param name="targetPath">Local path to save the model to</param>
        /// <param name="progress">Reports download status</param>
        /// <param name="options">Loading options for the download</param>
        Task DownloadModel(string modelId, string targetPath, IProgress<double> progress, ModelLoadOptions options);
    }
}