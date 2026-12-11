using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Events;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Core.Validation;
using NeuralCodecs.Torch.Config;
using NeuralCodecs.Torch.Config.DAC;
using NeuralCodecs.Torch.Config.Encodec;
using NeuralCodecs.Torch.Config.SNAC;
using NeuralCodecs.Torch.Loading;
using NeuralCodecs.Torch.Models;
using NeuralCodecs.Torch.Modules.Encodec;
using System.Text.Json;

namespace NeuralCodecs.Torch;

/// <summary>
/// Provides functionality to load and manage PyTorch-based neural network models. Handles both
/// local and remote model loading, caching, and validation.
/// </summary>
/// <remarks>
/// Remote models are downloaded and cached by <see cref="ModelHub"/>. A source of the form <c>owner/name</c> is a
/// Hugging Face repository. A <c>https://github.com/owner/name</c> address selects the assets of a release, with
/// the tag from <see cref="ModelLoadOptions.Revision"/> or the config's version. Any other address is one file.
/// </remarks>
public class TorchModelLoader : IModelLoader
{
    #region Fields

    /// <summary>Weight, config and vocabulary files downloaded from a repository.</summary>
    private static readonly string[] ModelFilePatterns =
        ["*.pt", "*.pth", "*.bin", "*.ckpt", "*.safetensors", "*.onnx", "*.json", "*.txt", "*.yml", "*.yaml"];

    private readonly ModelDownloadOptions _downloadOptions;
    private readonly ModelRegistry _registry;
    private readonly Dictionary<Type, object> _validators = new();

    private static readonly JsonSerializerOptions _jsonSerializerOptions = new JsonSerializerOptions
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        Converters = { new ModelConfigJsonConverter<IModelConfig>() }
    };

    #endregion Fields

    /// <summary>
    /// Initializes a new instance of the TorchModelLoader class.
    /// </summary>
    /// <param name="downloadOptions">Cache, token and network settings for remote models. Null uses the defaults.</param>
    /// <param name="validator">Optional model validator for configuration validation.</param>
    public TorchModelLoader(
        ModelDownloadOptions? downloadOptions = null,
        IModelValidator<IModelConfig>? validator = null)
    {
        _downloadOptions = downloadOptions ?? new ModelDownloadOptions();
        if (validator != null)
        {
            RegisterValidator(validator);
        }
        _registry = CreateDefaultRegistry();
    }

    /// <summary>
    /// Event raised when an error occurs during model loading or processing.
    /// </summary>
    public event EventHandler<LoadErrorEventArgs> OnError;

    /// <summary>
    /// Event raised to report progress during model loading operations.
    /// </summary>
    public event EventHandler<LoadProgressEventArgs> OnProgress;

    /// <summary>
    /// Clears the model cache for a specific model or all models.
    /// </summary>
    /// <param name="modelId">
    /// Optional model ID or address to clear specific model cache. If null, clears every folder the hub created.
    /// </param>
    public void ClearCache(string? modelId = null)
    {
        try
        {
            if (modelId is null)
                ModelHub.ClearCache(_downloadOptions);
            else
                ModelHub.ClearCache(ToSource(modelId, "main"), _downloadOptions);
        }
        catch (Exception ex)
        {
            OnError?.Invoke(this, new LoadErrorEventArgs(
                modelId ?? "all models",
                new LoadException("Failed to clear cache", ex)));
        }
    }

    /// <summary>
    /// Gets the default directory path used for caching models.
    /// </summary>
    /// <returns>The default cache directory path.</returns>
    public string GetDefaultCacheDirectory()
    {
        return ModelHub.ResolveCacheRoot(_downloadOptions);
    }

    /// <summary>
    /// Retrieves information about a model from either a local or remote source.
    /// </summary>
    /// <param name="source">The path or identifier of the model.</param>
    /// <returns>Model information if found; otherwise, null.</returns>
    public async Task<ModelMetadata?> GetModelInfo(string source)
    {
        try
        {
            if (IsLocalPath(source))
            {
                return GetLocalModelInfo(source);
            }
            else
            {
                return await GetRemoteModelInfo(source);
            }
        }
        catch (Exception ex)
        {
            OnError?.Invoke(this, new LoadErrorEventArgs(source, ex));
            return null;
        }
    }

    /// <summary>
    /// Determines if the provided source represents a local file path.
    /// </summary>
    /// <param name="source">The path to check.</param>
    /// <returns>True if the source is a local path; otherwise, false.</returns>
    public bool IsLocalPath(string source)
    {
        // Hugging Face model
        if (source.Count(c => c == '/') == 1 &&
            !source.Contains(':') &&  // No drive letter
            !source.StartsWith('/') && // Not absolute path
            !source.StartsWith('\\')) // Not UNC path
        {
            return false;
        }

        // Check if the source is a valid URI
        if (Uri.TryCreate(source, UriKind.Absolute, out var uriResult) &&
            (uriResult.Scheme == Uri.UriSchemeHttp || uriResult.Scheme == Uri.UriSchemeHttps))
        {
            return false;
        }

        // Check if the path is rooted (indicating a local path)
        return Path.IsPathRooted(source) || File.Exists(source);
    }

    /// <summary>
    /// Loads a model asynchronously from either a local or remote source.
    /// </summary>
    /// <typeparam name="TModel">The type of model to load.</typeparam>
    /// <typeparam name="TConfig">The type of configuration for the model.</typeparam>
    /// <param name="path">The path or identifier of the model to load.</param>
    /// <param name="config">Optional model configuration.</param>
    /// <param name="options">Optional loading options.</param>
    /// <returns>The loaded model instance.</returns>
    public async Task<TModel> LoadModelAsync<TModel, TConfig>(
        string path,
        TConfig? config = default,
        ModelLoadOptions? options = null)
        where TModel : class, IWeightLoadable
        where TConfig : class, IModelConfig
    {
        options ??= new ModelLoadOptions
        {
            Device = config?.Device,
            ValidateModel = config is null
        };

        var modelPath = path;
        if (!IsLocalPath(path))
        {
            try
            {
                modelPath = await GetRemoteModelPath(path, options, config?.Version);
            }
            catch (Exception ex) when (ex is not LoadException)
            {
                OnError?.Invoke(this, new LoadErrorEventArgs(path, ex));
                throw new LoadException($"Failed to load remote model: {path}. {ex.Message}", ex);
            }
        }

        config ??= await LoadAndValidateConfig<TConfig>(GetConfigPath(modelPath));
        return await LoadLocalModel<TModel, TConfig>(modelPath, config, options);
    }

    /// <summary>
    /// Loads a model using a custom factory method and configuration.
    /// </summary>
    /// <typeparam name="TModel">The type of model to load.</typeparam>
    /// <typeparam name="TConfig">The type of configuration for the model.</typeparam>
    /// <param name="path">The path or identifier of the model to load.</param>
    /// <param name="modelFactory">Factory function to create the model instance.</param>
    /// <param name="config">Model configuration.</param>
    /// <param name="options">Optional loading options.</param>
    /// <returns>The loaded model instance.</returns>
    public async Task<TModel> LoadModelAsync<TModel, TConfig>(
        string path,
        Func<IModelConfig, TModel> modelFactory,
        TConfig config,
        ModelLoadOptions? options = null)
        where TModel : class, IWeightLoadable
        where TConfig : class, IModelConfig
    {
        try
        {
            var model = modelFactory(config);

            await LoadWeights(model, path, options?.ValidateModel ?? false);

            if (_validators.TryGetValue(config.GetType(), out var validatorObj))
            {
                var validator = validatorObj as IModelValidator<IModelConfig>
                    ?? throw new ConfigurationException("Invalid model validator");

                var validationResult = await validator.ValidateModel(model, config);

                if (!validationResult.IsValid)
                {
                    throw new LoadException(
                        $"Model validation failed: {string.Join(", ", validationResult.Errors)}");
                }
            }

            return model;
        }
        catch (Exception ex)
        {
            OnError?.Invoke(this, new LoadErrorEventArgs(path, ex));
            throw new LoadException($"Failed to load model using custom factory: {path}", ex);
        }
    }

    /// <summary>
    /// Loads a model asynchronously without requiring a configuration. The model will be created
    /// with its built-in class defaults.
    /// </summary>
    /// <typeparam name="TModel">The type of model to load.</typeparam>
    /// <param name="path">The path or identifier of the model to load.</param>
    /// <param name="options">Optional loading options.</param>
    /// <returns>The loaded model instance.</returns>
    public async Task<TModel> LoadModelAsync<TModel>(string path, ModelLoadOptions? options = null)
        where TModel : class, IWeightLoadable
    {
        options ??= new ModelLoadOptions { ValidateModel = false };

        // Get the model path (handle remote models)
        string modelPath = path;
        if (!IsLocalPath(path))
        {
            modelPath = await GetRemoteModelPath(path, options);
        }

        // Verify the model file exists
        ThrowIfMissing(modelPath);

        try
        {
            // Instantiate the model using its default constructor
            var model = Activator.CreateInstance<TModel>();

            // Load the weights
            await LoadWeights(model, modelPath, options.ValidateModel);

            return model;
        }
        catch (MissingMethodException)
        {
            throw new LoadException($"Model type {typeof(TModel).Name} must have a parameterless constructor to load without configuration");
        }
        catch (Exception ex) when (ex is not (LoadException or CacheException))
        {
            OnError?.Invoke(this, new LoadErrorEventArgs(path, ex));
            throw new LoadException($"Failed to load model: {path}. {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Registers a validator for a specific model configuration type.
    /// </summary>
    /// <typeparam name="TConfig">The type of configuration to validate.</typeparam>
    /// <param name="validator">The validator instance.</param>
    public void RegisterValidator<TConfig>(IModelValidator<TConfig> validator)
        where TConfig : IModelConfig
    {
        _validators[typeof(TConfig)] = validator;
    }

    private static ModelRegistry CreateDefaultRegistry()
    {
        var registry = new ModelRegistry();

        registry.RegisterModel<SNAC, SNACConfig>((config) => new SNAC(config));
        registry.RegisterModel<DAC, DACConfig>((config) => new DAC(config));
        registry.RegisterModel<Encodec, EncodecConfig>((config) => new Encodec(config));
        registry.RegisterModel<EncodecLanguageModel, EncodecLanguageModelConfig>((config) => new EncodecLanguageModel(config));

        return registry;
    }

    private string GetConfigPath(string modelPath)
    {
        var configPath = Path.ChangeExtension(modelPath, ".json");
        if (!File.Exists(configPath))
        {
            configPath = Path.Combine(
                Path.GetDirectoryName(modelPath) ?? "",
                "config.json");
        }
        if (!File.Exists(configPath))
        {
            throw new FileNotFoundException($"Config file not found at {configPath}");
        }
        return configPath;
    }

    private ModelMetadata? GetLocalModelInfo(string path)
    {
        if (!File.Exists(path))
        {
            return null;
        }

        var fileInfo = new FileInfo(path);
        return new ModelMetadata
        {
            Source = path,
            IsCached = false, // Local file isn't considered cached
            LastModified = fileInfo.LastWriteTimeUtc,
            Size = fileInfo.Length,
            Backend = BackendType.Torch
        };
    }

    private async Task<ModelMetadata?> GetRemoteModelInfo(string source, string revision = "main")
    {
        try
        {
            var info = await ModelHub.GetInfoAsync(ToSource(source, revision), _downloadOptions);
            var modelFile = info.Files.FirstOrDefault(f => FileUtils.IsValidModelFile(f.Path))
                ?? (info.Files.Count == 1 ? info.Files[0] : null);
            var configFile = info.Files.FirstOrDefault(f => IsConfigFile(f.Path, modelFile?.Path));

            return new ModelMetadata
            {
                Source = source,
                IsCached = info.IsCached,
                LastModified = info.LastModified?.UtcDateTime ?? default,
                Author = info.Author ?? "",
                Tags = [.. info.Tags],
                Backend = BackendType.Torch,
                Size = modelFile?.Size ?? info.Size,
                FileName = modelFile?.Path ?? "",
                ConfigFileName = configFile?.Path ?? ""
            };
        }
        catch (Exception ex)
        {
            OnError?.Invoke(this, new LoadErrorEventArgs(source, ex));
            return null;
        }
    }

    /// <summary>
    /// Maps a model source string to a <see cref="ModelSource"/>.
    /// </summary>
    /// <param name="source">A Hugging Face id, a GitHub repository address, or a file address.</param>
    /// <param name="revision">Hugging Face revision or GitHub release tag. <c>main</c> selects the latest GitHub release.</param>
    /// <returns>The source.</returns>
    /// <exception cref="InvalidDataException">The source has none of these forms.</exception>
    internal static ModelSource ToSource(string source, string revision)
    {
        if (Uri.TryCreate(source, UriKind.Absolute, out var uri) &&
            (uri.Scheme == Uri.UriSchemeHttp || uri.Scheme == Uri.UriSchemeHttps))
        {
            var segments = uri.AbsolutePath.Trim('/').Split('/', StringSplitOptions.RemoveEmptyEntries);
            var isRepositoryPage = uri.Host.Equals("github.com", StringComparison.OrdinalIgnoreCase) &&
                segments.Length >= 2 && !(segments.Length >= 6 && segments[2] == "releases" && segments[3] == "download");
            if (!isRepositoryPage)
                return ModelSource.FromUrl(source);

            var tag = segments.Length > 4 && segments[2] == "releases" && segments[3] == "tag"
                ? Uri.UnescapeDataString(segments[4])
                : revision == "main" ? "latest" : revision;
            return ModelSource.GitHubRelease($"{segments[0]}/{segments[1]}", tag, ModelFilePatterns) with
            {
                Files = [],
                OptionalFiles = ModelFilePatterns,
            };
        }

        if (source.Count(c => c == '/') == 1 && !source.Contains(':'))
        {
            var patterns = ModelFilePatterns.Select(p => "**/" + p).ToArray();
            return new ModelSource(source, patterns, revision) with
            {
                Files = [],
                OptionalFiles = patterns,
            };
        }

        throw new InvalidDataException($"Unsupported model source: {source}");
    }

    /// <summary>
    /// Downloads a remote model into the cache and returns the local path of its model file.
    /// </summary>
    /// <param name="source">Hugging Face id, GitHub repository address or file address.</param>
    /// <param name="options">Loading options. Revision, AuthToken, ForceReload, PreferredModelFile, RequireConfig and ValidateModel apply.</param>
    /// <param name="configVersion">Config version, used as the GitHub release tag when no revision is set.</param>
    private async Task<string> GetRemoteModelPath(string source, ModelLoadOptions options, string? configVersion = null)
    {
        var revision = options.Revision ?? "main";
        var modelSource = ToSource(source, revision);
        if (modelSource.Host == ModelHost.GitHub && revision == "main" && !string.IsNullOrEmpty(configVersion))
            modelSource = modelSource with { Revision = configVersion };

        var downloadOptions = _downloadOptions with
        {
            AuthToken = options.AuthToken ?? _downloadOptions.AuthToken,
            ForceDownload = options.ForceReload || _downloadOptions.ForceDownload,
            Progress = new Progress<ModelDownloadProgress>(p =>
            {
                _downloadOptions.Progress?.Report(p);
                OnProgress?.Invoke(this, new LoadProgressEventArgs(source, p.TotalSize > 0 ? (double)p.TotalBytes / p.TotalSize : 0));
            }),
        };

        var model = await ModelHub.DownloadFilesAsync(modelSource, downloadOptions);
        var modelFile = SelectModelFile(model, options.PreferredModelFile)
            ?? throw new LoadException($"No model file found in {modelSource}. Downloaded: {string.Join(", ", model.Files)}");
        var modelPath = model.GetPath(modelFile);

        if (options.RequireConfig && !model.Files.Any(f => IsConfigFile(f, modelFile)))
            throw new LoadException($"{modelSource} has no config file for {modelFile}.");

        if (options.ValidateModel &&
            await FileUtils.DetectFileTypeFromContentsAsync(modelPath) is ModelFileType.Unknown)
        {
            throw new LoadException($"Failed to validate the file type of {modelPath}.");
        }

        return modelPath;
    }

    private static string? SelectModelFile(DownloadedModel model, string? preferred)
    {
        if (!string.IsNullOrEmpty(preferred))
        {
            var match = model.Files.FirstOrDefault(f => f.Split('/')[^1].Equals(preferred, StringComparison.Ordinal));
            if (match is not null)
                return match;
        }
        return model.Files.FirstOrDefault(FileUtils.IsValidModelFile)
            ?? (model.Files.Count == 1 ? model.Files[0] : null);
    }

    private static bool IsConfigFile(string path, string? modelPath)
    {
        var fileName = path.Split('/')[^1].ToLowerInvariant();
        if (!fileName.EndsWith(".json", StringComparison.Ordinal))
            return false;
        var modelName = modelPath is null ? "" : Path.GetFileNameWithoutExtension(modelPath).ToLowerInvariant();
        return fileName == "config.json" ||
               (modelName.Length > 0 && (fileName == $"{modelName}.json" || fileName == $"{modelName}_config.json")) ||
               fileName.Contains("config", StringComparison.Ordinal);
    }

    /// <summary>
    /// Throws when a model file is missing. A file missing from the download cache is reported as a cache error.
    /// </summary>
    private void ThrowIfMissing(string path)
    {
        if (File.Exists(path) || Directory.Exists(path))
            return;

        var cacheRoot = Path.GetFullPath(ModelHub.ResolveCacheRoot(_downloadOptions)) + Path.DirectorySeparatorChar;
        if (Path.GetFullPath(path).StartsWith(cacheRoot, StringComparison.OrdinalIgnoreCase))
            throw new CacheException($"Model file not found at {path}. Load it with ModelLoadOptions.ForceReload to download it again.", path);
        throw new LoadException($"Model file not found at {path}");
    }

    private async Task<TConfig> LoadAndValidateConfig<TConfig>(string path)
        where TConfig : IModelConfig
    {
        if (!File.Exists(path))
        {
            throw new LoadException($"Config file not found at {path}");
        }

        var config = await LoadConfig<TConfig>(path);

        if (_validators.TryGetValue(config.GetType(), out var validatorObj))
        {
            var validator = validatorObj as IModelValidator<IModelConfig>
                ?? throw new ConfigurationException("Invalid model validator");

            var configResult = validator.ValidateConfig(config);

            if (!configResult.IsValid)
            {
                throw new ConfigurationException(
                    $"Invalid model configuration: {string.Join(", ", configResult.Errors)}");
            }
        }

        return config;
    }

    private async Task<TConfig> LoadConfig<TConfig>(string path) where TConfig : IModelConfig
    {
        try
        {
            if (!File.Exists(path))
                throw new FileNotFoundException($"Config file not found at {path}");

            var json = await File.ReadAllTextAsync(path);
            var config = JsonSerializer.Deserialize<TConfig>(json, _jsonSerializerOptions)
                ?? throw new LoadException("Failed to deserialize config");

            return config;
        }
        catch (Exception ex) when (ex is not LoadException)
        {
            throw new LoadException($"Failed to load config from {path}", ex);
        }
    }

    private async Task<TModel> LoadLocalModel<TModel, TConfig>(
        string path, TConfig config, ModelLoadOptions options)
        where TModel : class, IWeightLoadable
        where TConfig : class, IModelConfig
    {
        ThrowIfMissing(path);

        try
        {
            var model = _registry.CreateModel<TModel, TConfig>(config);

            await LoadWeights(model, path, options.ValidateModel);

            return model;
        }
        catch (Exception ex) when (ex is not (LoadException or CacheException))
        {
            OnError?.Invoke(this, new LoadErrorEventArgs(path, ex));
            throw new LoadException($"Failed to load local model: {path}. {ex.Message}", ex);
        }
    }

    private async Task LoadWeights(IWeightLoadable model, string path, bool validate)
    {
        var options = new ModelLoadOptions { Device = model.Config.Device, ValidateModel = validate };
        model.LoadWeights(path, options);

        if (validate && _validators.TryGetValue(model.Config.GetType(), out var validatorObj)
            && validatorObj is IModelValidator<IModelConfig> validator)
        {
            var validationResult = await validator.ValidateModel(model, model.Config);
            if (!validationResult.IsValid)
            {
                throw new LoadException($"Model validation failed: {string.Join(", ", validationResult.Errors)}");
            }
        }
    }
}