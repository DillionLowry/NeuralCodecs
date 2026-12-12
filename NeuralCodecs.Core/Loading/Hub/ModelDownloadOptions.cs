namespace NeuralCodecs.Core.Loading;

/// <summary>Settings for <see cref="ModelHub"/> downloads. Unset values fall back to environment variables, then to defaults.</summary>
public sealed record ModelDownloadOptions
{
    /// <summary>
    /// Cache root. Null uses the <c>NEURALCODECS_CACHE</c> environment variable, then
    /// <see cref="ModelHub.DefaultCacheDirectory"/>.
    /// </summary>
    public string? CacheDirectory { get; init; }

    /// <summary>
    /// Hugging Face access token for gated or private repositories. Null uses the <c>HF_TOKEN</c> environment
    /// variable, then <c>HUGGING_FACE_HUB_TOKEN</c>, then the token file that <c>hf auth login</c> writes
    /// (<c>HF_TOKEN_PATH</c>, or <c>token</c> in <c>HF_HOME</c>, which defaults to <c>~/.cache/huggingface</c>).
    /// </summary>
    public string? AuthToken { get; init; }

    /// <summary>
    /// GitHub token for <see cref="ModelHost.GitHub"/> sources. Null uses the <c>GITHUB_TOKEN</c> environment
    /// variable, then <c>GH_TOKEN</c>. Public releases work without one, with a lower request limit.
    /// </summary>
    public string? GitHubToken { get; init; }

    /// <summary>Hugging Face address. Null uses the <c>HF_ENDPOINT</c> environment variable, then <c>https://huggingface.co</c>.</summary>
    public string? Endpoint { get; init; }

    /// <summary>
    /// Uses Hugging Face sources found in the Hugging Face cache instead of downloading them. Defaults to true.
    /// That cache is only read.
    /// </summary>
    public bool UseHuggingFaceCache { get; init; } = true;

    /// <summary>
    /// Hugging Face cache folder to read. Null uses the <c>HF_HUB_CACHE</c> environment variable, then
    /// <c>HUGGINGFACE_HUB_CACHE</c>, then <c>hub</c> in <c>HF_HOME</c>, as <c>huggingface_hub</c> does.
    /// </summary>
    public string? HuggingFaceCacheDirectory { get; init; }

    /// <summary>Lists the source again and downloads every file, even when a cache has it.</summary>
    public bool ForceDownload { get; init; }

    /// <summary>
    /// Uses only the NeuralCodecs and Hugging Face caches and never contacts a host. Fails when a file is missing. Also enabled by the
    /// <c>HF_HUB_OFFLINE</c> environment variable set to <c>1</c>.
    /// </summary>
    public bool LocalFilesOnly { get; init; }

    /// <summary>Receives progress while files download.</summary>
    public IProgress<ModelDownloadProgress>? Progress { get; init; }

    /// <summary>
    /// Client for all requests, for example one with a proxy. It must follow redirects. Null uses a shared
    /// client. The caller keeps ownership.
    /// </summary>
    public HttpClient? HttpClient { get; init; }
}

/// <summary>Download progress of one <see cref="ModelSource"/>.</summary>
/// <param name="RepoId">Repository or base address being downloaded</param>
/// <param name="FilePath">Path of the current file</param>
/// <param name="FileBytes">Bytes of the current file on disk</param>
/// <param name="FileSize">Size of the current file, or -1 when the host does not report it</param>
/// <param name="TotalBytes">Bytes of all files of the download on disk, including files that were already cached</param>
/// <param name="TotalSize">Size of all files of the download, without files of unknown size</param>
public readonly record struct ModelDownloadProgress(
    string RepoId,
    string FilePath,
    long FileBytes,
    long FileSize,
    long TotalBytes,
    long TotalSize);
