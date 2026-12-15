using NeuralCodecs.Core.Exceptions;
using System.Collections.Concurrent;
using System.Reflection;

namespace NeuralCodecs.Core.Loading;

/// <summary>Downloads model files from Hugging Face, GitHub releases or plain addresses into a
/// local cache.</summary>
/// <remarks>
/// <para>
/// Files keep their paths under one folder per repository and revision, so the folder can be passed to a
/// model constructor: <c>{cache}/{owner}--{name}/{revision}</c> for Hugging Face,
/// <c>{cache}/github/{owner}--{name}/{tag}</c> for GitHub and <c>{cache}/url/{host}--{path}/main</c> for
/// addresses.</para>
/// <para>A source whose files are all in the cache is returned without network access, so a branch
/// such as <c>main</c> is not checked for updates. Pin <see cref="ModelSource.Revision"/> to a
/// commit, or set <see cref="ModelDownloadOptions.ForceDownload"/>, to refresh it. Downloads resume
/// after an interruption, and every file is checked against the size and hash the host lists.
/// Concurrent downloads of the same repository, from threads or processes, wait for each other.</para>
/// <para>A Hugging Face source that is not in this cache is looked up in the Hugging Face cache,
/// where <c>huggingface_hub</c>, <c>hf download</c> and transformers keep their downloads. When the
/// snapshot of its revision holds a file for every required pattern, its folder is returned and
/// nothing is downloaded. That cache is read only. Set <see
/// cref="ModelDownloadOptions.UseHuggingFaceCache"/> to false to skip it.</para>
/// </remarks>
public static class ModelHub
{
    /// <summary>Default hub address.</summary>
    public const string DefaultEndpoint = "https://huggingface.co";

    internal const string MetadataFolder = ".neuralcodecs";
    private const string GitHubFolder = "github";
    private const string UrlFolder = "url";
    private static readonly ConcurrentDictionary<string, SemaphoreSlim> RepoLocks = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>Default cache root: <c>%LOCALAPPDATA%\NeuralCodecs\models</c> on Windows, and
    /// <c>$XDG_CACHE_HOME/neuralcodecs/models</c> or <c>~/.cache/neuralcodecs/models</c> elsewhere.</summary>
    public static string DefaultCacheDirectory { get; } = GetDefaultCacheDirectory();

    /// <summary>Downloads the files of <paramref name="source"/> that are not cached yet.</summary>
    /// <param name="source">Repository, revision and files to download</param>
    /// <param name="options">Cache, token and network settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download. Partial files are kept and resumed by
    /// the next call</param>
    /// <returns>Local folder holding the files under their repository paths. It is a Hugging Face
    /// cache snapshot when the files were found there</returns>
    /// <exception cref="ArgumentException">The source's parts do not fit its host</exception>
    /// <exception cref="LoadException">The repository or a file is missing, access is denied, a
    /// file fails its check, or the files are not cached while downloads are disabled</exception>
    public static async Task<string> DownloadAsync(
        ModelSource source,
        ModelDownloadOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var model = await DownloadFilesAsync(source, options, cancellationToken).ConfigureAwait(false);
        return model.Directory;
    }

    /// <summary>Gets the NeuralCodecs cache folder for the files of <paramref name="source"/>,
    /// whether or not they are downloaded. Files found in the Hugging Face cache stay in its
    /// snapshot folder instead.</summary>
    /// <param name="source">Repository and revision</param>
    /// <param name="options">Cache settings. Null uses the defaults</param>
    /// <returns>The local folder for the source's repository and revision</returns>
    public static string GetLocalDirectory(ModelSource source, ModelDownloadOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        return Path.Combine(RepoDirectory(source, options), RevisionFolderName(source.Revision));
    }

    /// <summary>Gets whether every file of <paramref name="source"/> is cached, without network access.</summary>
    /// <param name="source">Repository, revision and files</param>
    /// <param name="options">Cache settings. Null uses the defaults</param>
    /// <returns>True when <see cref="DownloadAsync"/> would not download anything</returns>
    public static bool IsCached(ModelSource source, ModelDownloadOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        var repoDirectory = RepoDirectory(source, options);
        var manifest = CacheManifest.Load(ManifestPath(repoDirectory, source.Revision));
        return manifest.TryResolve(source, Path.Combine(repoDirectory, RevisionFolderName(source.Revision))) is not null
            || HuggingFaceCache.TryResolve(source, options ?? new ModelDownloadOptions()) is not null;
    }

    /// <summary>Lists the remote files that the source's patterns match, with the repository's details.</summary>
    /// <param name="source">Repository, revision and files</param>
    /// <param name="options">Token and network settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the requests</param>
    /// <returns>The details. Patterns that match nothing are not an error here</returns>
    /// <exception cref="LoadException">The repository is missing or access is denied</exception>
    public static async Task<RemoteModelInfo> GetInfoAsync(
        ModelSource source,
        ModelDownloadOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(source);
        source.Validate();
        options ??= new ModelDownloadOptions();

        var client = HostClient.Create(source, options);
        var patterns = source.Files.Concat(source.OptionalFiles).ToList();
        var remote = await client.ListAsync(patterns, cancellationToken).ConfigureAwait(false);
        var files = remote.Values
            .Where(file => patterns.Exists(pattern => FilePattern.IsMatch(pattern, file.Path)))
            .OrderBy(file => file.Path, StringComparer.Ordinal)
            .Select(file => new RemoteModelFile(file.Path, file.Size, file.Sha256))
            .ToList();

        var details = client switch
        {
            HuggingFaceClient hf => await hf.GetInfoAsync(cancellationToken).ConfigureAwait(false),
            GitHubClient gh => await gh.GetInfoAsync(cancellationToken).ConfigureAwait(false),
            _ => (Author: (string?)null, LastModified: (DateTimeOffset?)null, Tags: (IReadOnlyList<string>)[], Commit: (string?)null),
        };
        return new RemoteModelInfo(source, details.Author, details.LastModified, details.Tags, details.Commit, files, IsCached(source, options));
    }

    /// <summary>Deletes the cached files of the source's repository, all revisions. The Hugging
    /// Face cache is not touched.</summary>
    /// <param name="source">Repository whose files to delete</param>
    /// <param name="options">Cache settings. Null uses the defaults</param>
    /// <returns>True when a folder was deleted</returns>
    /// <exception cref="IOException">Another process is downloading into the folder</exception>
    public static bool ClearCache(ModelSource source, ModelDownloadOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        return DeleteRepoDirectory(RepoDirectory(source, options));
    }

    /// <summary>Deletes every folder the hub created under the cache root. Other files and folders
    /// in the root are kept.</summary>
    /// <param name="options">Cache settings. Null uses the defaults</param>
    /// <returns>The number of repository folders deleted</returns>
    /// <exception cref="IOException">Another process is downloading into one of the folders</exception>
    public static int ClearCache(ModelDownloadOptions? options = null)
    {
        var root = Path.GetFullPath(ResolveCacheRoot(options));
        if (!Directory.Exists(root))
            return 0;

        var deleted = 0;
        var candidates = Directory.EnumerateDirectories(root)
            .Concat(new[] { GitHubFolder, UrlFolder }
                .Select(folder => Path.Combine(root, folder))
                .Where(Directory.Exists)
                .SelectMany(Directory.EnumerateDirectories))
            .ToList();
        foreach (var directory in candidates.Where(d => Directory.Exists(Path.Combine(d, MetadataFolder))))
        {
            if (DeleteRepoDirectory(directory))
                deleted++;
        }
        foreach (var folder in new[] { GitHubFolder, UrlFolder }.Select(f => Path.Combine(root, f)))
        {
            if (Directory.Exists(folder) && !Directory.EnumerateFileSystemEntries(folder).Any())
                Directory.Delete(folder);
        }
        return deleted;
    }

    /// <summary>Downloads the files of <paramref name="source"/> that are not cached yet.</summary>
    /// <param name="source">Repository, revision and files to download</param>
    /// <param name="options">Cache, token and network settings. Null uses the defaults</param>
    /// <param name="cancellationToken">Cancels the download. Partial files are kept and resumed by
    /// the next call</param>
    /// <returns>The local folder and the paths of the files the patterns matched. The folder is a
    /// Hugging Face cache snapshot when the files were found there</returns>
    /// <exception cref="ArgumentException">The source's parts do not fit its host</exception>
    /// <exception cref="LoadException">The repository or a file is missing, access is denied, a
    /// file fails its check, or the files are not cached while downloads are disabled</exception>
    public static Task<DownloadedModel> DownloadFilesAsync(
        ModelSource source,
        ModelDownloadOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(source);
        source.Validate();
        return DownloadCoreAsync(source, options ?? new ModelDownloadOptions(), cancellationToken);
    }

    private static async Task<DownloadedModel> DownloadCoreAsync(
        ModelSource source,
        ModelDownloadOptions options,
        CancellationToken cancellationToken)
    {
        var repoDirectory = RepoDirectory(source, options);
        var directory = Path.Combine(repoDirectory, RevisionFolderName(source.Revision));
        var manifestPath = ManifestPath(repoDirectory, source.Revision);

        // A cached source resolves without the lock, so a read-only cache works. The manifest is
        // replaced atomically, so it is never read half written.
        if (!options.ForceDownload && CacheManifest.Load(manifestPath).TryResolve(source, directory) is { } cached)
            return new DownloadedModel(directory, cached);

        if (!options.ForceDownload && HuggingFaceCache.TryResolve(source, options) is { } shared)
            return shared;

        if (options.LocalFilesOnly || IsOfflineByEnvironment())
        {
            var hubCache = source.Host == ModelHost.HuggingFace && options.UseHuggingFaceCache
                ? $" or the Hugging Face cache in {HuggingFaceCache.GetDirectory(options)}"
                : "";
            throw new LoadException(
                $"{source} is not fully cached in {directory}{hubCache}, and downloads are disabled " +
                "(ModelDownloadOptions.LocalFilesOnly or HF_HUB_OFFLINE).",
                source.RepoId, directory, source.Revision);
        }

        var gate = RepoLocks.GetOrAdd(repoDirectory, _ => new SemaphoreSlim(1, 1));
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            using var processLock = await AcquireProcessLockAsync(
                Path.Combine(repoDirectory, MetadataFolder, "lock"), cancellationToken).ConfigureAwait(false);

            // Another thread or process may have finished the download while this one waited.
            var manifest = CacheManifest.Load(manifestPath);
            if (!options.ForceDownload && manifest.TryResolve(source, directory) is { } downloaded)
                return new DownloadedModel(directory, downloaded);

            var client = HostClient.Create(source, options);
            var remote = await client.ListAsync([.. source.Files, .. source.OptionalFiles], cancellationToken).ConfigureAwait(false);
            var selected = SelectFiles(source, remote, manifest);

            var totalSize = selected.Sum(path => Math.Max(remote[path].Size, 0));
            long completed = 0;
            foreach (var path in selected)
            {
                var file = remote[path];
                var localPath = LocalPath(directory, path);
                if (options.ForceDownload || !IsCurrent(localPath, file, manifest))
                {
                    var done = completed;
                    await client.DownloadFileAsync(
                        file,
                        localPath,
                        bytes => options.Progress?.Report(new ModelDownloadProgress(source.RepoId, path, bytes, file.Size, done + bytes, totalSize)),
                        cancellationToken).ConfigureAwait(false);
                }

                var size = file.Size >= 0 ? file.Size : new FileInfo(localPath).Length;
                manifest.Files[path] = new CacheManifest.FileEntry(size, file.Sha256, file.BlobId);
                completed += size;
                options.Progress?.Report(new ModelDownloadProgress(source.RepoId, path, size, size, completed, totalSize));
            }

            manifest.Save(manifestPath);
            return new DownloadedModel(directory, selected);
        }
        finally
        {
            gate.Release();
        }
    }

    /// <summary>Matches every pattern against the listing and records the matches in the manifest.</summary>
    private static List<string> SelectFiles(ModelSource source, IReadOnlyDictionary<string, HostClient.RemoteFile> remote, CacheManifest manifest)
    {
        var selected = new SortedSet<string>(StringComparer.Ordinal);
        foreach (var (pattern, required) in source.Files.Select(p => (p, true)).Concat(source.OptionalFiles.Select(p => (p, false))))
        {
            var matches = remote.Keys.Where(path => FilePattern.IsMatch(pattern, path)).Order(StringComparer.Ordinal).ToList();
            if (matches.Count == 0 && required)
            {
                throw new LoadException(
                    $"'{pattern}' matched no file in {source.RepoId} at revision {source.Revision}. See {source.Url} for its files.",
                    source.RepoId, null, source.Revision);
            }

            manifest.Patterns[pattern] = matches;
            selected.UnionWith(matches);
        }

        if (selected.Count == 0)
        {
            throw new LoadException(
                $"No pattern of {source} matched a file. See {source.Url} for its files.",
                source.RepoId, null, source.Revision);
        }
        return [.. selected];
    }

    /// <summary>Gets whether a local file is the listed one. A file the manifest records with the
    /// same hash only needs a size check. Other files, such as ones copied in by hand, are hashed.</summary>
    private static bool IsCurrent(string localPath, HostClient.RemoteFile file, CacheManifest manifest)
    {
        var info = new FileInfo(localPath);
        if (!info.Exists)
            return false;

        // Without a listed size, only a file this cache recorded is trusted.
        if (file.Size < 0)
            return manifest.Files.TryGetValue(file.Path, out var recorded) && recorded.Size == info.Length;

        if (info.Length != file.Size)
            return false;

        if (manifest.Files.TryGetValue(file.Path, out var entry) && entry.Matches(file))
            return true;

        return HostClient.HashMatches(localPath, file);
    }

    /// <summary>Maps a repository path into <paramref name="directory"/>, rejecting paths that
    /// leave it.</summary>
    internal static string LocalPath(string directory, string repoPath)
    {
        var root = Path.GetFullPath(directory);
        var full = Path.GetFullPath(Path.Combine(root, repoPath.Replace('/', Path.DirectorySeparatorChar)));
        if (!full.StartsWith(root + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            throw new LoadException($"Repository path '{repoPath}' is outside the download folder.");
        return full;
    }

    /// <summary>Gets the cache root used for <paramref name="options"/>: <see cref="ModelDownloadOptions.CacheDirectory"/>,
    /// then the <c>NEURALCODECS_CACHE</c> environment variable, then <see cref="DefaultCacheDirectory"/>.</summary>
    public static string ResolveCacheRoot(ModelDownloadOptions? options)
    {
        var root = options?.CacheDirectory;
        if (string.IsNullOrWhiteSpace(root))
            root = Environment.GetEnvironmentVariable("NEURALCODECS_CACHE");
        return string.IsNullOrWhiteSpace(root) ? DefaultCacheDirectory : root;
    }

    internal static string RepoDirectory(ModelSource source, ModelDownloadOptions? options)
    {
        var root = ResolveCacheRoot(options);
        var path = source.Host switch
        {
            ModelHost.GitHub => Path.Combine(root, GitHubFolder, RepoFolderName(source.RepoId)),
            ModelHost.Url => Path.Combine(root, UrlFolder, UrlFolderName(source.RepoId)),
            _ => Path.Combine(root, RepoFolderName(source.RepoId)),
        };
        return Path.GetFullPath(path);
    }

    private static string ManifestPath(string repoDirectory, string revision) =>
        Path.Combine(repoDirectory, MetadataFolder, RevisionFolderName(revision) + ".json");

    internal static string RepoFolderName(string repoId) => repoId.Replace("/", "--", StringComparison.Ordinal);

    /// <summary>Maps a base address to one folder name, such as <c>dl.example.com--models--v1</c>.</summary>
    internal static string UrlFolderName(string baseUrl)
    {
        var uri = new Uri(baseUrl);
        var name = uri.IsDefaultPort ? uri.Host : $"{uri.Host}_{uri.Port}";
        var path = Uri.UnescapeDataString(uri.AbsolutePath).Trim('/');
        return RevisionFolderName(path.Length == 0 ? name : $"{name}/{path}");
    }

    /// <summary>Deletes a repository folder once no download holds its lock.</summary>
    private static bool DeleteRepoDirectory(string repoDirectory)
    {
        if (!Directory.Exists(repoDirectory))
            return false;

        var gate = RepoLocks.GetOrAdd(repoDirectory, _ => new SemaphoreSlim(1, 1));
        gate.Wait();
        try
        {
            var metadataDirectory = Path.Combine(repoDirectory, MetadataFolder);
            var lockPath = Path.Combine(metadataDirectory, "lock");
            if (!File.Exists(lockPath))
            {
                Directory.Delete(repoDirectory, recursive: true);
                return true;
            }

            // Holding the lock while deleting keeps other processes from starting a download into
            // the folder. Opening fails while another process downloads. The lock file is deleted
            // when it is closed.
            using (new FileStream(lockPath, FileMode.Open, FileAccess.ReadWrite, FileShare.None, 1, FileOptions.DeleteOnClose))
            {
                foreach (var entry in new DirectoryInfo(repoDirectory).EnumerateFileSystemInfos())
                {
                    if (!string.Equals(entry.FullName, metadataDirectory, StringComparison.OrdinalIgnoreCase))
                        DeleteEntry(entry);
                }
                foreach (var entry in new DirectoryInfo(metadataDirectory).EnumerateFileSystemInfos())
                {
                    if (!string.Equals(entry.FullName, lockPath, StringComparison.OrdinalIgnoreCase))
                        DeleteEntry(entry);
                }
            }

            // A download that starts now creates the folders again, so they are only removed while empty.
            TryDeleteEmptyDirectory(metadataDirectory);
            TryDeleteEmptyDirectory(repoDirectory);
            return true;
        }
        finally
        {
            gate.Release();
        }
    }

    private static void DeleteEntry(FileSystemInfo entry)
    {
        if (entry is DirectoryInfo directory)
            directory.Delete(recursive: true);
        else
            entry.Delete();
    }

    private static void TryDeleteEmptyDirectory(string path)
    {
        try
        {
            if (Directory.Exists(path) && !Directory.EnumerateFileSystemEntries(path).Any())
                Directory.Delete(path);
        }
        catch (IOException)
        {
            // A download created a file in it after the check.
        }
    }

    internal static string RevisionFolderName(string revision)
    {
        var invalid = Path.GetInvalidFileNameChars();
        var chars = revision.Replace("/", "--", StringComparison.Ordinal).ToCharArray();
        for (var i = 0; i < chars.Length; i++)
        {
            if (Array.IndexOf(invalid, chars[i]) >= 0)
                chars[i] = '_';
        }
        return new string(chars);
    }

    internal static string ResolveEndpoint(ModelDownloadOptions options)
    {
        var endpoint = options.Endpoint;
        if (string.IsNullOrWhiteSpace(endpoint))
            endpoint = Environment.GetEnvironmentVariable("HF_ENDPOINT");
        return (string.IsNullOrWhiteSpace(endpoint) ? DefaultEndpoint : endpoint).TrimEnd('/');
    }

    /// <summary>Finds a token the way the Hugging Face CLI does: option, environment, then the
    /// token file of <c>hf auth login</c>.</summary>
    internal static string? ResolveToken(ModelDownloadOptions options)
    {
        var token = new[] { options.AuthToken, Environment.GetEnvironmentVariable("HF_TOKEN"), Environment.GetEnvironmentVariable("HUGGING_FACE_HUB_TOKEN") }
            .FirstOrDefault(value => !string.IsNullOrWhiteSpace(value));
        if (token is not null)
            return token.Trim();

        var path = TokenFilePath();
        if (!File.Exists(path))
            return null;
        try
        {
            token = File.ReadAllText(path).Trim();
            return token.Length > 0 ? token : null;
        }
        catch (IOException)
        {
            return null;
        }
        catch (UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>Finds a GitHub token: option, then <c>GITHUB_TOKEN</c>, then <c>GH_TOKEN</c>.</summary>
    internal static string? ResolveGitHubToken(ModelDownloadOptions options) =>
        new[] { options.GitHubToken, Environment.GetEnvironmentVariable("GITHUB_TOKEN"), Environment.GetEnvironmentVariable("GH_TOKEN") }
            .FirstOrDefault(value => !string.IsNullOrWhiteSpace(value))?.Trim();

    private static string TokenFilePath()
    {
        var tokenPath = Environment.GetEnvironmentVariable("HF_TOKEN_PATH");
        return string.IsNullOrWhiteSpace(tokenPath) ? Path.Combine(HuggingFaceHome(), "token") : tokenPath;
    }

    /// <summary>Gets <c>HF_HOME</c>, which defaults to <c>$XDG_CACHE_HOME/huggingface</c> or
    /// <c>~/.cache/huggingface</c> on every platform.</summary>
    internal static string HuggingFaceHome()
    {
        var home = Environment.GetEnvironmentVariable("HF_HOME");
        if (!string.IsNullOrWhiteSpace(home))
            return home;

        var cache = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");
        if (string.IsNullOrWhiteSpace(cache))
            cache = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache");
        return Path.Combine(cache, "huggingface");
    }

    private static bool IsOfflineByEnvironment() =>
        Environment.GetEnvironmentVariable("HF_HUB_OFFLINE") is { } value &&
        (value == "1" || value.Equals("true", StringComparison.OrdinalIgnoreCase));

    private static string GetDefaultCacheDirectory()
    {
        if (OperatingSystem.IsWindows())
            return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "NeuralCodecs", "models");

        var cacheHome = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");
        if (string.IsNullOrWhiteSpace(cacheHome))
            cacheHome = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache");
        return Path.Combine(cacheHome, "neuralcodecs", "models");
    }

    /// <summary>Opens the repository's lock file exclusively, waiting while another process holds it.</summary>
    /// <remarks>Only lock contention is retried. Other I/O errors, such as a path that is too long,
    /// are thrown.</remarks>
    private static async Task<FileStream> AcquireProcessLockAsync(string path, CancellationToken cancellationToken)
    {
        while (true)
        {
            // Created on every attempt, because another process may clear the cache while this one waits.
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            try
            {
                return new FileStream(path, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, 1);
            }
            catch (DirectoryNotFoundException)
            {
                // The folder was deleted between creating it and opening the file. Try again at once.
            }
            catch (IOException ex) when (IsLockContention(ex))
            {
                await Task.Delay(250, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    /// <summary>Gets whether opening a file failed because another handle holds it. Windows reports
    /// a sharing or lock violation. Unix reports a failed <c>flock</c> as a plain <see
    /// cref="IOException"/>, while other errors there use subclasses or <see cref="UnauthorizedAccessException"/>.</summary>
    private static bool IsLockContention(IOException ex)
    {
        const int SharingViolation = 32;
        const int LockViolation = 33;
        if (OperatingSystem.IsWindows())
            return (ex.HResult & 0xFFFF) is SharingViolation or LockViolation;
        return ex.GetType() == typeof(IOException);
    }

    internal static string UserAgent { get; } =
        $"NeuralCodecs/{typeof(ModelHub).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "0"}";
}

/// <summary>Folder of a downloaded source and the paths of its files.</summary>
/// <param name="Directory">Local folder that holds the files under their paths</param>
/// <param name="Files">Paths of the files the source's patterns matched, with <c>/</c> separators</param>
public sealed record DownloadedModel(string Directory, IReadOnlyList<string> Files)
{
    /// <summary>Gets the local path of a repository path.</summary>
    /// <exception cref="LoadException">The path leaves the folder</exception>
    public string GetPath(string repoPath) => ModelHub.LocalPath(Directory, repoPath);

    /// <summary>Gets the one downloaded file named <paramref name="fileName"/>, in any folder.</summary>
    /// <exception cref="LoadException">No file or more than one file has that name</exception>
    public string FindFile(string fileName) =>
        FindOptionalFile(fileName) ?? throw new LoadException(
            $"The download in {Directory} has no file named {fileName}. Downloaded: {string.Join(", ", Files)}.");

    /// <summary>Gets the one downloaded file named <paramref name="fileName"/>, or null when there
    /// is none.</summary>
    /// <exception cref="LoadException">More than one file has that name</exception>
    public string? FindOptionalFile(string fileName)
    {
        var matches = Files.Where(path => string.Equals(path.Split('/')[^1], fileName, StringComparison.Ordinal)).ToList();
        return matches.Count switch
        {
            0 => null,
            1 => GetPath(matches[0]),
            _ => throw new LoadException(
                $"The download in {Directory} has more than one file named {fileName}: {string.Join(", ", matches)}. Narrow the source's file patterns."),
        };
    }

    /// <summary>Gets the one downloaded file with extension <paramref name="extension"/>.</summary>
    /// <exception cref="LoadException">No file or more than one file has that extension</exception>
    public string FindSingleByExtension(string extension)
    {
        var matches = Files.Where(path => path.EndsWith(extension, StringComparison.OrdinalIgnoreCase)).ToList();
        return matches.Count == 1
            ? GetPath(matches[0])
            : throw new LoadException(
                $"Expected one {extension} file in the download in {Directory}, found {matches.Count}: {string.Join(", ", matches)}. " +
                "Narrow the source's file patterns.");
    }
}

/// <summary>Details of a remote source, from <see cref="ModelHub.GetInfoAsync"/>.</summary>
/// <param name="Source">The source</param>
/// <param name="Author">Repository owner or release author, when the host reports one</param>
/// <param name="LastModified">Last change of the repository, or the release date</param>
/// <param name="Tags">Hugging Face tags or GitHub topics</param>
/// <param name="Revision">Commit of the Hugging Face revision, or the release tag</param>
/// <param name="Files">Remote files the patterns match</param>
/// <param name="IsCached">Whether every file is in the cache</param>
public sealed record RemoteModelInfo(
    ModelSource Source,
    string? Author,
    DateTimeOffset? LastModified,
    IReadOnlyList<string> Tags,
    string? Revision,
    IReadOnlyList<RemoteModelFile> Files,
    bool IsCached)
{
    /// <summary>Total size of the files whose size is known.</summary>
    public long Size => Files.Sum(file => Math.Max(file.Size, 0));
}

/// <summary>A remote file of a source.</summary>
/// <param name="Path">Path within the source</param>
/// <param name="Size">Size in bytes, or -1 when the host does not report it</param>
/// <param name="Sha256">SHA-256 as hex, when known</param>
public sealed record RemoteModelFile(string Path, long Size, string? Sha256);