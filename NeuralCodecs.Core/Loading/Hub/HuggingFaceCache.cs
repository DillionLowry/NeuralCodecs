namespace NeuralCodecs.Core.Loading;

/// <summary>
/// Reads model files that the Hugging Face tools (<c>huggingface_hub</c>, <c>hf download</c>, transformers)
/// already downloaded. The cache is never written.
/// </summary>
/// <remarks>
/// The layout is <c>{cache}/models--{owner}--{name}</c> with <c>refs/{revision}</c> holding a commit and
/// <c>snapshots/{commit}</c> holding the files under their repository paths. Snapshot files are links into
/// <c>blobs</c>, or copies where links are not allowed. A link is created only after its blob is complete.
/// </remarks>
internal static class HuggingFaceCache
{
    private static readonly EnumerationOptions AllFiles = new()
    {
        RecurseSubdirectories = true,
        AttributesToSkip = 0,
        IgnoreInaccessible = true,
    };

    /// <summary>
    /// Gets the hub cache folder the way <c>huggingface_hub</c> does: <c>HF_HUB_CACHE</c>, then
    /// <c>HUGGINGFACE_HUB_CACHE</c>, then <c>hub</c> in <c>HF_HOME</c>, which defaults to
    /// <c>$XDG_CACHE_HOME/huggingface</c> or <c>~/.cache/huggingface</c>.
    /// </summary>
    public static string GetDirectory(ModelDownloadOptions options)
    {
        var directory = new[]
            {
                options.HuggingFaceCacheDirectory,
                Environment.GetEnvironmentVariable("HF_HUB_CACHE"),
                Environment.GetEnvironmentVariable("HUGGINGFACE_HUB_CACHE"),
            }
            .FirstOrDefault(value => !string.IsNullOrWhiteSpace(value));
        return directory ?? Path.Combine(ModelHub.HuggingFaceHome(), "hub");
    }

    /// <summary>
    /// Gets the files of a Hugging Face source from the snapshot of its revision. Each required pattern must
    /// match a file in the snapshot. Wildcards and optional patterns match the files the snapshot holds, which
    /// may be fewer than the repository has when only some were downloaded.
    /// </summary>
    /// <returns>The snapshot folder and the matched paths, or null when the source is not in the cache</returns>
    public static DownloadedModel? TryResolve(ModelSource source, ModelDownloadOptions options)
    {
        if (source.Host != ModelHost.HuggingFace || !options.UseHuggingFaceCache)
            return null;

        try
        {
            var repoDirectory = Path.Combine(GetDirectory(options), "models--" + ModelHub.RepoFolderName(source.RepoId));
            if (ResolveCommit(repoDirectory, source.Revision) is not { } commit)
                return null;

            var snapshot = Path.Combine(repoDirectory, "snapshots", commit);
            if (!Directory.Exists(snapshot))
                return null;

            var available = ListFiles(snapshot);
            var selected = new SortedSet<string>(StringComparer.Ordinal);
            foreach (var (pattern, required) in source.Files.Select(p => (p, true)).Concat(source.OptionalFiles.Select(p => (p, false))))
            {
                var matches = available.Where(path => FilePattern.IsMatch(pattern, path)).ToList();
                if (matches.Count == 0 && required)
                    return null;
                selected.UnionWith(matches);
            }
            return selected.Count == 0 ? null : new DownloadedModel(snapshot, [.. selected]);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // An unreadable cache is treated as missing, so the files download into the NeuralCodecs cache.
            return null;
        }
    }

    /// <summary>Maps a revision to a commit. A full commit hash is used as is, and branches and tags are read from <c>refs</c>.</summary>
    private static string? ResolveCommit(string repoDirectory, string revision)
    {
        if (revision.Length == 40 && revision.All(char.IsAsciiHexDigitLower))
            return revision;

        var refPath = Path.Combine([repoDirectory, "refs", .. revision.Split('/')]);
        if (!File.Exists(refPath))
            return null;

        var commit = File.ReadAllText(refPath).Trim();
        return commit.Length > 0 && commit.All(char.IsAsciiHexDigit) ? commit : null;
    }

    /// <summary>Lists the snapshot's files as repository paths. Links whose blob is missing are left out.</summary>
    private static List<string> ListFiles(string snapshot)
    {
        var files = new List<string>();
        foreach (var file in new DirectoryInfo(snapshot).EnumerateFiles("*", AllFiles))
        {
            if (file.LinkTarget is not null && file.ResolveLinkTarget(returnFinalTarget: true) is not { Exists: true })
                continue;
            files.Add(Path.GetRelativePath(snapshot, file.FullName).Replace(Path.DirectorySeparatorChar, '/'));
        }
        return files;
    }
}
