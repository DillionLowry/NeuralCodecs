using System.Text.RegularExpressions;

namespace NeuralCodecs.Core.Loading;

/// <summary>Where a <see cref="ModelSource"/> is hosted.</summary>
public enum ModelHost
{
    /// <summary>A Hugging Face model repository.</summary>
    HuggingFace,

    /// <summary>The assets of a GitHub release.</summary>
    GitHub,

    /// <summary>Files under a plain HTTP or HTTPS address.</summary>
    Url,
}

/// <summary>A set of remote model files that <see cref="ModelHub"/> can download and cache.</summary>
/// <remarks>
/// <para>Each entry of <see cref="Files"/> is a path or a pattern. <c>*</c> and <c>?</c> match
/// within one folder, and <c>**</c> matches across folders. Every entry of <see cref="Files"/> must
/// match at least one file. Entries of <see cref="OptionalFiles"/> may match nothing. To use
/// another precision or file, change the patterns, for example <c>source with { Files =
/// ["config.json", "onnx/model_fp16.onnx"] }</c>.</para>
/// <para>For <see cref="ModelHost.HuggingFace"/>, <see cref="RepoId"/> is <c>owner/name</c> and
/// <see cref="Revision"/> is a branch, tag or commit. For <see cref="ModelHost.GitHub"/>, <see
/// cref="RepoId"/> is <c>owner/name</c>, <see cref="Revision"/> is a release tag or <c>latest</c>,
/// and the patterns match asset names. For <see cref="ModelHost.Url"/>, <see cref="RepoId"/> is a
/// base address, the files are plain paths under it, and <see cref="Revision"/> is not used.</para>
/// </remarks>
public sealed partial record ModelSource
{
    private readonly string _repoId = "";
    private readonly IReadOnlyList<string> _files = [];
    private readonly IReadOnlyList<string> _optionalFiles = [];
    private readonly string _revision = "main";
    private readonly IReadOnlyDictionary<string, string>? _checksums;

    /// <summary>Creates a Hugging Face source.</summary>
    /// <param name="repoId">Repository id in the form <c>owner/name</c></param>
    /// <param name="files">Repository paths or patterns to download</param>
    /// <param name="revision">Branch, tag or commit</param>
    /// <exception cref="ArgumentException">The repository id, a pattern or the revision is not valid</exception>
    public ModelSource(string repoId, IReadOnlyList<string> files, string revision = "main")
    {
        RepoId = repoId;
        Files = files;
        Revision = revision;
        if (files.Count == 0)
            throw new ArgumentException("A model source needs at least one file pattern.", nameof(files));
        Validate();
    }

    private ModelSource(ModelHost host, string repoId, IReadOnlyList<string> files, string revision)
    {
        Host = host;
        RepoId = repoId;
        Files = files;
        Revision = revision;
    }

    /// <summary>Creates a source for the assets of a GitHub release.</summary>
    /// <param name="repoId">Repository id in the form <c>owner/name</c></param>
    /// <param name="tag">Release tag, or <c>latest</c> for the newest release</param>
    /// <param name="assets">Asset names or patterns, such as <c>weights_44khz_*.pth</c></param>
    /// <returns>The source</returns>
    /// <exception cref="ArgumentException">The repository id, an asset pattern or the tag is not valid</exception>
    public static ModelSource GitHubRelease(string repoId, string tag, IReadOnlyList<string> assets)
    {
        var source = new ModelSource(ModelHost.GitHub, repoId, assets, tag);
        if (assets.Count == 0)
            throw new ArgumentException("A model source needs at least one file pattern.", nameof(assets));
        source.Validate();
        return source;
    }

    /// <summary>Creates a source for any host.</summary>
    /// <param name="host">Where the files are hosted</param>
    /// <param name="repoId">Repository id in the form <c>owner/name</c>, or the base address of a
    /// <see cref="ModelHost.Url"/> source</param>
    /// <param name="files">Paths or patterns that must each match a file</param>
    /// <param name="revision">Branch, tag or commit on Hugging Face, or a release tag on GitHub</param>
    /// <param name="optionalFiles">Paths or patterns that may match nothing. Null for none</param>
    /// <param name="checksums">Expected SHA-256 of files the host lists without a hash, keyed by
    /// path. Null for none</param>
    /// <returns>The source</returns>
    /// <exception cref="ArgumentException">A part is not valid or does not fit the host</exception>
    public static ModelSource Create(
        ModelHost host,
        string repoId,
        IReadOnlyList<string> files,
        string revision = "main",
        IReadOnlyList<string>? optionalFiles = null,
        IReadOnlyDictionary<string, string>? checksums = null)
    {
        if (!Enum.IsDefined(host))
            throw new ArgumentException($"'{host}' is not a model host.", nameof(host));
        var source = new ModelSource(host, repoId, files, revision)
        {
            OptionalFiles = optionalFiles ?? [],
            Checksums = checksums,
        };
        source.Validate();
        return source;
    }

    /// <summary>Creates a source for one file at an HTTP or HTTPS address.</summary>
    /// <param name="url">Address of the file</param>
    /// <param name="sha256">Expected SHA-256 of the file as hex, or null to check only its size</param>
    /// <returns>The source, with the folder of the address as <see cref="RepoId"/> and the file
    /// name as its file</returns>
    /// <exception cref="ArgumentException">The address is not an absolute HTTP or HTTPS address of
    /// a file</exception>
    public static ModelSource FromUrl(string url, string? sha256 = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(url);
        if (!Uri.TryCreate(url, UriKind.Absolute, out var uri) || (uri.Scheme != Uri.UriSchemeHttp && uri.Scheme != Uri.UriSchemeHttps))
            throw new ArgumentException($"'{url}' is not an HTTP or HTTPS address.", nameof(url));

        var path = uri.AbsolutePath;
        var slash = path.LastIndexOf('/');
        var fileName = Uri.UnescapeDataString(path[(slash + 1)..]);
        if (fileName.Length == 0 || uri.Query.Length > 0 || uri.Fragment.Length > 0)
            throw new ArgumentException($"'{url}' does not end in a file name.", nameof(url));

        var baseUrl = uri.GetLeftPart(UriPartial.Authority) + path[..slash];
        var source = new ModelSource(ModelHost.Url, baseUrl, [fileName], "main")
        {
            Checksums = sha256 is null ? null : new Dictionary<string, string>(StringComparer.Ordinal) { [fileName] = sha256 },
        };
        source.Validate();
        return source;
    }

    /// <summary>Where the files are hosted. Defaults to <see cref="ModelHost.HuggingFace"/>.</summary>
    public ModelHost Host { get; init; } = ModelHost.HuggingFace;

    /// <summary>Repository id in the form <c>owner/name</c>, or the base address of a <see
    /// cref="ModelHost.Url"/> source.</summary>
    public string RepoId
    {
        get => _repoId;
        init
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(value);
            if (!RepoIdPattern().IsMatch(value) && !IsHttpAddress(value))
                throw new ArgumentException($"'{value}' is not a repository id of the form owner/name or an HTTP address.", nameof(RepoId));
            _repoId = value.TrimEnd('/');
        }
    }

    /// <summary>Paths or patterns to download, with <c>/</c> separators. Each must match at least
    /// one file.</summary>
    public IReadOnlyList<string> Files
    {
        get => _files;
        init => _files = ValidatePatterns(value, nameof(Files));
    }

    /// <summary>Paths or patterns to download when they exist. They may match nothing.</summary>
    public IReadOnlyList<string> OptionalFiles
    {
        get => _optionalFiles;
        init => _optionalFiles = ValidatePatterns(value, nameof(OptionalFiles));
    }

    /// <summary>Branch, tag or commit on Hugging Face, or a release tag on GitHub. Defaults to <c>main</c>.</summary>
    public string Revision
    {
        get => _revision;
        init
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(value);
            if (value.Contains("..", StringComparison.Ordinal) || value.Contains('\\'))
                throw new ArgumentException($"'{value}' is not a valid revision.", nameof(Revision));
            _revision = value;
        }
    }

    /// <summary>Expected SHA-256 of files the host lists without a hash, keyed by path, as hex.
    /// Hugging Face lists hashes for every file, and GitHub for newer release assets. Other files
    /// are checked by size only.</summary>
    public IReadOnlyDictionary<string, string>? Checksums
    {
        get => _checksums;
        init => _checksums = value is null ? null : new Dictionary<string, string>(value, StringComparer.Ordinal);
    }

    /// <summary>Web page of the repository, release or folder.</summary>
    public string Url => Host switch
    {
        ModelHost.GitHub => Revision == "latest"
            ? $"https://github.com/{RepoId}/releases/latest"
            : $"https://github.com/{RepoId}/releases/tag/{Uri.EscapeDataString(Revision)}",
        ModelHost.Url => RepoId,
        _ => $"https://huggingface.co/{RepoId}",
    };

    /// <summary>Checks that the parts of the source fit its <see cref="Host"/>.</summary>
    /// <exception cref="ArgumentException">They do not</exception>
    public void Validate()
    {
        if (Files.Count + OptionalFiles.Count == 0)
            throw new ArgumentException("A model source needs at least one file pattern.", nameof(Files));

        var isAddress = IsHttpAddress(RepoId);
        if (Host == ModelHost.Url)
        {
            if (!isAddress)
                throw new ArgumentException($"A URL source needs an HTTP address as RepoId, not '{RepoId}'.", nameof(RepoId));
            if (Files.Concat(OptionalFiles).Any(FilePattern.HasWildcard))
                throw new ArgumentException("A URL source cannot list its folder, so its files must be plain paths.", nameof(Files));
            return;
        }

        if (isAddress)
            throw new ArgumentException($"A {Host} source needs a repository id of the form owner/name, not '{RepoId}'.", nameof(RepoId));
        if (Host == ModelHost.GitHub && Files.Concat(OptionalFiles).Any(f => f.Contains('/')))
            throw new ArgumentException("Release assets have no folders, so GitHub patterns cannot hold '/'.", nameof(Files));
    }

    /// <inheritdoc/>
    public bool Equals(ModelSource? other) =>
        other is not null &&
        Host == other.Host &&
        string.Equals(RepoId, other.RepoId, StringComparison.Ordinal) &&
        string.Equals(Revision, other.Revision, StringComparison.Ordinal) &&
        Files.SequenceEqual(other.Files, StringComparer.Ordinal) &&
        OptionalFiles.SequenceEqual(other.OptionalFiles, StringComparer.Ordinal) &&
        ChecksumsEqual(Checksums, other.Checksums);

    /// <inheritdoc/>
    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(Host);
        hash.Add(RepoId, StringComparer.Ordinal);
        hash.Add(Revision, StringComparer.Ordinal);
        foreach (var file in Files)
            hash.Add(file, StringComparer.Ordinal);
        foreach (var file in OptionalFiles)
            hash.Add(file, StringComparer.Ordinal);
        return hash.ToHashCode();
    }

    /// <inheritdoc/>
    public override string ToString()
    {
        var files = string.Join(", ", Files.Concat(OptionalFiles.Select(f => f + " (optional)")));
        return Host switch
        {
            ModelHost.Url => $"{RepoId} [{files}]",
            ModelHost.GitHub => $"github:{RepoId}@{Revision} [{files}]",
            _ => $"{RepoId}@{Revision} [{files}]",
        };
    }

    private static string[] ValidatePatterns(IReadOnlyList<string> value, string name)
    {
        ArgumentNullException.ThrowIfNull(value, name);
        foreach (var pattern in value)
            FilePattern.Validate(pattern);
        return [.. value];
    }

    private static bool ChecksumsEqual(IReadOnlyDictionary<string, string>? a, IReadOnlyDictionary<string, string>? b)
    {
        if (a is null || b is null)
            return (a?.Count ?? 0) == (b?.Count ?? 0);
        return a.Count == b.Count && a.All(pair =>
            b.TryGetValue(pair.Key, out var value) && string.Equals(pair.Value, value, StringComparison.OrdinalIgnoreCase));
    }

    private static bool IsHttpAddress(string value) =>
        Uri.TryCreate(value, UriKind.Absolute, out var uri) && (uri.Scheme == Uri.UriSchemeHttp || uri.Scheme == Uri.UriSchemeHttps);

    [GeneratedRegex(@"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$", RegexOptions.CultureInvariant, 1000)]
    private static partial Regex RepoIdPattern();
}