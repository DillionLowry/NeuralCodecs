using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace NeuralCodecs.Core.Loading;

/// <summary>Lists and downloads the assets of one GitHub release.</summary>
/// <remarks>Assets download through their public address, so releases of private repositories are
/// not supported.</remarks>
internal sealed class GitHubClient : HostClient
{
    internal const string ApiEndpoint = "https://api.github.com";
    private readonly string? _token;

    public GitHubClient(HttpClient client, ModelSource source, string? token)
        : base(client, source)
    {
        _token = token;
    }

    public override async Task<IReadOnlyDictionary<string, RemoteFile>> ListAsync(IReadOnlyList<string> patterns, CancellationToken cancellationToken)
    {
        using var document = await GetReleaseAsync(cancellationToken).ConfigureAwait(false);
        var files = new Dictionary<string, RemoteFile>(StringComparer.Ordinal);
        if (!document.RootElement.TryGetProperty("assets", out var assets) || assets.ValueKind != JsonValueKind.Array)
            return files;

        foreach (var asset in assets.EnumerateArray())
        {
            var name = asset.GetProperty("name").GetString()!;
            var size = asset.GetProperty("size").GetInt64();
            var url = asset.GetProperty("browser_download_url").GetString()!;
            string? sha256 = null;
            if (asset.TryGetProperty("digest", out var digest) && digest.ValueKind == JsonValueKind.String &&
                digest.GetString() is { } value && value.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase))
            {
                sha256 = value["sha256:".Length..];
            }
            if (sha256 is null && Source.Checksums?.TryGetValue(name, out var expected) == true)
                sha256 = expected;
            files[name] = new RemoteFile(name, size, sha256, null, url);
        }
        return files;
    }

    /// <summary>Gets the release's author and date, the repository's topics, and the release tag.</summary>
    public async Task<(string? Author, DateTimeOffset? LastModified, IReadOnlyList<string> Tags, string? Commit)> GetInfoAsync(CancellationToken cancellationToken)
    {
        string? author = null;
        string? tag = null;
        DateTimeOffset? published = null;
        using (var release = await GetReleaseAsync(cancellationToken).ConfigureAwait(false))
        {
            var root = release.RootElement;
            if (root.TryGetProperty("author", out var a) && a.ValueKind == JsonValueKind.Object && a.TryGetProperty("login", out var login))
                author = login.GetString();
            if (root.TryGetProperty("tag_name", out var t))
                tag = t.GetString();
            if (root.TryGetProperty("published_at", out var p) && p.ValueKind == JsonValueKind.String && p.TryGetDateTimeOffset(out var time))
                published = time;
        }

        using var response = await SendAsync(HttpMethod.Get, $"{ApiEndpoint}/repos/{Source.RepoId}", null, cancellationToken).ConfigureAwait(false);
        EnsureSuccess(response, null);
        using var repo = JsonDocument.Parse(await response.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false));
        var topics = repo.RootElement.TryGetProperty("topics", out var list) && list.ValueKind == JsonValueKind.Array
            ? list.EnumerateArray().Where(e => e.ValueKind == JsonValueKind.String).Select(e => e.GetString()!).ToList()
            : [];
        return (author, published, topics, tag);
    }

    private async Task<JsonDocument> GetReleaseAsync(CancellationToken cancellationToken)
    {
        var url = Source.Revision == "latest"
            ? $"{ApiEndpoint}/repos/{Source.RepoId}/releases/latest"
            : $"{ApiEndpoint}/repos/{Source.RepoId}/releases/tags/{Uri.EscapeDataString(Source.Revision)}";
        using var response = await SendAsync(HttpMethod.Get, url, null, cancellationToken).ConfigureAwait(false);
        EnsureSuccess(response, null);
        return JsonDocument.Parse(await response.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false));
    }

    /// <summary>Sends the API headers to the API, and the token to GitHub hosts only.</summary>
    protected override void Authorize(HttpRequestMessage request)
    {
        var host = request.RequestUri!.Host;
        if (host.Equals("api.github.com", StringComparison.OrdinalIgnoreCase))
        {
            request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/vnd.github+json"));
            request.Headers.Add("X-GitHub-Api-Version", "2022-11-28");
        }
        if (_token is not null && (host.Equals("api.github.com", StringComparison.OrdinalIgnoreCase) || host.Equals("github.com", StringComparison.OrdinalIgnoreCase)))
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _token);
    }

    protected override string? DescribeFailure(HttpResponseMessage response, string what)
    {
        var rateLimited = response.StatusCode == HttpStatusCode.TooManyRequests ||
            (response.StatusCode == HttpStatusCode.Forbidden &&
             response.Headers.TryGetValues("x-ratelimit-remaining", out var remaining) && remaining.FirstOrDefault() == "0");
        if (rateLimited)
        {
            return _token is null
                ? "The GitHub request limit is reached. Set GITHUB_TOKEN or ModelDownloadOptions.GitHubToken for a higher limit, or wait an hour."
                : "The GitHub request limit of the token is reached. Wait before trying again.";
        }

        return response.StatusCode switch
        {
            HttpStatusCode.NotFound => $"{what} has no release '{Source.Revision}', or the repository does not exist. See https://github.com/{Source.RepoId}/releases.",
            HttpStatusCode.Unauthorized => "GitHub rejected the token. Check GITHUB_TOKEN or ModelDownloadOptions.GitHubToken.",
            _ => null,
        };
    }
}