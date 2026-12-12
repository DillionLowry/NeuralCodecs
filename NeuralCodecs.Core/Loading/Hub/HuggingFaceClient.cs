using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace NeuralCodecs.Core.Loading;

/// <summary>Lists and downloads files of one Hugging Face repository revision.</summary>
internal sealed class HuggingFaceClient : HostClient
{
    private readonly string _endpoint;
    private readonly string? _token;

    public HuggingFaceClient(HttpClient client, ModelSource source, string endpoint, string? token)
        : base(client, source)
    {
        _endpoint = endpoint;
        _token = token;
    }

    /// <summary>Lists the files the patterns can match. Only the folders the patterns name are listed.</summary>
    public override async Task<IReadOnlyDictionary<string, RemoteFile>> ListAsync(IReadOnlyList<string> patterns, CancellationToken cancellationToken)
    {
        var folders = new Dictionary<string, bool>(StringComparer.Ordinal);
        foreach (var pattern in patterns)
        {
            var folder = FilePattern.ListingDirectory(pattern, out var recursive);
            folders[folder] = folders.TryGetValue(folder, out var existing) ? existing || recursive : recursive;
        }

        var files = new Dictionary<string, RemoteFile>(StringComparer.Ordinal);
        foreach (var (folder, recursive) in folders)
        {
            // A recursive listing of a parent already holds this folder.
            if (folders.Any(other => other.Value && other.Key != folder && IsUnder(folder, other.Key)))
                continue;
            await ListFolderAsync(folder, recursive, files, cancellationToken).ConfigureAwait(false);
        }
        return files;
    }

    /// <summary>Gets the repository's author, tags, commit and last change.</summary>
    public async Task<(string? Author, DateTimeOffset? LastModified, IReadOnlyList<string> Tags, string? Commit)> GetInfoAsync(CancellationToken cancellationToken)
    {
        using var response = await SendAsync(HttpMethod.Get, RevisionUrl(), null, cancellationToken).ConfigureAwait(false);
        EnsureSuccess(response, null);
        var json = await response.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);

        using var document = JsonDocument.Parse(json);
        var root = document.RootElement;
        var author = root.TryGetProperty("author", out var a) && a.ValueKind == JsonValueKind.String ? a.GetString() : null;
        var commit = root.TryGetProperty("sha", out var c) && c.ValueKind == JsonValueKind.String ? c.GetString() : null;
        DateTimeOffset? modified = root.TryGetProperty("lastModified", out var m) && m.ValueKind == JsonValueKind.String && m.TryGetDateTimeOffset(out var time)
            ? time
            : null;
        var tags = root.TryGetProperty("tags", out var t) && t.ValueKind == JsonValueKind.Array
            ? t.EnumerateArray().Where(e => e.ValueKind == JsonValueKind.String).Select(e => e.GetString()!).ToList()
            : [];
        return (author, modified, tags, commit);
    }

    private async Task ListFolderAsync(string folder, bool recursive, Dictionary<string, RemoteFile> files, CancellationToken cancellationToken)
    {
        var url = $"{_endpoint}/api/models/{Source.RepoId}/tree/{Uri.EscapeDataString(Source.Revision)}";
        if (folder.Length > 0)
            url = $"{url}/{EscapePath(folder)}";
        if (recursive)
            url += "?recursive=true";

        string? next = url;
        while (next is not null)
        {
            using var response = await SendAsync(HttpMethod.Get, next, null, cancellationToken).ConfigureAwait(false);
            if (response.StatusCode == HttpStatusCode.NotFound && folder.Length > 0)
            {
                // A missing folder lists nothing, so the pattern reports no match. Check the
                // repository first.
                await EnsureRevisionExistsAsync(cancellationToken).ConfigureAwait(false);
                return;
            }
            EnsureSuccess(response, null);

            var json = await response.Content.ReadAsByteArrayAsync(cancellationToken).ConfigureAwait(false);
            ParseListing(json, files);
            next = NextPage(response);
        }
    }

    private async Task EnsureRevisionExistsAsync(CancellationToken cancellationToken)
    {
        using var response = await SendAsync(HttpMethod.Get, RevisionUrl(), null, cancellationToken).ConfigureAwait(false);
        EnsureSuccess(response, null);
    }

    private string RevisionUrl() => $"{_endpoint}/api/models/{Source.RepoId}/revision/{Uri.EscapeDataString(Source.Revision)}";

    private void ParseListing(byte[] json, Dictionary<string, RemoteFile> files)
    {
        using var document = JsonDocument.Parse(json);
        foreach (var entry in document.RootElement.EnumerateArray())
        {
            if (entry.GetProperty("type").GetString() != "file")
                continue;

            var path = entry.GetProperty("path").GetString()!;
            var size = entry.GetProperty("size").GetInt64();
            string? sha256 = null;
            if (entry.TryGetProperty("lfs", out var lfs) && lfs.ValueKind == JsonValueKind.Object)
            {
                sha256 = lfs.GetProperty("oid").GetString();
                if (lfs.TryGetProperty("size", out var lfsSize))
                    size = lfsSize.GetInt64();
            }
            var blobId = entry.TryGetProperty("oid", out var oid) ? oid.GetString() : null;
            var url = $"{_endpoint}/{Source.RepoId}/resolve/{Uri.EscapeDataString(Source.Revision)}/{EscapePath(path)}";
            files[path] = new RemoteFile(path, size, sha256, blobId, url);
        }
    }

    /// <summary>Sends the token to the hub only. Redirects to its storage drop the header.</summary>
    protected override void Authorize(HttpRequestMessage request)
    {
        if (_token is not null && request.RequestUri!.AbsoluteUri.StartsWith(_endpoint + "/", StringComparison.OrdinalIgnoreCase))
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", _token);
    }

    protected override string? DescribeFailure(HttpResponseMessage response, string what) => response.StatusCode switch
    {
        HttpStatusCode.Unauthorized => _token is null
            ? $"{what} was not found, or the repository is gated or private. For a gated repository, accept its terms at {Source.Url}, then log in with `hf auth login` or set HF_TOKEN. Files downloaded earlier with the Hugging Face tools are used from their cache without a token."
            : $"{what} was not found, or the token cannot read it. For a gated repository, accept its terms at {Source.Url} with the token's account.",
        HttpStatusCode.Forbidden =>
            $"Access to {what} was denied. Accept the repository's terms at {Source.Url} with the account you logged in with (`hf auth whoami` shows it).",
        HttpStatusCode.NotFound =>
            $"{what} was not found at revision {Source.Revision}.",
        _ => null,
    };

    private static bool IsUnder(string folder, string parent) =>
        parent.Length == 0 || folder.StartsWith(parent + "/", StringComparison.Ordinal);
}