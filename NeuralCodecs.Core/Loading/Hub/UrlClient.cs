using System.Net;

namespace NeuralCodecs.Core.Loading;

/// <summary>Downloads files under a plain HTTP or HTTPS address. Each file is checked with a
/// request for its headers.</summary>
internal sealed class UrlClient : HostClient
{
    public UrlClient(HttpClient client, ModelSource source)
        : base(client, source)
    {
    }

    /// <summary>Lists the files that exist. The patterns of a URL source are plain paths.</summary>
    public override async Task<IReadOnlyDictionary<string, RemoteFile>> ListAsync(IReadOnlyList<string> patterns, CancellationToken cancellationToken)
    {
        var files = new Dictionary<string, RemoteFile>(StringComparer.Ordinal);
        foreach (var path in patterns.Distinct(StringComparer.Ordinal))
        {
            var url = $"{Source.RepoId}/{EscapePath(path)}";
            var size = await GetSizeAsync(url, path, cancellationToken).ConfigureAwait(false);
            if (size is null)
                continue;

            var sha256 = Source.Checksums?.TryGetValue(path, out var expected) == true ? expected : null;
            files[path] = new RemoteFile(path, size.Value, sha256, null, url);
        }
        return files;
    }

    /// <summary>Gets the size of a file, -1 when the server does not report it, or null when it
    /// does not exist.</summary>
    private async Task<long?> GetSizeAsync(string url, string path, CancellationToken cancellationToken)
    {
        using (var head = await SendAsync(HttpMethod.Head, url, null, cancellationToken).ConfigureAwait(false))
        {
            if (head.StatusCode == HttpStatusCode.NotFound)
                return null;
            if (head.IsSuccessStatusCode)
                return head.Content.Headers.ContentLength ?? -1;
            if (head.StatusCode is not (HttpStatusCode.MethodNotAllowed or HttpStatusCode.NotImplemented or HttpStatusCode.Forbidden))
                EnsureSuccess(head, path);
        }

        // Some servers refuse HEAD. A one-byte range request reports the full size in Content-Range.
        using var range = await SendAsync(HttpMethod.Get, url, 0, cancellationToken, rangeEnd: 0).ConfigureAwait(false);
        if (range.StatusCode == HttpStatusCode.NotFound)
            return null;
        EnsureSuccess(range, path);
        return range.Content.Headers.ContentRange?.Length
            ?? (range.StatusCode == HttpStatusCode.OK ? range.Content.Headers.ContentLength : null)
            ?? -1;
    }

    protected override void Authorize(HttpRequestMessage request)
    {
        // Plain addresses take no token.
    }

    protected override string? DescribeFailure(HttpResponseMessage response, string what) => null;
}