using System.Globalization;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using NeuralCodecs.Core.Exceptions;

namespace NeuralCodecs.Core.Loading;

/// <summary>Lists and downloads the files of one <see cref="ModelSource"/>. Each <see cref="ModelHost"/> has a subclass.</summary>
internal abstract class HostClient
{
    /// <summary>A listed file.</summary>
    /// <param name="Path">Path within the source</param>
    /// <param name="Size">Size in bytes, or -1 when the host does not report it</param>
    /// <param name="Sha256">SHA-256 as hex, or null when the host lists none and the source gives none</param>
    /// <param name="BlobId">Git blob id (SHA-1 of the blob), used to check Hugging Face files stored in git</param>
    /// <param name="DownloadUrl">Address the file is downloaded from</param>
    internal sealed record RemoteFile(string Path, long Size, string? Sha256, string? BlobId, string DownloadUrl);

    private const int BufferSize = 1 << 20;
    private const long ProgressInterval = 4L << 20;

    /// <summary>Longest wait for response headers or for the next block of a download.</summary>
    internal static TimeSpan StallTimeout { get; set; } = TimeSpan.FromSeconds(60);

    private static readonly Lazy<HttpClient> SharedClient = new(() =>
    {
        var client = new HttpClient(new SocketsHttpHandler
        {
            AllowAutoRedirect = true,
            AutomaticDecompression = DecompressionMethods.None,
            PooledConnectionLifetime = TimeSpan.FromMinutes(5),
        })
        {
            Timeout = Timeout.InfiniteTimeSpan,
        };
        return client;
    });

    private readonly HttpClient _client;

    protected HostClient(HttpClient client, ModelSource source)
    {
        _client = client;
        Source = source;
    }

    /// <summary>The source being listed and downloaded.</summary>
    protected ModelSource Source { get; }

    /// <summary>Creates the client for the source's host.</summary>
    public static HostClient Create(ModelSource source, ModelDownloadOptions options)
    {
        var http = options.HttpClient ?? Shared;
        return source.Host switch
        {
            ModelHost.GitHub => new GitHubClient(http, source, ModelHub.ResolveGitHubToken(options)),
            ModelHost.Url => new UrlClient(http, source),
            _ => new HuggingFaceClient(http, source, ModelHub.ResolveEndpoint(options), ModelHub.ResolveToken(options)),
        };
    }

    /// <summary>Shared client with no overall timeout. Stalls are caught by <see cref="StallTimeout"/>.</summary>
    public static HttpClient Shared => SharedClient.Value;

    /// <summary>Lists the files the patterns can match, keyed by path.</summary>
    public abstract Task<IReadOnlyDictionary<string, RemoteFile>> ListAsync(IReadOnlyList<string> patterns, CancellationToken cancellationToken);

    /// <summary>Adds the host's headers, such as a token, to a request.</summary>
    protected abstract void Authorize(HttpRequestMessage request);

    /// <summary>Describes a failed request in the host's terms, or returns null for the generic message.</summary>
    /// <param name="response">The failed response</param>
    /// <param name="what">The repository, or a file in it</param>
    protected abstract string? DescribeFailure(HttpResponseMessage response, string what);

    /// <summary>
    /// Downloads one file into <c>{localPath}.partial</c>, resuming an earlier partial file, checks its size and
    /// hash, then moves it into place.
    /// </summary>
    /// <param name="file">Listed file</param>
    /// <param name="localPath">Destination</param>
    /// <param name="onProgress">Receives the bytes of the file on disk</param>
    /// <param name="cancellationToken">Cancels the download and keeps the partial file</param>
    /// <exception cref="LoadException">The host refused the file, the transfer failed or stalled, or the file failed its check</exception>
    public async Task DownloadFileAsync(RemoteFile file, string localPath, Action<long> onProgress, CancellationToken cancellationToken)
    {
        try
        {
            await DownloadFileCoreAsync(file, localPath, onProgress, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when ((ex is TimeoutException or HttpRequestException or IOException) && !cancellationToken.IsCancellationRequested)
        {
            throw new LoadException(
                $"Downloading {file.Path} from {Source.RepoId} failed: {ex.Message} The partial file is kept, so the next call resumes it.",
                ex, Source.RepoId, localPath, Source.Revision);
        }
    }

    private async Task DownloadFileCoreAsync(RemoteFile file, string localPath, Action<long> onProgress, CancellationToken cancellationToken)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(localPath)!);
        var partialPath = localPath + ".partial";
        var url = file.DownloadUrl;
        var knownSize = file.Size >= 0;

        var existing = File.Exists(partialPath) ? new FileInfo(partialPath).Length : 0;
        if (!knownSize || existing > file.Size)
        {
            File.Delete(partialPath);
            existing = 0;
        }

        using var hash = CreateHash(file);
        if (!knownSize || existing < file.Size || file.Size == 0)
        {
            using var response = await SendAsync(HttpMethod.Get, url, existing > 0 ? existing : null, cancellationToken).ConfigureAwait(false);

            if (response.StatusCode == HttpStatusCode.RequestedRangeNotSatisfiable)
            {
                // The partial file is not a prefix the server accepts. Start over.
                File.Delete(partialPath);
                await DownloadFileCoreAsync(file, localPath, onProgress, cancellationToken).ConfigureAwait(false);
                return;
            }
            EnsureSuccess(response, file.Path);

            var resume = existing > 0 && response.StatusCode == HttpStatusCode.PartialContent;
            if (resume)
                await HashFileAsync(partialPath, hash, cancellationToken).ConfigureAwait(false);
            else
                existing = 0;

            var stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            await using (stream.ConfigureAwait(false))
            {
                var output = new FileStream(partialPath, resume ? FileMode.Append : FileMode.Create, FileAccess.Write, FileShare.None, BufferSize, useAsync: true);
                await using (output.ConfigureAwait(false))
                {
                    await CopyAsync(stream, output, hash, existing, file.Size, onProgress, cancellationToken).ConfigureAwait(false);
                }
            }
        }
        else
        {
            await HashFileAsync(partialPath, hash, cancellationToken).ConfigureAwait(false);
        }

        var length = new FileInfo(partialPath).Length;
        if (knownSize && length != file.Size)
        {
            File.Delete(partialPath);
            throw new LoadException(
                $"{file.Path} from {Source.RepoId} has {length} bytes, but the host lists {file.Size}.",
                Source.RepoId, localPath, Source.Revision);
        }

        var actual = Convert.ToHexStringLower(hash.GetHashAndReset());
        var expected = file.Sha256 ?? file.BlobId;
        if (expected is not null && !string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
        {
            File.Delete(partialPath);
            throw new LoadException(
                $"{file.Path} from {Source.RepoId} failed its hash check (expected {expected}, got {actual}). It was deleted, so the next call downloads it again.",
                Source.RepoId, localPath, Source.Revision);
        }

        File.Move(partialPath, localPath, overwrite: true);
    }

    /// <summary>Gets whether a local file has the listed hash.</summary>
    public static bool HashMatches(string path, RemoteFile file)
    {
        var expected = file.Sha256 ?? file.BlobId;
        if (expected is null)
            return true;

        using var hash = CreateHash(file);
        using var stream = File.OpenRead(path);
        var buffer = new byte[BufferSize];
        int read;
        while ((read = stream.Read(buffer, 0, buffer.Length)) > 0)
            hash.AppendData(buffer, 0, read);
        return string.Equals(Convert.ToHexStringLower(hash.GetHashAndReset()), expected, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>SHA-256 when one is listed. Git blob ids are the SHA-1 of a "blob {size}\0" header and the content.</summary>
    private static IncrementalHash CreateHash(RemoteFile file)
    {
        if (file.Sha256 is not null || file.BlobId is null)
            return IncrementalHash.CreateHash(HashAlgorithmName.SHA256);

        // SHA-1 is what git uses for blob ids. It only detects corrupt downloads here.
#pragma warning disable S4790
        var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA1);
#pragma warning restore S4790
        hash.AppendData(Encoding.ASCII.GetBytes($"blob {file.Size.ToString(CultureInfo.InvariantCulture)}\0"));
        return hash;
    }

    private static async Task HashFileAsync(string path, IncrementalHash hash, CancellationToken cancellationToken)
    {
        var input = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, BufferSize, useAsync: true);
        await using (input.ConfigureAwait(false))
        {
            var buffer = new byte[BufferSize];
            int read;
            while ((read = await input.ReadAsync(buffer, cancellationToken).ConfigureAwait(false)) > 0)
                hash.AppendData(buffer, 0, read);
        }
    }

    private static async Task CopyAsync(
        Stream input,
        Stream output,
        IncrementalHash hash,
        long written,
        long size,
        Action<long> onProgress,
        CancellationToken cancellationToken)
    {
        var buffer = new byte[BufferSize];
        var lastReport = written;
        using var stall = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        while (true)
        {
            stall.CancelAfter(StallTimeout);
            int read;
            try
            {
                read = await input.ReadAsync(buffer, stall.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                throw new TimeoutException($"The download stalled for {StallTimeout.TotalSeconds:0} s.");
            }
            if (read == 0)
                break;

            await output.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
            hash.AppendData(buffer, 0, read);
            written += read;
            if (written - lastReport >= ProgressInterval || written == size)
            {
                onProgress(written);
                lastReport = written;
            }
        }
    }

    /// <summary>Sends a request with the host's headers and returns once the headers arrive.</summary>
    protected async Task<HttpResponseMessage> SendAsync(HttpMethod method, string url, long? rangeStart, CancellationToken cancellationToken, long? rangeEnd = null)
    {
        using var request = new HttpRequestMessage(method, url);
        request.Headers.UserAgent.ParseAdd(ModelHub.UserAgent);
        Authorize(request);
        if (rangeStart is { } start)
            request.Headers.Range = new RangeHeaderValue(start, rangeEnd);

        using var stall = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        stall.CancelAfter(StallTimeout);
        try
        {
            return await _client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, stall.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            throw new LoadException(
                $"{Source.RepoId} did not respond within {StallTimeout.TotalSeconds:0} s ({url}).",
                new TimeoutException(), Source.RepoId, null, Source.Revision);
        }
        catch (HttpRequestException ex)
        {
            throw new LoadException($"Could not reach the host of {Source.RepoId} ({url}): {ex.Message}", ex, Source.RepoId, null, Source.Revision);
        }
    }

    /// <summary>Throws a <see cref="LoadException"/> that explains a failed response.</summary>
    protected void EnsureSuccess(HttpResponseMessage response, string? filePath)
    {
        if (response.IsSuccessStatusCode)
            return;

        var what = filePath is null ? Source.RepoId : $"{filePath} in {Source.RepoId}";
        var message = DescribeFailure(response, what) ?? response.StatusCode switch
        {
            HttpStatusCode.NotFound => $"{what} was not found.",
            _ => $"The host returned {(int)response.StatusCode} {response.ReasonPhrase} for {what}.",
        };
        throw new LoadException(message, new HttpRequestException(message, null, response.StatusCode), Source.RepoId, null, Source.Revision);
    }

    /// <summary>Gets the next page from a <c>Link</c> header.</summary>
    protected static string? NextPage(HttpResponseMessage response)
    {
        if (!response.Headers.TryGetValues("Link", out var values))
            return null;

        foreach (var value in values)
        {
            foreach (var part in value.Split(','))
            {
                var segments = part.Split(';');
                if (segments.Length < 2 || !segments.Skip(1).Any(s => s.Trim().Equals("rel=\"next\"", StringComparison.OrdinalIgnoreCase)))
                    continue;
                var target = segments[0].Trim();
                if (target.StartsWith('<') && target.EndsWith('>'))
                    return target[1..^1];
            }
        }
        return null;
    }

    /// <summary>Escapes each segment of a path.</summary>
    protected static string EscapePath(string path) => string.Join('/', path.Split('/').Select(Uri.EscapeDataString));
}
