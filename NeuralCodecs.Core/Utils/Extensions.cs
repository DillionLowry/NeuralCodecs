namespace NeuralCodecs.Core.Utils;

/// <summary>
/// Provides extension methods for Stream and Collection types.
/// </summary>
internal static class Extensions
{
    /// <summary>
    /// Asynchronously copies a stream to another stream with progress reporting.
    /// </summary>
    /// <param name="source">Stream to copy from</param>
    /// <param name="destination">Stream to copy to</param>
    /// <param name="bufferSize">Copy buffer size</param>
    /// <param name="progress">Optional progress reporter for bytes read</param>
    /// <param name="ct">Cancellation token</param>
    /// <returns>Task for the copy operation</returns>
    public static async Task CopyToAsync(
        this Stream source,
        Stream destination,
        int bufferSize,
        IProgress<long>? progress = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(destination);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(bufferSize);

        var buffer = new byte[bufferSize];
        long totalBytesRead = 0;

        while (true)
        {
            int bytesRead = await source.ReadAsync(buffer, ct).ConfigureAwait(false);
            if (bytesRead == 0)
            {
                break; // End of stream
            }

            await destination.WriteAsync(buffer.AsMemory(0, bytesRead), ct).ConfigureAwait(false);

            totalBytesRead += bytesRead;
            progress?.Report(totalBytesRead);

            if (ct.IsCancellationRequested)
            {
                break;
            }
        }

        // Ensure writes are flushed
        await destination.FlushAsync(ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Asynchronously copies a stream to another stream with progress reporting.
    /// </summary>
    /// <param name="source">Stream to copy from</param>
    /// <param name="destination">Stream to copy to</param>
    /// <param name="progress">Progress reporter for bytes read</param>
    /// <param name="ct">Cancellation token</param>
    /// <returns>Task for the copy operation</returns>
    public static Task CopyToAsync(
        this Stream source,
        Stream destination,
        IProgress<long>? progress = null,
        CancellationToken ct = default)
    {
        return source.CopyToAsync(destination, 81920, progress, ct);
    }

    /// <summary>
    /// Returns true if the collection is null or empty.
    /// </summary>
    /// <typeparam name="T">Element type</typeparam>
    /// <param name="collection">Collection to check</param>
    /// <returns>True if the collection is null or empty</returns>
    public static bool IsNullOrEmpty<T>(this ICollection<T>? collection)
    {
        return collection == null || collection.Count == 0;
    }
}