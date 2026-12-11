using System.Text.Json;

namespace NeuralCodecs.Core.Loading;

/// <summary>
/// What a cached revision holds: the files each pattern matched, and the size and hashes of each file. It lets a
/// cached source resolve without listing the repository again.
/// </summary>
internal sealed class CacheManifest
{
    /// <summary>Recorded file entry.</summary>
    /// <param name="Size">Size in bytes</param>
    /// <param name="Sha256">Listed SHA-256, or null</param>
    /// <param name="BlobId">Git blob id, or null</param>
    internal sealed record FileEntry(long Size, string? Sha256, string? BlobId)
    {
        public bool Matches(HostClient.RemoteFile file) =>
            Size == file.Size &&
            string.Equals(Sha256, file.Sha256, StringComparison.OrdinalIgnoreCase) &&
            (Sha256 is not null || string.Equals(BlobId, file.BlobId, StringComparison.OrdinalIgnoreCase));
    }

    public Dictionary<string, List<string>> Patterns { get; } = new(StringComparer.Ordinal);

    public Dictionary<string, FileEntry> Files { get; } = new(StringComparer.Ordinal);

    /// <summary>Gets the files of <paramref name="source"/> when every pattern was resolved before and its files are on disk.</summary>
    public List<string>? TryResolve(ModelSource source, string directory)
    {
        var selected = new SortedSet<string>(StringComparer.Ordinal);
        foreach (var pattern in source.Files.Concat(source.OptionalFiles))
        {
            if (!Patterns.TryGetValue(pattern, out var paths))
                return null;
            selected.UnionWith(paths);
        }
        if (selected.Count == 0)
            return null;

        foreach (var path in selected)
        {
            if (!Files.TryGetValue(path, out var entry))
                return null;
            var info = new FileInfo(ModelHub.LocalPath(directory, path));
            if (!info.Exists || info.Length != entry.Size)
                return null;
        }
        return [.. selected];
    }

    /// <summary>Reads a manifest, or returns an empty one when the file is missing or unreadable.</summary>
    public static CacheManifest Load(string path)
    {
        var manifest = new CacheManifest();
        if (!File.Exists(path))
            return manifest;

        try
        {
            using var document = JsonDocument.Parse(File.ReadAllBytes(path));
            var root = document.RootElement;
            if (root.TryGetProperty("patterns", out var patterns))
            {
                foreach (var pattern in patterns.EnumerateObject())
                    manifest.Patterns[pattern.Name] = [.. pattern.Value.EnumerateArray().Select(p => p.GetString()!)];
            }
            if (root.TryGetProperty("files", out var files))
            {
                foreach (var file in files.EnumerateObject())
                {
                    var value = file.Value;
                    manifest.Files[file.Name] = new FileEntry(
                        value.GetProperty("size").GetInt64(),
                        value.TryGetProperty("sha256", out var sha) ? sha.GetString() : null,
                        value.TryGetProperty("blobId", out var blob) ? blob.GetString() : null);
                }
            }
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or KeyNotFoundException or IOException)
        {
            // A damaged manifest only costs a new listing, so start over.
            return new CacheManifest();
        }
        return manifest;
    }

    /// <summary>Writes the manifest through a temporary file, so readers never see a partial one.</summary>
    public void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var temp = path + ".tmp";
        using (var stream = File.Create(temp))
        using (var writer = new Utf8JsonWriter(stream, new JsonWriterOptions { Indented = true }))
        {
            writer.WriteStartObject();
            writer.WriteStartObject("patterns");
            foreach (var (pattern, paths) in Patterns.OrderBy(p => p.Key, StringComparer.Ordinal))
            {
                writer.WriteStartArray(pattern);
                foreach (var p in paths)
                    writer.WriteStringValue(p);
                writer.WriteEndArray();
            }
            writer.WriteEndObject();

            writer.WriteStartObject("files");
            foreach (var (file, entry) in Files.OrderBy(f => f.Key, StringComparer.Ordinal))
            {
                writer.WriteStartObject(file);
                writer.WriteNumber("size", entry.Size);
                if (entry.Sha256 is not null)
                    writer.WriteString("sha256", entry.Sha256);
                if (entry.BlobId is not null)
                    writer.WriteString("blobId", entry.BlobId);
                writer.WriteEndObject();
            }
            writer.WriteEndObject();
            writer.WriteEndObject();
        }
        File.Move(temp, path, overwrite: true);
    }
}
