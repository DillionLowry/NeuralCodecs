using System.Text;
using System.Text.Json;
using NeuralCodecs.Core.Loading;

namespace NeuralCodecs.Onnx.Hub;

/// <summary>Named model sources and source templates read from <c>model_sources.json</c>.</summary>
/// <remarks>
/// The defaults are embedded in the assembly. A file named by <see cref="OverrideVariable"/> is read after them
/// and replaces entries with the same name.
/// </remarks>
internal sealed class ModelSourceCatalog
{
    internal const string ResourceName = "NeuralCodecs.Onnx.Hub.model_sources.json";
    internal const string OverrideVariable = "NEURALCODECS_MODEL_SOURCES";

    private static readonly JsonDocumentOptions JsonOptions = new()
    {
        CommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true,
    };

    private readonly Dictionary<string, ModelSource> _sources = new(StringComparer.Ordinal);
    private readonly Dictionary<string, ModelSourceTemplate> _templates = new(StringComparer.Ordinal);

    /// <summary>Names of the fixed sources.</summary>
    public IReadOnlyCollection<string> Names => _sources.Keys;

    /// <summary>Loads the embedded defaults, then the file named by <see cref="OverrideVariable"/> if it is set.</summary>
    /// <exception cref="InvalidDataException">A file is not valid</exception>
    public static ModelSourceCatalog Load()
    {
        var catalog = new ModelSourceCatalog();
        using (var stream = typeof(ModelSourceCatalog).Assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidOperationException($"Embedded resource '{ResourceName}' is missing."))
        {
            catalog.Merge(stream, "embedded model_sources.json");
        }

        var overridePath = Environment.GetEnvironmentVariable(OverrideVariable);
        if (!string.IsNullOrWhiteSpace(overridePath))
        {
            if (!File.Exists(overridePath))
                throw new InvalidDataException($"{OverrideVariable} names '{overridePath}', which does not exist.");
            using var file = File.OpenRead(overridePath);
            catalog.Merge(file, overridePath);
        }

        return catalog;
    }

    /// <summary>Reads a file and adds or replaces its entries.</summary>
    /// <param name="json">The file content</param>
    /// <param name="origin">Name used in error messages</param>
    /// <exception cref="InvalidDataException">The file is not valid</exception>
    public void Merge(Stream json, string origin)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(json, JsonOptions);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"{origin} is not valid JSON: {ex.Message}", ex);
        }

        using (document)
        {
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException($"{origin} must hold a JSON object.");

            foreach (var property in root.EnumerateObject())
            {
                switch (property.Name)
                {
                    case "sources":
                        foreach (var entry in Entries(property.Value, origin, "sources"))
                            _sources[entry.Name] = ReadSource(entry.Value, $"{origin}: sources.{entry.Name}");
                        break;
                    case "templates":
                        foreach (var entry in Entries(property.Value, origin, "templates"))
                            _templates[entry.Name] = ReadTemplate(entry.Value, $"{origin}: templates.{entry.Name}");
                        break;
                    default:
                        throw new InvalidDataException($"{origin}: unknown property '{property.Name}'. Expected 'sources' or 'templates'.");
                }
            }
        }
    }

    /// <summary>Gets a fixed source.</summary>
    /// <exception cref="ArgumentException">No source has that name</exception>
    public ModelSource Get(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        return _sources.TryGetValue(name, out var source)
            ? source
            : throw new ArgumentException($"No model source is named '{name}'. Known sources: {string.Join(", ", _sources.Keys)}.", nameof(name));
    }

    /// <summary>Gets a template.</summary>
    /// <exception cref="InvalidOperationException">No template has that name</exception>
    public ModelSourceTemplate GetTemplate(string name) =>
        _templates.TryGetValue(name, out var template)
            ? template
            : throw new InvalidOperationException($"model_sources.json has no template named '{name}'.");

    private static IEnumerable<JsonProperty> Entries(JsonElement element, string origin, string section)
    {
        if (element.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException($"{origin}: '{section}' must be an object keyed by name.");
        return element.EnumerateObject();
    }

    private static ModelSource ReadSource(JsonElement element, string context)
    {
        var spec = ReadSpec(element, context, "sources", allowParameters: false);
        try
        {
            return spec.Create();
        }
        catch (ArgumentException ex)
        {
            throw new InvalidDataException($"{context}: {ex.Message}", ex);
        }
    }

    private static ModelSourceTemplate ReadTemplate(JsonElement element, string context)
    {
        var spec = ReadSpec(element, context, "templates", allowParameters: true);
        var parameters = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal);
        if (element.TryGetProperty("parameters", out var parameterElement))
        {
            if (parameterElement.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException($"{context}: 'parameters' must map each name to a list of allowed values.");
            foreach (var parameter in parameterElement.EnumerateObject())
                parameters[parameter.Name] = ReadStrings(parameter.Value, $"{context}: parameters.{parameter.Name}");
        }

        return new ModelSourceTemplate(context, spec, parameters);
    }

    private static ModelSourceSpec ReadSpec(JsonElement element, string context, string section, bool allowParameters)
    {
        if (element.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException($"{context} must be an object.");

        foreach (var name in element.EnumerateObject().Select(property => property.Name))
        {
            var known = name is "host" or "repo" or "revision" or "files" or "optionalFiles" or "checksums"
                || (name == "parameters" && allowParameters);
            if (!known)
                throw new InvalidDataException($"{context}: unknown property '{name}' in {section}.");
        }

        var host = ModelHost.HuggingFace;
        if (ReadString(element, "host", context) is { } hostName && !Enum.TryParse(hostName, ignoreCase: true, out host))
        {
            throw new InvalidDataException(
                $"{context}: 'host' is '{hostName}'. Expected one of: {string.Join(", ", Enum.GetNames<ModelHost>())}.");
        }
        if (!Enum.IsDefined(host))
            throw new InvalidDataException($"{context}: 'host' is not a known host.");

        var repo = ReadString(element, "repo", context)
            ?? throw new InvalidDataException($"{context}: 'repo' is required.");
        var revision = ReadString(element, "revision", context) ?? "main";
        if (!element.TryGetProperty("files", out var files))
            throw new InvalidDataException($"{context}: 'files' is required.");
        IReadOnlyList<string> optionalFiles = element.TryGetProperty("optionalFiles", out var optional)
            ? ReadStrings(optional, $"{context}: optionalFiles")
            : [];

        Dictionary<string, string>? checksums = null;
        if (element.TryGetProperty("checksums", out var checksumElement))
        {
            if (checksumElement.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException($"{context}: 'checksums' must map each file path to its SHA-256 as hex.");
            checksums = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var checksum in checksumElement.EnumerateObject())
            {
                checksums[checksum.Name] = ReadString(checksumElement, checksum.Name, $"{context}: checksums")!;
            }
        }

        return new ModelSourceSpec(host, repo, revision, ReadStrings(files, $"{context}: files"), optionalFiles, checksums);
    }

    private static string? ReadString(JsonElement element, string name, string context)
    {
        if (!element.TryGetProperty(name, out var value))
            return null;
        if (value.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(value.GetString()))
            throw new InvalidDataException($"{context}: '{name}' must be a non-empty string.");
        return value.GetString();
    }

    private static string[] ReadStrings(JsonElement element, string context)
    {
        if (element.ValueKind != JsonValueKind.Array || element.GetArrayLength() == 0)
            throw new InvalidDataException($"{context} must be a non-empty array of strings.");

        var values = new string[element.GetArrayLength()];
        var index = 0;
        foreach (var item in element.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(item.GetString()))
                throw new InvalidDataException($"{context} must hold only non-empty strings.");
            values[index++] = item.GetString()!;
        }

        return values;
    }
}

/// <summary>The parts of a source entry in <c>model_sources.json</c>.</summary>
/// <param name="Host">Where the files are hosted</param>
/// <param name="Repo">Repository id, or the base address of a URL source</param>
/// <param name="Revision">Branch, tag, commit or release tag</param>
/// <param name="Files">Required file patterns</param>
/// <param name="OptionalFiles">File patterns that may match nothing</param>
/// <param name="Checksums">Expected SHA-256 by file path, or null</param>
internal sealed record ModelSourceSpec(
    ModelHost Host,
    string Repo,
    string Revision,
    IReadOnlyList<string> Files,
    IReadOnlyList<string> OptionalFiles,
    IReadOnlyDictionary<string, string>? Checksums)
{
    /// <summary>Creates the source.</summary>
    /// <exception cref="ArgumentException">A part is not valid for the host</exception>
    public ModelSource Create() => ModelSource.Create(Host, Repo, Files, Revision, OptionalFiles, Checksums);
}

/// <summary>A source whose repository, revision, files and checksum paths hold <c>{name}</c> placeholders.</summary>
/// <param name="Context">Name used in error messages</param>
/// <param name="Spec">The entry with placeholders</param>
/// <param name="Parameters">Allowed values of the parameters that have a fixed set</param>
internal sealed record ModelSourceTemplate(
    string Context,
    ModelSourceSpec Spec,
    IReadOnlyDictionary<string, IReadOnlyList<string>> Parameters)
{
    /// <summary>Allowed values of a parameter, or an empty list when it accepts any value.</summary>
    public IReadOnlyList<string> AllowedValues(string parameter) =>
        Parameters.TryGetValue(parameter, out var values) ? values : [];

    /// <summary>Fills in the placeholders.</summary>
    /// <param name="values">Parameter values by name</param>
    /// <returns>The source</returns>
    /// <exception cref="ArgumentException">
    /// A value is not one of the allowed values of its parameter, or holds a brace, path separator, wildcard or <c>..</c>
    /// </exception>
    /// <exception cref="InvalidDataException">The template uses a placeholder without a value, or the result is not a valid source</exception>
    public ModelSource Create(IReadOnlyDictionary<string, string> values)
    {
        foreach (var (name, value) in values)
        {
            // Values are user input placed inside paths, so they must not change the path's structure.
            if (value.AsSpan().IndexOfAny("{}/\\*?") >= 0 || value.Contains("..", StringComparison.Ordinal))
                throw new ArgumentException($"'{value}' must not hold braces, path separators, wildcards or '..'.", name);
            if (Parameters.TryGetValue(name, out var allowed) && !allowed.Contains(value, StringComparer.Ordinal))
                throw new ArgumentException($"'{value}' is not a known {name}. Expected one of: {string.Join(", ", allowed)}.", name);
        }

        var spec = new ModelSourceSpec(
            Spec.Host,
            Fill(Spec.Repo, values),
            Fill(Spec.Revision, values),
            [.. Spec.Files.Select(file => Fill(file, values))],
            [.. Spec.OptionalFiles.Select(file => Fill(file, values))],
            Spec.Checksums?.ToDictionary(pair => Fill(pair.Key, values), pair => pair.Value, StringComparer.Ordinal));
        try
        {
            return spec.Create();
        }
        catch (ArgumentException ex)
        {
            throw new InvalidDataException($"{Context}: {ex.Message}", ex);
        }
    }

    private string Fill(string text, IReadOnlyDictionary<string, string> values)
    {
        var builder = new StringBuilder(text);
        foreach (var (name, value) in values)
            builder.Replace("{" + name + "}", value);

        var result = builder.ToString();
        var open = result.IndexOf('{', StringComparison.Ordinal);
        if (open >= 0)
        {
            var close = result.IndexOf('}', open);
            var placeholder = close > open ? result[open..(close + 1)] : result[open..];
            throw new InvalidDataException($"{Context}: '{text}' uses {placeholder}, which has no value here.");
        }

        return result;
    }
}
