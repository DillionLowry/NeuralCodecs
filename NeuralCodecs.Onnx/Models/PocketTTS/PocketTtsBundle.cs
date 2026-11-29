using System.Text.Json;
using System.Text.Json.Serialization;

namespace NeuralCodecs.Onnx.Models.PocketTTS;

/// <summary>
/// Describes one streaming state tensor in a PocketTTS ONNX graph.
/// </summary>
internal sealed class PocketTtsStateEntry
{
    [JsonPropertyName("input_name")] public required string InputName { get; init; }
    [JsonPropertyName("output_name")] public string? OutputName { get; init; }
    [JsonPropertyName("shape")] public required long[] Shape { get; init; }
    [JsonPropertyName("dtype")] public required string DataType { get; init; }
    [JsonPropertyName("fill")] public required string Fill { get; init; }
    [JsonPropertyName("index")] public int Index { get; init; }
    [JsonPropertyName("module")] public string? Module { get; init; }
    [JsonPropertyName("key")] public string? Key { get; init; }
}

/// <summary>
/// Metadata stored in a PocketTTS bundle.json file.
/// </summary>
internal sealed class PocketTtsBundle
{
    [JsonPropertyName("sample_rate")] public int SampleRate { get; init; }
    [JsonPropertyName("frame_rate")] public double FrameRate { get; init; }
    [JsonPropertyName("samples_per_frame")] public int SamplesPerFrame { get; init; }
    [JsonPropertyName("latent_dim")] public int LatentDim { get; init; }
    [JsonPropertyName("conditioning_dim")] public int ConditioningDim { get; init; }
    [JsonPropertyName("pad_with_spaces_for_short_inputs")] public bool PadWithSpacesForShortInputs { get; init; }
    [JsonPropertyName("remove_semicolons")] public bool RemoveSemicolons { get; init; }
    [JsonPropertyName("model_recommended_frames_after_eos")] public int? RecommendedFramesAfterEos { get; init; }
    [JsonPropertyName("max_token_per_chunk")] public int MaxTokensPerChunk { get; init; } = 50;
    [JsonPropertyName("insert_bos_before_voice")] public bool InsertBosBeforeVoice { get; init; }
    [JsonPropertyName("predefined_voices")] public string[] PredefinedVoices { get; init; } = [];
    [JsonPropertyName("tokenizer_file")] public required string TokenizerFile { get; init; }
    [JsonPropertyName("bos_before_voice_file")] public string? BosBeforeVoiceFile { get; init; }
    [JsonPropertyName("flow_lm_state_manifest")] public required PocketTtsStateEntry[] FlowState { get; init; }
    [JsonPropertyName("mimi_state_manifest")] public required PocketTtsStateEntry[] MimiState { get; init; }

    /// <summary>
    /// Positions of the flow model's attention caches (the third axis of the cache tensors). The
    /// voice, the text tokens and the generated frames of one chunk each take one. Null when the
    /// manifest has no cache of that layout.
    /// </summary>
    [JsonIgnore]
    public int? CachePositions => FlowState
        .Where(entry => entry.Key == "cache" && entry.Shape.Length == 5)
        .Select(entry => (int?)entry.Shape[2])
        .FirstOrDefault();

    /// <summary>
    /// Reads and checks bundle.json.
    /// </summary>
    /// <exception cref="InvalidDataException">The file is not usable bundle metadata.</exception>
    public static PocketTtsBundle Load(string path)
    {
        PocketTtsBundle? bundle;
        try
        {
            using var stream = File.OpenRead(path);
            bundle = JsonSerializer.Deserialize<PocketTtsBundle>(stream);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Could not parse PocketTTS bundle metadata at '{path}': {ex.Message}", ex);
        }

        var problem = bundle is null ? "it is null" : bundle.FindProblem();
        return problem is null
            ? bundle!
            : throw new InvalidDataException($"PocketTTS bundle metadata at '{path}' is not usable: {problem}.");
    }

    private string? FindProblem()
    {
        if (SampleRate <= 0)
            return "sample_rate must be positive";
        if (!(FrameRate > 0) || double.IsInfinity(FrameRate))
            return "frame_rate must be positive";
        if (SamplesPerFrame <= 0)
            return "samples_per_frame must be positive";
        if (LatentDim <= 0)
            return "latent_dim must be positive";
        if (ConditioningDim <= 0)
            return "conditioning_dim must be positive";
        if (MaxTokensPerChunk <= 0)
            return "max_token_per_chunk must be positive";
        if (RecommendedFramesAfterEos < 0)
            return "model_recommended_frames_after_eos must not be negative";
        if (string.IsNullOrEmpty(TokenizerFile))
            return "tokenizer_file is empty";
        if (InsertBosBeforeVoice && string.IsNullOrEmpty(BosBeforeVoiceFile))
            return "insert_bos_before_voice is set without bos_before_voice_file";
        if (PredefinedVoices is null)
            return "predefined_voices is null";
        return FindStateProblem(FlowState, "flow_lm_state_manifest") ?? FindStateProblem(MimiState, "mimi_state_manifest");
    }

    private static string? FindStateProblem(PocketTtsStateEntry[] entries, string name)
    {
        if (entries is null || entries.Length == 0)
            return $"{name} is empty";
        for (var i = 0; i < entries.Length; i++)
        {
            var entry = entries[i];
            if (entry is null || string.IsNullOrEmpty(entry.InputName))
                return $"{name} entry {i} has no input_name";
            if (entry.Shape is null || entry.Shape.Any(size => size < 0))
                return $"{name} entry {i} has no valid shape";
            if (entry.DataType is not ("float32" or "int64" or "bool"))
                return $"{name} entry {i} has unsupported dtype '{entry.DataType}'";
            if (entry.Index < 0 || entry.Index >= entries.Length)
                return $"{name} entry {i} has index {entry.Index}";
        }
        return null;
    }
}