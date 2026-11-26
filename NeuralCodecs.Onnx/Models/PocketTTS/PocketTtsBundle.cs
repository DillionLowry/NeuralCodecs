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

    public static PocketTtsBundle Load(string path)
    {
        using var stream = File.OpenRead(path);
        return JsonSerializer.Deserialize<PocketTtsBundle>(stream)
            ?? throw new InvalidDataException($"Could not parse PocketTTS bundle metadata at '{path}'.");
    }
}