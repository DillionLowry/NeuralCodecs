using NeuralCodecs.Core.Exceptions;
using System.Text.Json;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Settings of a Supertonic export, read from its tts.json. Supertonic is a latent diffusion
/// text-to-speech model that denoises latents step by step and decodes them with a vocoder.
/// </summary>
public sealed record SupertonicConfig
{
    /// <summary>Sample rate of the generated audio. Default: 24000.</summary>
    public int SampleRate { get; init; } = 24000;

    /// <summary>Latent frames per vocoder chunk before compression. Default: 256.</summary>
    public int BaseChunkSize { get; init; } = 256;

    /// <summary>Compression factor of the latent chunks. Default: 4.</summary>
    public int ChunkCompressFactor { get; init; } = 4;

    /// <summary>Latent dimension before compression. Default: 64.</summary>
    public int LatentDim { get; init; } = 64;

    /// <summary>
    /// Reads tts.json from a model directory. A directory without one uses the defaults.
    /// </summary>
    /// <exception cref="ConfigurationException">tts.json exists but could not be parsed.</exception>
    public static SupertonicConfig LoadFromDirectory(string modelDirectory)
    {
        var path = Path.Combine(modelDirectory, "tts.json");
        if (!File.Exists(path))
            return new SupertonicConfig();

        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var root = doc.RootElement;
            var config = new SupertonicConfig();

            if (root.TryGetProperty("ae", out var ae))
            {
                if (ae.TryGetProperty("sample_rate", out var sr))
                    config = config with { SampleRate = sr.GetInt32() };
                if (ae.TryGetProperty("base_chunk_size", out var bcs))
                    config = config with { BaseChunkSize = bcs.GetInt32() };
            }

            if (root.TryGetProperty("ttl", out var ttl))
            {
                if (ttl.TryGetProperty("chunk_compress_factor", out var ccf))
                    config = config with { ChunkCompressFactor = ccf.GetInt32() };
                if (ttl.TryGetProperty("latent_dim", out var ld))
                    config = config with { LatentDim = ld.GetInt32() };
            }

            return config;
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or FormatException or IOException)
        {
            throw new ConfigurationException($"Could not parse Supertonic tts.json at {path}: {ex.Message}", ex);
        }
    }
}
