using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models.Qwen3;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Examples demonstrating Qwen3 TTS usage including basic synthesis, voice cloning, batch
/// processing, and streaming generation.
/// </summary>
public static class Qwen3TtsExample
{
    private const string DefaultText =
        "Hello world, this is Qwen 3 speaking. We have a successful generation of output audio.";

    /// <summary>
    /// Basic Qwen3 TTS example using default settings.
    /// </summary>
    public static async Task RunBasicGenerationAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Qwen3 TTS Basic Generation Example ===\n");

        var settings = ExampleSettings.Current.Qwen3;
        string modelDir = modelDirectory ?? settings.ModelDirectory;
        string onnxDir = settings.ResolveOnnxDirectory(gpu: true);

        Console.WriteLine("Loading Qwen3 TTS model...");
        using var model = new Qwen3TTS(modelDir, onnxDir);
        Console.WriteLine("Model loaded successfully!\n");

        string text = DefaultText;
        Console.WriteLine($"Generating speech for: \"{text}\"\n");

        var timer = Stopwatch.StartNew();
        var result = model.Generate(text, maxNewTokens: 1024);
        timer.Stop();

        string outputPath = $"qwen3_basic_{Guid.NewGuid()}.wav";
        AudioFile.WriteWav(outputPath, result.Audio, result.SampleRate);

        Console.WriteLine($"Generated {result.DurationSeconds:F2}s of audio in {timer.Elapsed.TotalSeconds:F2}s " +
                          $"(RTF {result.DurationSeconds / timer.Elapsed.TotalSeconds:F2})");
        Console.WriteLine($"Audio saved to: {outputPath}\n");

        await Task.CompletedTask;
    }

    /// <summary>
    /// Voice cloning example using a reference audio file.
    /// </summary>
    public static async Task RunVoiceCloningAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Qwen3 TTS Voice Cloning Example ===\n");

        var settings = ExampleSettings.Current.Qwen3;
        string modelDir = modelDirectory ?? settings.ModelDirectory;
        string onnxDir = settings.ResolveOnnxDirectory(gpu: true);
        string refAudioPath = settings.ReferenceAudioPath;
        string? refText = string.IsNullOrWhiteSpace(settings.ReferenceTextPath)
            ? null
            : File.ReadAllText(settings.ReferenceTextPath).Trim();

        Console.WriteLine("Loading Qwen3 TTS model...");
        using var model = new Qwen3TTS(modelDir, onnxDir);
        Console.WriteLine("Model loaded successfully!\n");

        string text = DefaultText;
        Console.WriteLine($"Generating speech (voice clone) for: \"{text}\"\n");

        var timer = Stopwatch.StartNew();
        var result = model.GenerateWithVoiceClone(text, refAudioPath, refText);
        timer.Stop();

        string outputPath = $"qwen3_cloned_{Guid.NewGuid()}.wav";
        AudioFile.WriteWav(outputPath, result.Audio, result.SampleRate);

        Console.WriteLine($"Generated {result.DurationSeconds:F2}s of audio in {timer.Elapsed.TotalSeconds:F2}s " +
                          $"(RTF {result.DurationSeconds / timer.Elapsed.TotalSeconds:F2})");
        Console.WriteLine($"Audio saved to: {outputPath}\n");

        await Task.CompletedTask;
    }

    /// <summary>
    /// Streaming example that collects chunks and saves the assembled audio.
    /// </summary>
    public static async Task RunStreamingAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Qwen3 TTS Streaming Example ===\n");

        var settings = ExampleSettings.Current.Qwen3;
        string modelDir = modelDirectory ?? settings.ModelDirectory;
        string onnxDir = settings.ResolveOnnxDirectory(gpu: true);

        Console.WriteLine("Loading Qwen3 TTS model...");
        using var model = new Qwen3TTS(modelDir, onnxDir);
        Console.WriteLine("Model loaded successfully!\n");

        string text = DefaultText;
        Console.WriteLine($"Streaming speech for: \"{text}\"\n");

        var audioChunks = new List<float>();
        int totalFrames = 0;
        int chunkCount = 0;

        var timer = Stopwatch.StartNew();
        int sampleRate = 0;

        foreach (var chunk in model.GenerateStreaming(new StreamingOptions
        {
            Text = text,
            MaxNewTokens = 1024,
            ChunkSizeFrames = 10,
            DecodeChunks = true
        }))
        {
            if (chunk.Audio is { Length: > 0 })
                audioChunks.AddRange(chunk.Audio);

            sampleRate = chunk.SampleRate;
            chunkCount++;

            if (chunk.IsLast)
            {
                totalFrames = chunk.TotalFramesSoFar;
                break;
            }
        }

        timer.Stop();

        double durationSeconds = sampleRate > 0 ? audioChunks.Count / (double)sampleRate : 0;
        string outputPath = $"qwen3_streaming_{Guid.NewGuid()}.wav";
        AudioFile.WriteWav(outputPath, audioChunks.ToArray(), sampleRate > 0 ? sampleRate : 24000);

        Console.WriteLine($"Received {chunkCount} chunks, {totalFrames} total frames");
        Console.WriteLine($"Generated {durationSeconds:F2}s of audio in {timer.Elapsed.TotalSeconds:F2}s " +
                          $"(RTF {durationSeconds / timer.Elapsed.TotalSeconds:F2})");
        Console.WriteLine($"Audio saved to: {outputPath}\n");

        await Task.CompletedTask;
    }

    /// <summary>
    /// Batch synthesis example that generates audio for multiple texts in one pass.
    /// </summary>
    public static async Task RunBatchAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Qwen3 TTS Batch Generation Example ===\n");

        var settings = ExampleSettings.Current.Qwen3;
        string modelDir = modelDirectory ?? settings.ModelDirectory;
        string onnxDir = settings.ResolveOnnxDirectory(gpu: true);

        Console.WriteLine("Loading Qwen3 TTS model...");
        using var model = new Qwen3TTS(modelDir, onnxDir);
        Console.WriteLine("Model loaded successfully!\n");

        string[] texts =
        [
            "This is the first sentence in the batch.",
            "This is the second sentence in the batch.",
            "And this is the third and final sentence.",
        ];

        Console.WriteLine($"Generating speech for {texts.Length} texts...\n");

        var timer = Stopwatch.StartNew();
        var results = model.GenerateBatch(texts);
        timer.Stop();

        var runId = Guid.NewGuid();
        for (int i = 0; i < results.Count; i++)
        {
            string outputPath = $"qwen3_batch_{runId}_{i}.wav";
            AudioFile.WriteWav(outputPath, results[i].Audio, results[i].SampleRate);
            Console.WriteLine($"  [{i}] {results[i].DurationSeconds:F2}s → {outputPath}");
        }

        Console.WriteLine($"\nBatch completed in {timer.Elapsed.TotalSeconds:F2}s\n");

        await Task.CompletedTask;
    }
}