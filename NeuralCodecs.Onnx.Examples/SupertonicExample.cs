using NAudio.Wave;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example demonstrating Supertonic text-to-speech with voice style-based synthesis. Supertonic is
/// a latent diffusion-based TTS model with iterative denoising.
/// </summary>
public static class SupertonicExample
{
    /// <summary>
    /// Legacy method for backward compatibility.
    /// </summary>
    [Obsolete("Use RunBasicGenerationAsync instead")]
    public static void RunBasicGeneration()
    {
        RunBasicGenerationAsync().Wait();
    }

    /// <summary>
    /// Basic Supertonic TTS example with default settings.
    /// </summary>
    public static async Task RunBasicGenerationAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Supertonic Basic Generation Example ===\n");

        // Paths to models and voice styles
        string modelPath = modelDirectory ?? ExampleSettings.Current.Supertonic.ModelDirectory;  // Directory containing ONNX models
        string voiceStylePath = ExampleSettings.Current.Supertonic.MaleVoiceStylePath;  // Voice style file

        Console.WriteLine("Loading Supertonic model...");
        using var supertonic = new Supertonic(modelPath, runtimeOptions: OnnxRuntimeOptions.Cpu);
        Console.WriteLine($"Model loaded successfully! Sample rate: {supertonic.SampleRate}Hz\n");

        // Load voice style
        Console.WriteLine("Loading voice style...");
        var voiceStyle = Supertonic.LoadVoiceStyle(voiceStylePath);
        Console.WriteLine("Voice style loaded!\n");

        // Generate speech with default settings
        string text = "Hello, this is a test of the Supertonic text to speech system. " +
                      "The quality should be quite good with the default settings.";

        Console.WriteLine($"Generating speech for: \"{text}\"\n");

        var audioSamples = supertonic.Generate(text, new SupertonicGenerationOptions { VoiceStyle = voiceStyle })
            .Samples.ToArray();

        // Save the output
        string outputPath = "supertonic_basic.wav";
        AudioFile.WriteWav(outputPath, audioSamples, supertonic.SampleRate);
        Console.WriteLine($"Audio saved to: {outputPath}");
        Console.WriteLine($"Duration: {audioSamples.Length / (float)supertonic.SampleRate:F2}s\n");
    }

    /// <summary>
    /// Example that passes the voice style path in the options.
    /// </summary>
    public static async Task RunConvenienceOverloadAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Supertonic Convenience Overload Example ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.Supertonic.ModelDirectory;
        string voiceStylePath = ExampleSettings.Current.Supertonic.FemaleVoiceStylePath;  // Female voice style

        using var supertonic = new Supertonic(modelPath, runtimeOptions: OnnxRuntimeOptions.Cpu);

        string text = "This example shows the convenient way to generate speech by providing " +
                      "the voice style path directly.";

        Console.WriteLine($"Text: \"{text}\"\n");

        // The style file is loaded when generation starts
        var audioSamples = supertonic.Generate(text, new SupertonicGenerationOptions { VoiceStylePath = voiceStylePath })
            .Samples.ToArray();

        string outputPath = "supertonic_convenience.wav";
        AudioFile.WriteWav(outputPath, audioSamples, supertonic.SampleRate);
        Console.WriteLine($"Audio saved to: {outputPath}\n");
    }

    /// <summary>
    /// Example demonstrating custom generation options.
    /// </summary>
    public static async Task RunCustomOptionsExampleAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Supertonic Custom Options Example ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.Supertonic.ModelDirectory;
        string voiceStylePath = ExampleSettings.Current.Supertonic.MaleVoiceStylePath;

        using var supertonic = new Supertonic(modelPath, runtimeOptions: OnnxRuntimeOptions.Cpu);
        var voiceStyle = Supertonic.LoadVoiceStyle(voiceStylePath);

        string text = "Testing custom generation parameters for quality versus speed tradeoffs.";

        // Test different quality settings
        var configs = new[]
        {
            ("Fast", SupertonicGenerationOptions.Fast),
            ("Default", new SupertonicGenerationOptions()),
            ("HighQuality", SupertonicGenerationOptions.HighQuality)
        };

        foreach (var (name, options) in configs)
        {
            Console.WriteLine($"\n--- {name} Settings ---");
            Console.WriteLine($"Total Steps: {options.TotalSteps ?? supertonic.DefaultOptions.TotalSteps}");
            Console.WriteLine($"Speed: {options.Speed ?? supertonic.DefaultOptions.Speed}");

            var audioSamples = supertonic.Generate(text, options with { VoiceStyle = voiceStyle }).Samples.ToArray();

            string outputPath = $"supertonic_{name.ToLower()}.wav";
            AudioFile.WriteWav(outputPath, audioSamples, supertonic.SampleRate);
            Console.WriteLine($"Audio saved to: {outputPath}");
        }
    }

    /// <summary>
    /// Example demonstrating long text synthesis with automatic chunking.
    /// </summary>
    public static async Task RunLongTextExampleAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Supertonic Long-Form Text Example ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.Supertonic.ModelDirectory;
        string voiceStylePath = ExampleSettings.Current.Supertonic.MaleVoiceStylePath;

        using var supertonic = new Supertonic(modelPath, runtimeOptions: OnnxRuntimeOptions.Cpu);
        var voiceStyle = Supertonic.LoadVoiceStyle(voiceStylePath);

        // Long text that will be automatically chunked
        string longText = @"Once upon a time, in a small village nestled between rolling hills,
there lived a young artist named Clara. Every morning, she would wake up before dawn
to capture the first light of day. The golden rays streaming through her window inspired
countless paintings. Her work was known throughout the region for its vibrant colors and
emotional depth. People from far and wide came to see her gallery, and many said her
paintings could tell stories that words never could.

One day, a mysterious traveler arrived in the village. He carried an ancient book filled
with tales of faraway lands and magical creatures. Clara was fascinated by his stories
and began to paint scenes from his adventures. These new paintings were unlike anything
she had created before, blending the real world with fantastical elements.";

        var options = new SupertonicGenerationOptions
        {
            TotalSteps = 5,
            Speed = 1.05f,
            SilenceDuration = 0.4f,  // Slightly longer pause between chunks
            MaxChunkLength = 300
        };

        Console.WriteLine("Generating speech for long text...\n");

        var audioSamples = supertonic.Generate(longText, options with { VoiceStyle = voiceStyle }).Samples.ToArray();

        string outputPath = "supertonic_long_text.wav";
        AudioFile.WriteWav(outputPath, audioSamples, supertonic.SampleRate);
        Console.WriteLine($"\nAudio saved to: {outputPath}");
        Console.WriteLine($"Total duration: {audioSamples.Length / (float)supertonic.SampleRate:F2}s\n");
    }

    /// <summary>
    /// Example demonstrating batch processing with multiple voice styles.
    /// </summary>
    public static async Task RunBatchProcessingExampleAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Supertonic Batch Processing Example ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.Supertonic.ModelDirectory;

        // Multiple voice styles for batch processing
        var voiceStylePaths = new List<string>
        {
            ExampleSettings.Current.Supertonic.MaleVoiceStylePath,
            ExampleSettings.Current.Supertonic.FemaleVoiceStylePath
        };

        var texts = new List<string>
        {
            "The sun sets behind the mountains, painting the sky in shades of pink and orange.",
            "The weather is beautiful and sunny outside. A gentle breeze makes the air feel fresh."
        };

        using var supertonic = new Supertonic(modelPath, runtimeOptions: OnnxRuntimeOptions.Cpu);

        // Load multiple voice styles for batch processing
        var voiceStyle = Supertonic.LoadVoiceStyles(voiceStylePaths);

        Console.WriteLine($"Processing batch of {texts.Count} texts...\n");

        var options = new SupertonicGenerationOptions
        {
            VoiceStyle = voiceStyle,
            TotalSteps = 5,
            Speed = 1.05f
        };

        // Generate batch: item i uses style i
        var segments = supertonic.GenerateBatch(texts, options);

        // Save each segment
        for (int i = 0; i < segments.Length; i++)
        {
            string filename = $"supertonic_batch_{i + 1}.wav";
            AudioFile.WriteWav(filename, segments[i].Samples.ToArray(), supertonic.SampleRate);
            Console.WriteLine($"Saved: {filename} ({segments[i].Duration.TotalSeconds:F2}s)");
        }

        Console.WriteLine("\nBatch processing complete!\n");
    }

    /// <summary>
    /// Example demonstrating async generation.
    /// </summary>
    public static async Task RunAsyncExampleAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Supertonic Async Example ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.Supertonic.ModelDirectory;
        string voiceStylePath = ExampleSettings.Current.Supertonic.MaleVoiceStylePath;

        using var supertonic = new Supertonic(modelPath, runtimeOptions: OnnxRuntimeOptions.Cpu);
        var voiceStyle = Supertonic.LoadVoiceStyle(voiceStylePath);

        string text = "This speech is being generated asynchronously, which keeps the UI responsive.";

        Console.WriteLine("Starting async generation...");

        using var cts = new CancellationTokenSource();

        // Can be cancelled if needed
        var audioTask = Task.Run(
            () => supertonic.Generate(text, new SupertonicGenerationOptions { VoiceStyle = voiceStyle }, cts.Token).ToArray(),
            cts.Token);

        // Do other work while generating...
        Console.WriteLine("Doing other work while generating...");

        var audioSamples = await audioTask;

        string outputPath = "supertonic_async.wav";
        AudioFile.WriteWav(outputPath, audioSamples, supertonic.SampleRate);
        Console.WriteLine($"Audio saved to: {outputPath}\n");
    }

    /// <summary>
    /// Example demonstrating speed variations.
    /// </summary>
    public static async Task RunSpeedVariationExampleAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Supertonic Speed Variation Example ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.Supertonic.ModelDirectory;
        string voiceStylePath = ExampleSettings.Current.Supertonic.MaleVoiceStylePath;

        using var supertonic = new Supertonic(modelPath, runtimeOptions: OnnxRuntimeOptions.Cpu);
        var voiceStyle = Supertonic.LoadVoiceStyle(voiceStylePath);

        string text = "Testing different speech speeds. This sentence will be generated at various rates.";

        float[] speeds = { 0.9f, 1.0f, 1.05f, 1.15f, 1.3f };

        foreach (var speed in speeds)
        {
            var options = new SupertonicGenerationOptions
            {
                TotalSteps = 5,
                Speed = speed
            };

            Console.WriteLine($"Generating at speed {speed:F2}...");

            var audioSamples = supertonic.Generate(text, options with { VoiceStyle = voiceStyle }).Samples.ToArray();

            string outputPath = $"supertonic_speed_{speed:F2}.wav".Replace(".", "_");
            outputPath = outputPath.Replace("_wav", ".wav");
            AudioFile.WriteWav(outputPath, audioSamples, supertonic.SampleRate);

            Console.WriteLine($"  Saved: {outputPath} ({audioSamples.Length / (float)supertonic.SampleRate:F2}s)");
        }

        Console.WriteLine("\nSpeed variation examples complete!\n");
    }

    /// <summary>
    /// Helper method to save audio using NAudio (for compatibility with other examples).
    /// </summary>
    private static void SaveWav(string path, float[] samples, int sampleRate)
    {
        using var writer = new WaveFileWriter(path, new WaveFormat(sampleRate, 16, 1));

        // Convert float samples to 16-bit PCM
        var buffer = new byte[samples.Length * 2];
        for (int i = 0; i < samples.Length; i++)
        {
            float clamped = Math.Max(-1.0f, Math.Min(1.0f, samples[i]));
            short sample = (short)(clamped * 32767);
            buffer[i * 2] = (byte)(sample & 0xFF);
            buffer[i * 2 + 1] = (byte)((sample >> 8) & 0xFF);
        }

        writer.Write(buffer, 0, buffer.Length);
    }

    /// <summary>
    /// Run all examples.
    /// </summary>
    public static async Task RunAll(string? modelDirectory = null)
    {
        try
        {
            await RunBasicGenerationAsync(modelDirectory);
            await RunConvenienceOverloadAsync(modelDirectory);
            await RunCustomOptionsExampleAsync(modelDirectory);
            await RunLongTextExampleAsync(modelDirectory);
            await RunBatchProcessingExampleAsync(modelDirectory);
            await RunAsyncExampleAsync(modelDirectory);
            await RunSpeedVariationExampleAsync(modelDirectory);

            Console.WriteLine("\n=== All Supertonic examples completed! ===");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\nError: {ex.Message}");
            Console.WriteLine($"Stack trace: {ex.StackTrace}");
        }
    }
}