using NAudio.Wave;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example usage of the Chatterbox TTS model, based on the Python implementation. This demonstrates
/// how to use the Chatterbox model for text-to-speech synthesis with voice cloning.
/// </summary>
public static class ChatterboxExample
{
    /// <summary>
    /// Runs a basic Chatterbox TTS inference example.
    /// </summary>
    /// <param name="modelDirectory">
    /// Path to the directory containing Chatterbox model files. If null, uses default path.
    /// </param>
    /// <param name="outputDirectory">Directory to save output files</param>
    /// <returns>Task</returns>
    public static async Task RunBasicInference(
        string? modelDirectory = null,
        string? outputDirectory = null)
    {
        Console.WriteLine("=== Chatterbox TTS Example ===");

        try
        {
            // Use provided directory or fall back to default
            modelDirectory ??= ExampleSettings.Current.Chatterbox.ModelDirectory;
            outputDirectory ??= "output";

            // Ensure output directory exists
            Directory.CreateDirectory(outputDirectory);

            // Initialize the Chatterbox model
            using var chatterbox = new Chatterbox(modelDirectory, runtimeOptions: OnnxRuntimeOptions.Cuda());
            Console.WriteLine("Chatterbox model initialized successfully");

            // Generation options: unset values take the defaults of the loaded variant
            // (chatterbox.DefaultOptions). Exaggeration (Standard models only) sets emotion
            // intensity: 0.5 is neutral, and the reference demo offers 0.25 to 2.
            var options = new ChatterboxGenerationOptions
            {
                TargetVoicePath = ExampleSettings.Current.Chatterbox.DefaultVoicePath,
                Exaggeration = 0.5f,
                Temperature = 0.8f,
                RepetitionPenalty = 1.2f
            };

            // Text to synthesize (from the Python example)
            var text = "Hello, this is a test of the Chatterbox text to speech system.";

            // Generate speech
            Console.WriteLine($"Generating speech for: \"{text}\"");
            var audioSamples = chatterbox.Generate(text, options).Samples.ToArray();

            // Save to a WAV file
            var outputPath = Path.Combine(outputDirectory, "chatterbox_output.wav");

            SaveAudioToWav(audioSamples, outputPath);

            Console.WriteLine($"Audio generated: {audioSamples.Length} samples");
            Console.WriteLine($"Duration: {audioSamples.Length / (double)24000:F2} seconds");
            Console.WriteLine($"Saved to: {outputPath}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error: {ex.Message}");
            throw;
        }
    }

    private static void SaveAudioToWav(float[] audioSamples, string outputPath, int sampleRate = 24000)
    {
        var waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);
        using var writer = new WaveFileWriter(outputPath, waveFormat);
        writer.WriteSamples(audioSamples, 0, audioSamples.Length);
    }

    /// <summary>
    /// Runs voice cloning example with a target voice file.
    /// </summary>
    /// <param name="modelDirectory">
    /// Path to the directory containing Chatterbox model files. If null, uses default path.
    /// </param>
    /// <param name="targetVoicePath">Path to target voice WAV file</param>
    /// <param name="outputDirectory">Directory to save output files</param>
    /// <returns>Task</returns>
    public static async Task RunVoiceCloningAsync(
        string? modelDirectory = null,
        string? targetVoicePath = null,
        string? outputDirectory = null)
    {
        Console.WriteLine("=== Chatterbox Voice Cloning Example ===");

        try
        {
            modelDirectory ??= ExampleSettings.Current.Chatterbox.ModelDirectory;
            targetVoicePath ??= ExampleSettings.Current.Chatterbox.DefaultVoicePath;
            outputDirectory ??= "output";

            Directory.CreateDirectory(outputDirectory);

            using var chatterbox = new Chatterbox(modelDirectory, runtimeOptions: OnnxRuntimeOptions.Cuda());

            // High-quality options for voice cloning
            var options = ChatterboxGenerationOptions.HighQuality with { TargetVoicePath = targetVoicePath };

            var texts = new[]
            {
                "Hello, this is a test of voice cloning with Chatterbox.",
                "The quick brown fox jumps over the lazy dog.",
                "Machine learning models can now clone voices with remarkable accuracy."
            };

            for (int i = 0; i < texts.Length; i++)
            {
                Console.WriteLine($"\nProcessing text {i + 1}: \"{texts[i]}\"");

                var text = texts[i];
                var audio = await Task.Run(() => chatterbox.Generate(text, options).Samples.ToArray());

                var outputPath = Path.Combine(outputDirectory, $"cloned_voice_{i + 1}.wav");
                Console.WriteLine($"Generated {audio.Length} samples for output {i + 1}");

                SaveAudioToWav(audio, outputPath);
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error in voice cloning: {ex.Message}");
            throw;
        }
    }

    /// <summary>
    /// Compares different generation settings.
    /// </summary>
    /// <param name="modelDirectory">
    /// Path to the directory containing Chatterbox model files. If null, uses default path.
    /// </param>
    /// <returns>Task</returns>
    public static async Task CompareGenerationSettingsAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Chatterbox Generation Settings Comparison ===");

        modelDirectory ??= ExampleSettings.Current.Chatterbox.ModelDirectory;

        var text = "This is a test to compare different generation settings.";
        var settingsToTest = new[]
        {
            // Unset values take the defaults of the loaded variant.
            ("Default", new ChatterboxGenerationOptions()),
            ("Fast", ChatterboxGenerationOptions.Fast),
            ("High Quality", ChatterboxGenerationOptions.HighQuality),
            ("Conservative", ChatterboxGenerationOptions.Conservative)
        };

        try
        {
            using var chatterbox = new Chatterbox(modelDirectory, runtimeOptions: OnnxRuntimeOptions.Cuda());

            foreach (var (name, options) in settingsToTest)
            {
                Console.WriteLine($"\nTesting {name} settings:");
                var defaults = chatterbox.DefaultOptions;
                Console.WriteLine($"  Max Tokens: {options.MaxNewTokens ?? defaults.MaxNewTokens}");
                Console.WriteLine($"  Temperature: {options.Temperature ?? defaults.Temperature}");
                Console.WriteLine($"  Exaggeration: {options.Exaggeration ?? defaults.Exaggeration}");

                var startTime = DateTime.Now;
                var audio = chatterbox.Generate(text, options).Samples.ToArray();
                var duration = DateTime.Now - startTime;

                Console.WriteLine($"  Generated {audio.Length} samples in {duration.TotalSeconds:F2}s");
                Console.WriteLine($"  Audio duration: {audio.Length / (double)24000:F2}s");
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error comparing settings: {ex.Message}");
            throw;
        }
    }

    /// <summary>
    /// Main method to run examples.
    /// </summary>
    /// <param name="args">Command line arguments</param>
    /// <returns>Task</returns>
    public static async Task Run(string[] args)
    {
        try
        {
            Console.WriteLine("Chatterbox TTS Examples");
            Console.WriteLine("=======================");

            // Check if model directory exists
            var modelDir = ExampleSettings.Current.Chatterbox.OnnxModelDirectory;
            if (args.Length > 0)
                modelDir = args[0];

            if (!Directory.Exists(modelDir))
            {
                Console.WriteLine($"Model directory not found: {modelDir}");
                Console.WriteLine("Please provide a valid path to the chatterbox-ONNX model directory.");
                return;
            }

            // Run basic inference example
            await RunBasicInference(modelDir);

            // Run generation settings comparison
            await CompareGenerationSettingsAsync(modelDir);

            Console.WriteLine("\n=== Examples completed successfully! ===");

            // Voice cloning needs a target voice file: RunVoiceCloningAsync(modelDir, "path/to/voice.wav").
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Example failed: {ex.Message}");
            Console.WriteLine($"Stack trace: {ex.StackTrace}");
        }
    }
}