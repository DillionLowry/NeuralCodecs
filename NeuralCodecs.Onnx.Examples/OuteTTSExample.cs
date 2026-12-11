using NAudio.Wave;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example demonstrating OuteTTS text-to-speech with and without speaker profiles.
/// </summary>
public static class OuteTtsExample
{
    public static async Task RunBasicGenerationAsync(
        string? modelDirectory = null,
        string text = "Hello, this is a test of the OuteTTS text to speech system.")
    {
        Console.WriteLine("=== OuteTTS Basic Generation Example ===\n");

        // Paths to models
        string modelPath = modelDirectory ?? ExampleSettings.Current.OuteTts.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTts.DacDecoderPath;

        Console.WriteLine("Loading OuteTTS model...");
        using var outeTTS = new OuteTts(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());
        Console.WriteLine("Model loaded successfully!\n");

        // Generate speech without a speaker profile (default voice)
        Console.WriteLine($"Generating speech for: \"{text}\"\n");

        var audioSamples = outeTTS.Generate(text).Samples.ToArray();

        // Save the output
        string outputPath = $"outetts_basic_{Guid.NewGuid()}.wav";
        SaveWav(outputPath, audioSamples, 24000);
        Console.WriteLine($"Audio saved to: {outputPath}");
    }

    public static async Task RunSpeakerCloningAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== OuteTTS Speaker Cloning Example ===\n");

        // Paths to models
        string modelPath = modelDirectory ?? ExampleSettings.Current.OuteTts.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTts.DacDecoderPath;

        Console.WriteLine("Loading OuteTTS model...");
        using var outeTTS = new OuteTts(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());
        Console.WriteLine("Model loaded successfully!\n");

        // Load a default speaker profile
        Console.WriteLine("Loading default speaker profile: en-female-1-neutral");
        var speaker = OuteTtsSpeakerProfile.Default;
        Console.WriteLine($"Speaker profile loaded:");
        Console.WriteLine($"  - Original text: \"{speaker.Text}\"");
        Console.WriteLine($"  - Duration: {speaker.GetTotalDuration():F2}s");
        Console.WriteLine($"  - Words: {speaker.Words.Count}");
        Console.WriteLine($"  - Global features: Energy={speaker.GlobalFeatures.Energy}, " +
                         $"Centroid={speaker.GlobalFeatures.SpectralCentroid}, " +
                         $"Pitch={speaker.GlobalFeatures.Pitch}\n");

        // Generate speech with the speaker profile
        string text = "I am speaking with the voice characteristics of the reference audio.";
        Console.WriteLine($"Generating speech with speaker profile for: \"{text}\"\n");

        var audioSamples = outeTTS.Generate(text, new OuteTtsGenerationOptions { Speaker = speaker }).Samples.ToArray();

        // Save the output
        string outputPath = "outetts_cloned.wav";
        SaveWav(outputPath, audioSamples, 24000);
        Console.WriteLine($"Audio saved to: {outputPath}");
    }

    public static async Task RunCustomSpeakerAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== OuteTTS Custom Speaker Example ===\n");

        // Paths to models
        string modelPath = modelDirectory ?? ExampleSettings.Current.OuteTts.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTts.DacDecoderPath;
        string customSpeakerPath = ExampleSettings.Current.OuteTts.SpeakerPath;

        // The public model repo has no speaker file. Without one, write the built-in profile to disk so the
        // example can show loading a saved profile.
        if (string.IsNullOrEmpty(customSpeakerPath) || !File.Exists(customSpeakerPath))
        {
            customSpeakerPath = Path.Combine(Path.GetTempPath(), "outetts-default-speaker.json");
            await OuteTtsSpeakerProfile.Default.SaveToFileAsync(customSpeakerPath);
            Console.WriteLine($"No speaker file at OuteTts:SpeakerPath, saved the built-in profile to {customSpeakerPath}");
        }

        Console.WriteLine("Loading OuteTTS model...");
        using var outeTTS = new OuteTts(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());
        Console.WriteLine("Model loaded successfully!\n");

        // Load a custom speaker profile
        Console.WriteLine($"Loading custom speaker profile from: {customSpeakerPath}");
        var speaker = await OuteTtsSpeakerProfile.LoadFromFileAsync(customSpeakerPath);
        Console.WriteLine($"Custom speaker profile loaded:");
        Console.WriteLine($"  - Interface version: {speaker.InterfaceVersion}");
        Console.WriteLine($"  - Duration: {speaker.GetTotalDuration():F2}s");
        Console.WriteLine($"  - Words: {speaker.Words.Count}\n");

        var texts = new List<string>()
            {
            "Hello, this is a test of the OuteTTS text to speech system. \"I am speaking with the voice characteristics of the reference audio.\"",
            "OuteTTS supports multiple languages and voice cloning with just 10 seconds of reference audio.",
            "Finally, this is the last sentence in the example."
        };

        // Generate speech with the custom speaker
        for (int i = 0; i < texts.Count; i++)
        {
            var text = texts[i];
            Console.WriteLine($"Generating speech: \"{text}\"\n");

            var audioSamples = outeTTS.Generate(text, new OuteTtsGenerationOptions { Speaker = speaker }).Samples.ToArray();

            // Save the output
            string outputPath = $"outetts_custom_{Guid.NewGuid()}.wav";
            SaveWav(outputPath, audioSamples, 24000);
            Console.WriteLine($"Audio saved to: {outputPath}");
        }
    }

    public static async Task RunPromptFormattingTestAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== OuteTTS Prompt Formatting Test ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.OuteTts.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTts.DacDecoderPath;

        using var outeTTS = new OuteTts(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        // Test 1: Basic prompt without speaker
        Console.WriteLine("Test 1: Basic prompt (no speaker)");
        string text1 = "Hello, world!";
        string prompt1 = outeTTS.FormatPrompt(text1);
        Console.WriteLine($"Input: \"{text1}\"");
        Console.WriteLine($"Prompt:\n{prompt1}\n");

        // Test 2: Prompt with speaker profile
        Console.WriteLine("Test 2: Prompt with speaker profile");
        var speaker = OuteTtsSpeakerProfile.Default;
        string text2 = "This uses speaker cloning.";
        string prompt2 = outeTTS.FormatPrompt(text2, speaker: speaker);
        Console.WriteLine($"Input: \"{text2}\"");
        Console.WriteLine($"Prompt (first 500 chars):\n{prompt2.Substring(0, Math.Min(500, prompt2.Length))}...\n");

        // Test 3: Text normalization. FormatPrompt normalizes whitespace, dashes and quotes before
        // placing the text in the prompt.
        Console.WriteLine("Test 3: Text normalization");
        string text3 = "This  has    extra   spaces...  and weird—dashes and \"quotes\"!";
        string prompt3 = outeTTS.FormatPrompt(text3);
        Console.WriteLine($"Original: \"{text3}\"");
        Console.WriteLine($"Prompt:\n{prompt3}\n");
    }

    private static void SaveWav(string filename, float[] samples, int sampleRate)
    {
        var waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);
        using var writer = new WaveFileWriter(filename, waveFormat);
        writer.WriteSamples(samples, 0, samples.Length);
    }

    /// <summary>
    /// Advanced synthesis with custom options.
    /// </summary>
    public static async Task<float[]> AdvancedSynthesisExample()
    {
        string modelPath = ExampleSettings.Current.OuteTts.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTts.DacDecoderPath;

        using var outetts = new OuteTts(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        // Custom generation options for high quality
        var options = OuteTtsGenerationOptions.HighQuality with { Speaker = OuteTtsSpeakerProfile.Default };

        string text = "OuteTTS supports multiple languages and voice cloning with just 10 seconds of reference audio.";

        var audio = outetts.Generate(text, options).Samples.ToArray();

        Console.WriteLine($"Generated high-quality audio: {audio.Length} samples");

        return audio;
    }

    /// <summary>
    /// Multilingual synthesis example.
    /// </summary>
    public static async Task MultilingualExample()
    {
        string modelPath = ExampleSettings.Current.OuteTts.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTts.DacDecoderPath;

        using var outetts = new OuteTts(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        // Test different languages. OuteTTS 1.0 reads the language from the text, so the keys only label the output.
        var texts = new Dictionary<string, string>
     {
         { OuteTtsLanguages.English, "Hello, this is English speech synthesis." },
         { OuteTtsLanguages.Spanish, "Hola, esto es síntesis de voz en español." },
         { OuteTtsLanguages.French, "Bonjour, ceci est une synthèse vocale en français." },
         { OuteTtsLanguages.German, "Hallo, das ist deutsche Sprachsynthese." }
     };

        foreach (var (language, text) in texts)
        {
            var options = new OuteTtsGenerationOptions
            {
                Temperature = 0.4f // Recommended for OuteTTS
            };

            var audio = outetts.Generate(text, options).Samples.ToArray();
            Console.WriteLine($"{language}: Generated {audio.Length / 24000.0:F2} seconds of audio");
        }
    }

    /// <summary>
    /// Token analysis example.
    /// </summary>
    public static void TokenAnalysisExample()
    {
        string modelPath = ExampleSettings.Current.OuteTts.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTts.DacDecoderPath;

        using var outetts = new OuteTts(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        string text = "Analyzing token generation for OuteTTS.";

        // Generate tokens, then decode them to audio
        var allTokens = outetts.GenerateTokens(text);
        var audio = outetts.DecodeAudioTokens(allTokens.Span);

        Console.WriteLine($"Token Analysis:");
        Console.WriteLine($"  Total tokens: {allTokens.Length}");
        Console.WriteLine($"  Audio length: {audio.Length / (double)outetts.SampleRate:F2} seconds");
    }

    /// <summary>
    /// Configuration examples showing different quality/speed trade-offs.
    /// </summary>
    /// <remarks>Preset values that are not shown are unset and take the model defaults.</remarks>
    public static void ConfigurationExamples(OuteTts outetts)
    {
        Console.WriteLine("OuteTTS Configuration Examples:");
        Console.WriteLine();

        // Default configuration
        var defaultConfig = outetts.DefaultOptions;
        Console.WriteLine("Default Configuration (Balanced):");
        Console.WriteLine($"  Temperature: {defaultConfig.Temperature}");
        Console.WriteLine($"  Repetition Penalty: {defaultConfig.RepetitionPenalty}");
        Console.WriteLine($"  Top-K: {defaultConfig.TopK}");
        Console.WriteLine($"  Top-P: {defaultConfig.TopP}");
        Console.WriteLine($"  Max New Tokens: {defaultConfig.MaxNewTokens}");
        Console.WriteLine();

        // Fast configuration
        var fastConfig = OuteTtsGenerationOptions.Fast;
        Console.WriteLine("Fast Configuration (Speed over Quality):");
        Console.WriteLine($"  Temperature: {fastConfig.Temperature}");
        Console.WriteLine($"  Repetition Penalty: {fastConfig.RepetitionPenalty}");
        Console.WriteLine($"  Max New Tokens: {fastConfig.MaxNewTokens}");
        Console.WriteLine();

        // High quality configuration
        var hqConfig = OuteTtsGenerationOptions.HighQuality;
        Console.WriteLine("High Quality Configuration (Quality over Speed):");
        Console.WriteLine($"  Temperature: {hqConfig.Temperature}");
        Console.WriteLine($"  Repetition Penalty: {hqConfig.RepetitionPenalty}");
        Console.WriteLine($"  Top-P: {hqConfig.TopP}");
        Console.WriteLine($"  Max New Tokens: {hqConfig.MaxNewTokens}");
        Console.WriteLine();

        // Voice cloning configuration
        var vcConfig = OuteTtsGenerationOptions.VoiceCloning;
        Console.WriteLine("Voice Cloning Configuration:");
        Console.WriteLine($"  Temperature: {vcConfig.Temperature}");
        Console.WriteLine($"  Max New Tokens: {vcConfig.MaxNewTokens}");
        Console.WriteLine();

        // Available languages
        Console.WriteLine("Supported Languages:");
        Console.WriteLine($"  High Quality: {string.Join(", ", OuteTtsLanguages.HighQuality)}");
        Console.WriteLine($"  Moderate Quality: {string.Join(", ", OuteTtsLanguages.Moderate)}");
    }
}