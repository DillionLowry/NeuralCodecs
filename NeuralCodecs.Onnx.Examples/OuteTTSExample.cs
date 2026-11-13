using NAudio.Wave;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Onnx.Modules.OuteTTS;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example demonstrating OuteTTS text-to-speech with and without speaker profiles.
/// </summary>
public static class OuteTTSExample
{
    public static async Task RunBasicGenerationAsync(
        string? modelDirectory = null,
        string text = "Hello, this is a test of the OuteTTS text to speech system.")
    {
        Console.WriteLine("=== OuteTTS Basic Generation Example ===\n");

        // Paths to models
        string modelPath = modelDirectory ?? ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = Path.Combine(modelDirectory ?? ExampleSettings.Current.OuteTTS.ModelsRoot, "DAC-speech-v1.0-ONNX", "onnx", "decoder_model.onnx");

        Console.WriteLine("Loading OuteTTS model...");
        using var outeTTS = new OuteTTS(modelPath, dacDecoderPath, useGpu: true);
        Console.WriteLine("Model loaded successfully!\n");

        // Generate speech without a speaker profile (default voice)
        Console.WriteLine($"Generating speech for: \"{text}\"\n");

        var audioSamples = outeTTS.GenerateSpeech(text);

        // Save the output
        string outputPath = $"outetts_basic_{Guid.NewGuid()}.wav";
        SaveWav(outputPath, audioSamples, 24000);
        Console.WriteLine($"Audio saved to: {outputPath}");
    }

    public static async Task RunSpeakerCloningAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== OuteTTS Speaker Cloning Example ===\n");

        // Paths to models
        string modelPath = modelDirectory ?? ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = Path.Combine(modelDirectory ?? ExampleSettings.Current.OuteTTS.ModelsRoot, "DAC-speech-v1.0-ONNX", "onnx", "decoder_model.onnx");

        Console.WriteLine("Loading OuteTTS model...");
        using var outeTTS = new OuteTTS(modelPath, dacDecoderPath, useGpu: true);
        Console.WriteLine("Model loaded successfully!\n");

        // Load a default speaker profile
        Console.WriteLine("Loading default speaker profile: en-female-1-neutral");
        var speaker = SpeakerProfile.Default;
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

        var audioSamples = outeTTS.GenerateSpeech(text, speaker: speaker);

        // Save the output
        string outputPath = "outetts_cloned.wav";
        SaveWav(outputPath, audioSamples, 24000);
        Console.WriteLine($"Audio saved to: {outputPath}");
    }

    public static async Task RunCustomSpeakerAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== OuteTTS Custom Speaker Example ===\n");

        // Paths to models
        string modelPath = modelDirectory ?? ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = Path.Combine(modelDirectory ?? ExampleSettings.Current.OuteTTS.ModelsRoot, "DAC-speech-v1.0-ONNX", "onnx", "decoder_model.onnx");
        string customSpeakerPath = Path.Combine(modelPath, "en-female-1-neutral.json");

        Console.WriteLine("Loading OuteTTS model...");
        using var outeTTS = new OuteTTS(modelPath, dacDecoderPath, useGpu: true);
        Console.WriteLine("Model loaded successfully!\n");

        // Load a custom speaker profile
        Console.WriteLine($"Loading custom speaker profile from: {customSpeakerPath}");
        var speaker = await OuteTTS.LoadSpeakerProfileAsync(customSpeakerPath);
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

            var audioSamples = outeTTS.GenerateSpeech(text, speaker: speaker);

            // Save the output
            string outputPath = $"outetts_custom_{Guid.NewGuid()}.wav";
            SaveWav(outputPath, audioSamples, 24000);
            Console.WriteLine($"Audio saved to: {outputPath}");
        }
    }

    public static async Task RunPromptFormattingTestAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== OuteTTS Prompt Formatting Test ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = Path.Combine(modelDirectory ?? ExampleSettings.Current.OuteTTS.ModelsRoot, "DAC-speech-v1.0-ONNX", "onnx", "decoder_model.onnx");

        using var outeTTS = new OuteTTS(modelPath, dacDecoderPath, useGpu: true);

        // Test 1: Basic prompt without speaker
        Console.WriteLine("Test 1: Basic prompt (no speaker)");
        string text1 = "Hello, world!";
        string prompt1 = outeTTS.FormatPrompt(text1);
        Console.WriteLine($"Input: \"{text1}\"");
        Console.WriteLine($"Prompt:\n{prompt1}\n");

        // Test 2: Prompt with speaker profile
        Console.WriteLine("Test 2: Prompt with speaker profile");
        var speaker = SpeakerProfile.Default;
        string text2 = "This uses speaker cloning.";
        string prompt2 = outeTTS.FormatPrompt(text2, speaker: speaker);
        Console.WriteLine($"Input: \"{text2}\"");
        Console.WriteLine($"Prompt (first 500 chars):\n{prompt2.Substring(0, Math.Min(500, prompt2.Length))}...\n");

        // Test 3: Text normalization
        Console.WriteLine("Test 3: Text normalization");
        string text3 = "This  has    extra   spaces...  and weird—dashes and \"quotes\"!";
        string normalizedText = PromptFormatter.NormalizeText(text3);
        Console.WriteLine($"Original: \"{text3}\"");
        Console.WriteLine($"Normalized: \"{normalizedText}\"\n");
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
        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outetts = new OuteTTS(modelPath, dacDecoderPath, useGpu: true);

        // Custom generation options for high quality
        var options = OuteTTSConfig.GenerationOptions.HighQuality;
        options.Language = OuteTTSConfig.Languages.English;
        options.Speaker = SpeakerProfile.Default;

        string text = "OuteTTS supports multiple languages and voice cloning with just 10 seconds of reference audio.";

        var audio = outetts.GenerateSpeech(text, options);

        Console.WriteLine($"Generated high-quality audio: {audio.Length} samples");

        return audio;
    }

    /// <summary>
    /// Multilingual synthesis example.
    /// </summary>
    public static async Task MultilingualExample()
    {
        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outetts = new OuteTTS(modelPath, dacDecoderPath, useGpu: true);

        // Test different languages
        var texts = new Dictionary<string, string>
     {
         { OuteTTSConfig.Languages.English, "Hello, this is English speech synthesis." },
         { OuteTTSConfig.Languages.Spanish, "Hola, esto es síntesis de voz en español." },
         { OuteTTSConfig.Languages.French, "Bonjour, ceci est une synthèse vocale en français." },
         { OuteTTSConfig.Languages.German, "Hallo, das ist deutsche Sprachsynthese." }
     };

        foreach (var (language, text) in texts)
        {
            var options = new OuteTTSConfig.GenerationOptions
            {
                Language = language,
                Temperature = 0.4f // Recommended for OuteTTS
            };

            var audio = outetts.GenerateSpeech(text, options);
            Console.WriteLine($"{language}: Generated {audio.Length / 24000.0:F2} seconds of audio");
        }
    }

    /// <summary>
    /// Token analysis example.
    /// </summary>
    public static void TokenAnalysisExample()
    {
        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outetts = new OuteTTS(modelPath, dacDecoderPath, useGpu: true);

        string text = "Analyzing token generation for OuteTTS.";

        // Generate tokens and analyze
        var allTokens = outetts.GenerateTokens(text);
        var audioTokens = outetts.ExtractAudioTokens(allTokens);
        var stats = outetts.GetTokenStats(allTokens.Span);

        Console.WriteLine($"Token Analysis:");
        Console.WriteLine($"  Total tokens: {stats.totalTokens}");
        Console.WriteLine($"  Audio tokens: {stats.audioTokens}");
        Console.WriteLine($"  Time steps: {stats.timeSteps}");
        Console.WriteLine($"  Audio length: ~{stats.timeSteps * 0.02:F2} seconds"); // Approximate

        // DAC configuration info
        var (numCodebooks, codebookSize, c1Start, c2Start) = OuteTTS.GetDacInfo();
        Console.WriteLine($"DAC Configuration:");
        Console.WriteLine($"  Codebooks: {numCodebooks}");
        Console.WriteLine($"  Codebook size: {codebookSize}");
        Console.WriteLine($"  C1 token start: {c1Start}");
        Console.WriteLine($"  C2 token start: {c2Start}");

        // Decode some tokens for debugging
        if (allTokens.Length > 0)
        {
            var decoded = outetts.DecodeTokens(allTokens.Span.Slice(0, Math.Min(10, allTokens.Length)));
            Console.WriteLine($"First few decoded tokens: {decoded}");
        }
    }

    /// <summary>
    /// Configuration examples showing different quality/speed trade-offs.
    /// </summary>
    public static void ConfigurationExamples()
    {
        Console.WriteLine("OuteTTS Configuration Examples:");
        Console.WriteLine();

        // Default configuration
        var defaultConfig = OuteTTSConfig.GenerationOptions.Default;
        Console.WriteLine("Default Configuration (Balanced):");
        Console.WriteLine($"  Temperature: {defaultConfig.Temperature}");
        Console.WriteLine($"  Repetition Penalty: {defaultConfig.RepetitionPenalty}");
        Console.WriteLine($"  Top-K: {defaultConfig.TopK}");
        Console.WriteLine($"  Top-P: {defaultConfig.TopP}");
        Console.WriteLine($"  Max Length: {defaultConfig.MaxLength}");
        Console.WriteLine();

        // Fast configuration
        var fastConfig = OuteTTSConfig.GenerationOptions.Fast;
        Console.WriteLine("Fast Configuration (Speed over Quality):");
        Console.WriteLine($"  Temperature: {fastConfig.Temperature}");
        Console.WriteLine($"  Repetition Penalty: {fastConfig.RepetitionPenalty}");
        Console.WriteLine($"  Max Length: {fastConfig.MaxLength}");
        Console.WriteLine();

        // High quality configuration
        var hqConfig = OuteTTSConfig.GenerationOptions.HighQuality;
        Console.WriteLine("High Quality Configuration (Quality over Speed):");
        Console.WriteLine($"  Temperature: {hqConfig.Temperature}");
        Console.WriteLine($"  Repetition Penalty: {hqConfig.RepetitionPenalty}");
        Console.WriteLine($"  Top-P: {hqConfig.TopP}");
        Console.WriteLine($"  Max Length: {hqConfig.MaxLength}");
        Console.WriteLine();

        // Voice cloning configuration
        var vcConfig = OuteTTSConfig.GenerationOptions.VoiceCloning;
        Console.WriteLine("Voice Cloning Configuration:");
        Console.WriteLine($"  Voice Cloning Mode: {vcConfig.VoiceCloningMode}");
        Console.WriteLine($"  Temperature: {vcConfig.Temperature}");
        Console.WriteLine($"  Max Length: {vcConfig.MaxLength}");
        Console.WriteLine();

        // Available languages
        Console.WriteLine("Supported Languages:");
        Console.WriteLine($"  High Quality: {string.Join(", ", OuteTTSConfig.Languages.HighQuality)}");
        Console.WriteLine($"  Moderate Quality: {string.Join(", ", OuteTTSConfig.Languages.Moderate)}");
    }
}