using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Onnx.Modules.OuteTTS;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Debug tool to verify the exact prompt format for speaker profiles.
/// </summary>
public static class OuteTTSPromptDebug
{
    public static async Task ComparePromptFormatsAsync()
    {
        Console.WriteLine("=== OuteTTS Prompt Format Debug ===\n");

        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outeTTS = new OuteTTS(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        // Load speaker
        var speaker = SpeakerProfile.Default;

        Console.WriteLine($"Speaker profile loaded:");
        Console.WriteLine($"  Text: {speaker.Text}");
        Console.WriteLine($"  Words: {speaker.Words.Count}");
        Console.WriteLine($"  First word: '{speaker.Words[0].Word}'");
        Console.WriteLine($"  First word duration: {speaker.Words[0].Duration}");
        Console.WriteLine($"  First word features: E={speaker.Words[0].Features.Energy}, SC={speaker.Words[0].Features.SpectralCentroid}, P={speaker.Words[0].Features.Pitch}");
        Console.WriteLine($"  First word c1[0]: {speaker.Words[0].C1[0]}");
        Console.WriteLine($"  First word c2[0]: {speaker.Words[0].C2[0]}");
        Console.WriteLine();

        // Test prompt with speaker
        string inputText = "Hello world";
        string prompt = outeTTS.FormatPrompt(inputText, speaker: speaker);

        Console.WriteLine($"Input text: '{inputText}'");
        Console.WriteLine($"Prompt length: {prompt.Length} characters");
        Console.WriteLine();

        Console.WriteLine("=== FIRST 800 CHARACTERS ===");
        Console.WriteLine(prompt.Substring(0, Math.Min(800, prompt.Length)));
        Console.WriteLine();

        Console.WriteLine("=== LAST 500 CHARACTERS ===");
        Console.WriteLine(prompt.Substring(Math.Max(0, prompt.Length - 500)));
        Console.WriteLine();

        // Check specific formatting
        Console.WriteLine("=== FORMAT CHECKS ===");
        Console.WriteLine($"Contains <|im_start|>: {prompt.Contains("<|im_start|>")}");
        Console.WriteLine($"Contains <|text_start|>: {prompt.Contains("<|text_start|>")}");
        Console.WriteLine($"Contains <|text_end|>: {prompt.Contains("<|text_end|>")}");
        Console.WriteLine($"Contains <|audio_start|>: {prompt.Contains("<|audio_start|>")}");
        Console.WriteLine($"Contains <|word_start|>: {prompt.Contains("<|word_start|>")}");
        Console.WriteLine($"Contains <|word_end|>: {prompt.Contains("<|word_end|>")}");
        Console.WriteLine($"Contains <|features|>: {prompt.Contains("<|features|>")}");
        Console.WriteLine($"Contains <|t_: {prompt.Contains("<|t_")}");
        Console.WriteLine($"Contains <|time_: {prompt.Contains("<|time_")} (should be FALSE)");
        Console.WriteLine($"Contains <|energy_: {prompt.Contains("<|energy_")}");
        Console.WriteLine($"Contains <|spectral_centroid_: {prompt.Contains("<|spectral_centroid_")}");
        Console.WriteLine($"Contains <|pitch_: {prompt.Contains("<|pitch_")}");
        Console.WriteLine($"Contains <|code|>: {prompt.Contains("<|code|>")}");
        Console.WriteLine($"Contains <|c1_: {prompt.Contains("<|c1_")}");
        Console.WriteLine($"Contains <|c2_: {prompt.Contains("<|c2_")}");
        Console.WriteLine($"Contains <|global_features_start|>: {prompt.Contains("<|global_features_start|>")} (should be FALSE for completion)");
        Console.WriteLine();

        // Expected Python format for first word
        var w = speaker.Words[0];
        string expectedWord = $"<|word_start|>{w.Word}<|features|><|t_{w.Duration:0.00}|>" +
                             $"<|energy_{w.Features.Energy}|><|spectral_centroid_{w.Features.SpectralCentroid}|>" +
                             $"<|pitch_{w.Features.Pitch}|><|code|><|c1_{w.C1[0]}|><|c2_{w.C2[0]}|>";

        Console.WriteLine("=== EXPECTED FORMAT FOR FIRST WORD (first c1/c2 only) ===");
        Console.WriteLine(expectedWord);
        Console.WriteLine();

        // Check if format exists in prompt
        bool hasCorrectFormat = prompt.Contains($"<|t_{w.Duration:0.00}|>");
        Console.WriteLine($"Prompt contains correct time format: {hasCorrectFormat}");

        Console.WriteLine("\n=== SEARCHING FOR FIRST WORD IN PROMPT ===");
        int wordStartIdx = prompt.IndexOf($"<|word_start|>{w.Word}");
        if (wordStartIdx >= 0)
        {
            int wordEndIdx = prompt.IndexOf("<|word_end|>", wordStartIdx);
            if (wordEndIdx >= 0)
            {
                string actualWord = prompt.Substring(wordStartIdx, wordEndIdx - wordStartIdx + "<|word_end|>".Length);
                Console.WriteLine("Actual formatted word:");
                Console.WriteLine(actualWord.Substring(0, Math.Min(300, actualWord.Length)));
            }
        }
    }

    public static async Task TestWithoutSpeakerAsync()
    {
        Console.WriteLine("\n=== Testing WITHOUT Speaker ===\n");

        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outeTTS = new OuteTTS(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        string inputText = "Hello world";
        string prompt = outeTTS.FormatPrompt(inputText);

        Console.WriteLine($"Input text: '{inputText}'");
        Console.WriteLine($"Prompt length: {prompt.Length} characters");
        Console.WriteLine("\nPrompt:");
        Console.WriteLine(prompt);
    }
}