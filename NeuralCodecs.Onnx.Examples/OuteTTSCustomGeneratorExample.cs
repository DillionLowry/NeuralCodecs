using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Onnx.Modules.OuteTTS;
using NeuralCodecs.Onnx.Utils;
using System;
using System.IO;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example demonstrating custom generation with OuteTTS using proper sampling.
/// This approach bypasses ONNX Runtime GenAI limitations to implement:
/// - 64-token window repetition penalty (applied once per unique token)
/// - min-p sampling for better quality
/// - Proper temperature and top-k/top-p filtering
/// </summary>
public class OuteTTSCustomGeneratorExample
{
    //public static void RunExample(string modelPath, string dacPath, string text = "Hello, this is a test of the custom generator with proper sampling.", string speakerPath = null)
    //{
    //    Console.WriteLine("=== OuteTTS Custom Generator Example ===\n");

    //    // Initialize session manager
    //    var sessionManager = new OnnxSessionManager();

    //    // Load the model
    //    Console.WriteLine($"Loading OuteTTS model from: {modelPath}");
    //    var session = sessionManager.CreateSession(Path.Combine(modelPath, "onnx/model.onnx"));

    //    // Initialize tokenizer and other components
    //    var tokenizer = new OuteTTSTokenizer(Path.Combine(modelPath, "tokenizer.json"));
    //    var promptFormatter = new PromptFormatter();
    //    //var tokenConverter = new OuteTTSTokenConverter();

    //    // Load DAC decoder for audio generation
    //    var dacDecoder = new Models.DAC(dacPath);

    //    // Prepare input text
    //    //string text = "Hello, this is a test of the custom generator with proper sampling.";
    //    Console.WriteLine($"Input text: {text}");

    //    // Load speaker reference if provided
    //    string speakerJson = null;
    //    if (!string.IsNullOrEmpty(speakerPath) && File.Exists(speakerPath))
    //    {
    //        speakerJson = File.ReadAllText(speakerPath);
    //        Console.WriteLine($"Using speaker reference: {speakerPath}");
    //    }

    //    // Format prompt with speaker if available
    //    if (string.IsNullOrEmpty(speakerJson))
    //    {
    //        speakerJson = "{ \"gender\": \"female\", \"age\": \"30s\", \"accent\": \"US English\" }"; // Example default
    //    }
    //    string formattedPrompt = PromptFormatter.CreatePromptWithSpeaker(text, speakerJson);
    //    Console.WriteLine($"\nFormatted prompt length: {formattedPrompt.Length} characters");

    //    // Tokenize
    //    var tokens = tokenizer.Encode(formattedPrompt);
    //    Console.WriteLine($"Tokenized to {tokens.Length} tokens\n");

    //    // Create custom generator with proper sampling parameters
    //    using var generator = new CustomGenerator(session);

    //    // Generate with OuteTTS v1.0 recommended parameters
    //    Console.WriteLine("Generating tokens with custom generator...");
    //    var generatedTokens = generator.Generate(
    //        promptTokens: tokens,
    //        maxLength: 2048,
    //        temperature: 0.4f,       // Lower temperature for stability
    //        topK: 40,                 // Top-k filtering
    //        topP: 0.9f,               // Nucleus sampling
    //        minP: 0.05f,              // min-p filtering (CRITICAL for quality)
    //        repetitionPenalty: 1.1f,  // Applied to 64-token window, once per unique token
    //        eosTokenId: 133310L       // OuteTTS EOS token
    //    );

    //    Console.WriteLine($"\nGenerated {generatedTokens.Length} total tokens");

    //    // Convert tokens to DAC codes
    //    Console.WriteLine("Converting to DAC codes...");
    //    var dacCodes = OuteTTSTokenConverter.ConvertTokensToDacCodes(generatedTokens);
        
    //    //var numTimesteps = dacCodes.Dimensions[2];
    //    //var duration = numTimesteps / 75.0; // 75Hz frame rate
    //    //Console.WriteLine($"DAC codes shape: [{dacCodes.Dimensions[0]}, {dacCodes.Dimensions[1]}, {dacCodes.Dimensions[2]}]");
    //    //Console.WriteLine($"Expected audio duration: {duration:F2} seconds");

    //    // Decode to audio
    //    Console.WriteLine("\nDecoding to audio...");
    //    var audio = dacDecoder.DecodeAudioWithBinding(dacCodes);
    //    var audioArray = audio.ToArray();
        
    //    var actualDuration = audioArray.Length / 24000.0; // 24kHz sample rate
    //    Console.WriteLine($"Generated audio: {audioArray.Length} samples ({actualDuration:F2} seconds @ 24kHz)");

    //    // Save audio
    //    var outputPath = $"outetts_custom_output_{Guid.NewGuid()}.wav";
    //    Console.WriteLine($"\nSaving audio to: {outputPath}");
    //    SaveWav(outputPath, audioArray, 24000);

    //    Console.WriteLine("\n=== Example Complete ===");
    //}
    public static void RunSimpleExample(string modelPath, string dacPath, string text = "Hello, this is a test of the custom generator with proper sampling.", string speakerPath = @"models\OuteTTS\Llama-OuteTTS-1.0-1B-ONNX\en-female-1-neutral.json")
    {
        Console.WriteLine("=== OuteTTS Custom Generator Example ===\n");

        Console.WriteLine($"Input text: {text}");

        // Load speaker reference if provided
        SpeakerProfile speaker = null;
        if (!string.IsNullOrEmpty(speakerPath) && File.Exists(speakerPath))
        {
            speaker = SpeakerProfile.FromJson(File.ReadAllText(speakerPath));
            Console.WriteLine($"Using speaker reference: {speakerPath}");
        }
        else
        {
            Console.WriteLine("No valid speaker reference provided, using default.");
            speaker = SpeakerProfile.Default;
        }

        using var outeTTS = new OuteTTS(modelPath, dacPath, useGpu: true);
        var options = new OuteTTSConfig.GenerationOptions {
            MaxLength = 7000,
            Temperature = 0.4f,
            TopK = 40,
            TopP = 0.9f,
            MinP = 0.05f,
            RepetitionPenalty = 1.1f,
        };
        var audioSamples = outeTTS.GenerateSpeech(text, options, speaker);

        Console.WriteLine($"\nGenerated {audioSamples.Length} total samples");

        var actualDuration = audioSamples.Length / 24000.0; // 24kHz sample rate
        Console.WriteLine($"Generated audio: {audioSamples.Length} samples ({actualDuration:F2} seconds @ 24kHz)");

        // Save audio
        var outputPath = $"outetts_custom_output_{Guid.NewGuid()}.wav";
        Console.WriteLine($"\nSaving audio to: {outputPath}");
        SaveWav(outputPath, audioSamples, 24000);

        Console.WriteLine("\n=== Example Complete ===");
    }
    private static void SaveWav(string path, float[] audio, int sampleRate)
    {
        // Simple WAV file writer
        using var fs = new FileStream(path, FileMode.Create);
        using var writer = new BinaryWriter(fs);

        // WAV header
        writer.Write(new[] { 'R', 'I', 'F', 'F' });
        writer.Write(36 + audio.Length * 2); // File size - 8
        writer.Write(new[] { 'W', 'A', 'V', 'E' });
        
        // fmt chunk
        writer.Write(new[] { 'f', 'm', 't', ' ' });
        writer.Write(16); // fmt chunk size
        writer.Write((short)1); // PCM
        writer.Write((short)1); // Mono
        writer.Write(sampleRate);
        writer.Write(sampleRate * 2); // Byte rate
        writer.Write((short)2); // Block align
        writer.Write((short)16); // Bits per sample
        
        // data chunk
        writer.Write(new[] { 'd', 'a', 't', 'a' });
        writer.Write(audio.Length * 2);
        
        foreach (var sample in audio)
        {
            short s = (short)(Math.Clamp(sample, -1.0f, 1.0f) * 32767);
            writer.Write(s);
        }
    }
}
