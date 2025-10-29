using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Examples;
using NeuralCodecs.Onnx.Models;
using System;
using System.IO;
using System.Threading.Tasks;

namespace NeuralCodecs.Onnx.TestConsole;

/// <summary>
/// Test console program for Parakeet CTC automatic speech recognition.
/// </summary>
public class ParakeetTestProgram
{
    public static async Task Main(string[] args)
    {
        Console.WriteLine("=== Parakeet CTC Test Program ===\n");

        try
        {
            // Check if model path is provided as argument
            if (args.Length > 0 && File.Exists(args[0]))
            {
                await TestWithActualModel(args[0]);
            }
            else
            {
                await RunDemoWithoutModel();
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error: {ex.Message}");
            Console.WriteLine($"Stack trace: {ex.StackTrace}");
        }

        Console.WriteLine("\nPress any key to exit...");
        Console.ReadKey();
    }

    /// <summary>
    /// Tests with an actual ONNX model file.
    /// </summary>
    private static async Task TestWithActualModel(string modelPath)
    {
        Console.WriteLine($"Testing with model: {modelPath}\n");

        var config = ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B_ONNX; // Use actual ONNX model config
        var options = ParakeetConfig.InferenceOptions.Default;

        try
        {
            using var parakeet = new ParakeetCTC(modelPath, config, options, useGpu: true);
            
            Console.WriteLine("Model loaded successfully!");
            Console.WriteLine(parakeet.GetModelInfo());

            // Test with synthetic audio
            await TestSyntheticAudio(parakeet);

            // If audio file is provided as second argument
            if (Directory.GetFiles(".", "*.wav").Length > 0)
            {
                var wavFile = Directory.GetFiles(".", "*.wav")[0];
                Console.WriteLine($"\nFound audio file: {wavFile}");
                await TestRealAudio(parakeet, wavFile);
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Model test failed: {ex.Message}");
        }
    }

    /// <summary>
    /// Runs demonstration without requiring an actual model.
    /// </summary>
    private static async Task RunDemoWithoutModel()
    {
        Console.WriteLine("No model provided. Running configuration and validation demos.\n");

        // Show model configurations
        DemoConfigurations();

        // Show audio validation
        DemoAudioValidation();

        // Show examples (would need actual model to run)
        Console.WriteLine("To run full examples with transcription:");
        Console.WriteLine("1. Download Parakeet CTC ONNX model from HuggingFace");
        Console.WriteLine("2. Run: ParakeetTestProgram.exe <path-to-model.onnx>");
        Console.WriteLine("\nExample URLs:");
        Console.WriteLine("- https://huggingface.co/onnx-community/parakeet-ctc-0.6b-ONNX");
        Console.WriteLine("- https://huggingface.co/nvidia/parakeet-ctc-1.1b");
    }

    /// <summary>
    /// Tests the model with synthetic audio data.
    /// </summary>
    private static async Task TestSyntheticAudio(ParakeetCTC parakeet)
    {
        Console.WriteLine("\n=== Testing with Synthetic Audio ===");

        // Generate test audio (silence)
        var sampleRate = 16000;
        var durationSeconds = 2.0f;
        var audioData = new float[(int)(sampleRate * durationSeconds)];

        // Add some random noise to make it more realistic
        var random = new Random(42);
        for (int i = 0; i < audioData.Length; i++)
        {
            audioData[i] = (float)(random.NextDouble() - 0.5) * 0.01f; // Low-level noise
        }

        Console.WriteLine($"Generated {audioData.Length} samples ({durationSeconds}s)");

        try
        {
            var transcription = parakeet.Transcribe(audioData, sampleRate);
            Console.WriteLine($"Transcription: \"{transcription}\"");
            Console.WriteLine("(Note: Random noise typically produces empty or garbled transcription)");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Transcription error: {ex.Message}");
        }
    }

    /// <summary>
    /// Tests the model with a real audio file.
    /// </summary>
    private static async Task TestRealAudio(ParakeetCTC parakeet, string audioFile)
    {
        Console.WriteLine($"\n=== Testing with Real Audio: {audioFile} ===");

        try
        {
            var transcription = parakeet.TranscribeFile(audioFile);
            Console.WriteLine($"Transcription: \"{transcription}\"");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"File transcription error: {ex.Message}");
        }
    }

    /// <summary>
    /// Demonstrates configuration options.
    /// </summary>
    private static void DemoConfigurations()
    {
        Console.WriteLine("=== Available Configurations ===\n");

        Console.WriteLine("1. Model Configurations:");
        
        var config06B = ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B;
        Console.WriteLine($"   Parakeet CTC 0.6B: {config06B.Architecture}");
       // Console.WriteLine($"   - Parameters: {config06B.Metadata.GetValueOrDefault("parameters", "600M")}");
        Console.WriteLine($"   - Sample Rate: {config06B.SampleRate}Hz");

        var config11B = ParakeetConfig.ModelConfigs.Parakeet_CTC_1_1B; 
        Console.WriteLine($"   Parakeet CTC 1.1B: {config11B.Architecture}");
        //Console.WriteLine($"   - Parameters: {config11B.Metadata.GetValueOrDefault("parameters", "1100M")}");
        Console.WriteLine($"   - Sample Rate: {config11B.SampleRate}Hz");

        Console.WriteLine("\n2. Inference Options:");
        
        var defaultOpts = ParakeetConfig.InferenceOptions.Default;
        Console.WriteLine($"   Default: {defaultOpts.Decoding.Strategy} decoding, batch size {defaultOpts.BatchSize}");
        
        var fastOpts = ParakeetConfig.InferenceOptions.Fast;
        Console.WriteLine($"   Fast: {fastOpts.Decoding.Strategy} decoding, beam width {fastOpts.Decoding.BeamWidth}");
        
        var accurateOpts = ParakeetConfig.InferenceOptions.HighAccuracy;
        Console.WriteLine($"   High Accuracy: {accurateOpts.Decoding.Strategy} decoding, beam width {accurateOpts.Decoding.BeamWidth}");

        Console.WriteLine();
    }

    /// <summary>
    /// Demonstrates audio validation functionality.
    /// </summary>
    private static void DemoAudioValidation()
    {
        Console.WriteLine("=== Audio Validation Demo ===\n");

        // Test valid audio
        var validAudio = new float[16000 * 2]; // 2 seconds at 16kHz
        if (ParakeetCTC.ValidateAudioInput(validAudio, 16000, out var validError))
        {
            Console.WriteLine("✓ Valid audio: 2 seconds, 16kHz - Passed");
        }
        else
        {
            Console.WriteLine($"✗ Valid audio check failed: {validError}");
        }

        // Test invalid sample rate
        if (!ParakeetCTC.ValidateAudioInput(validAudio, 44100, out var sampleRateError))
        {
            Console.WriteLine($"✓ Invalid sample rate detected: {sampleRateError}");
        }

        // Test audio too short
        var shortAudio = new float[800]; // 0.05 seconds
        if (!ParakeetCTC.ValidateAudioInput(shortAudio, 16000, out var shortError))
        {
            Console.WriteLine($"✓ Short audio detected: {shortError}");
        }

        // Test empty audio
        var emptyAudio = Array.Empty<float>();
        if (!ParakeetCTC.ValidateAudioInput(emptyAudio, 16000, out var emptyError))
        {
            Console.WriteLine($"✓ Empty audio detected: {emptyError}");
        }

        Console.WriteLine();
    }
}