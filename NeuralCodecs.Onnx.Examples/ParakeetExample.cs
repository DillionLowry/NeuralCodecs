using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models.Parakeet;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example usage of the Parakeet CTC automatic speech recognition model.
/// </summary>
public static class ParakeetExample
{
    /// <summary>
    /// Legacy method for backward compatibility.
    /// </summary>
    [Obsolete("Use BasicTranscriptionExampleAsync instead")]
    public static async Task BasicTranscriptionExample()
    {
        await BasicTranscriptionExampleAsync();
    }

    /// <summary>
    /// Demonstrates basic speech-to-text transcription using Parakeet CTC.
    /// </summary>
    public static async Task BasicTranscriptionExampleAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Parakeet CTC Basic Transcription Example ===\n");

        // Configure the model (adjust path to your ONNX model)
        var config = ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B_ONNX; // Use actual ONNX model config
        var options = ParakeetConfig.InferenceOptions.Default;

        var modelPath = modelDirectory ?? ExampleSettings.Current.Parakeet.ModelPath;

        // Initialize the model
        using var parakeet = new ParakeetCTC(modelPath, config, options, runtimeOptions: OnnxRuntimeOptions.Cuda());

        Console.WriteLine(parakeet.GetModelInfo());
        Console.WriteLine();

        // Example 1: Transcribe from audio file
        var audioFilePath = ExampleSettings.Current.Parakeet.SampleAudioPath;

        if (File.Exists(audioFilePath))
        {
            Console.WriteLine($"Transcribing audio file: {audioFilePath}");
            var transcription = parakeet.TranscribeFile(audioFilePath);
            Console.WriteLine($"Transcription: \"{transcription}\"");
        }
        else
        {
            throw new FileNotFoundException("Audio file not found.", audioFilePath);
        }

        Console.WriteLine("\n=== Basic Transcription Complete ===\n");
    }

    /// <summary>
    /// Demonstrates batch transcription of multiple audio files.
    /// </summary>
    public static async Task BatchTranscriptionExampleAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Parakeet CTC Batch Transcription Example ===\n");

        var config = ParakeetConfig.ModelConfigs.Parakeet_CTC_1_1B; // Use larger model for better accuracy
        var options = ParakeetConfig.InferenceOptions.HighAccuracy; // Use high-accuracy settings

        var modelPath = modelDirectory ?? ExampleSettings.Current.Parakeet.LargeModelPath;

        using var parakeet = new ParakeetCTC(modelPath, config, options, runtimeOptions: OnnxRuntimeOptions.Cuda());

        // List of audio files to transcribe
        var audioFiles = ExampleSettings.Current.Parakeet.BatchAudioPaths.ToArray();

        Console.WriteLine($"Batch transcribing {audioFiles.Length} audio files...");

        var transcriptions = parakeet.TranscribeFiles(audioFiles);

        Console.WriteLine("\nTranscription Results:");
        for (int i = 0; i < audioFiles.Length; i++)
        {
            Console.WriteLine($"File: {Path.GetFileName(audioFiles[i])}");
            Console.WriteLine($"Transcription: \"{transcriptions[i]}\"");
            Console.WriteLine();
        }

        Console.WriteLine("=== Batch Transcription Complete ===\n");
    }

    /// <summary>
    /// Demonstrates different quality/speed trade-offs.
    /// </summary>
    public static async Task QualityComparisonExample()
    {
        Console.WriteLine("=== Parakeet CTC Quality Comparison Example ===\n");

        var config = ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B;
        var modelPath = ExampleSettings.Current.Parakeet.ModelPath;
        var audioFile = ExampleSettings.Current.Parakeet.TestSampleAudioPath;

        if (!File.Exists(audioFile))
        {
            Console.WriteLine($"Test audio file not found: {audioFile}");
            return;
        }

        Console.WriteLine($"Comparing different inference settings on: {Path.GetFileName(audioFile)}\n");

        // Fast transcription (greedy decoding)
        Console.WriteLine("1. Fast Transcription (Greedy Decoding):");
        using (var parakeetFast = new ParakeetCTC(modelPath, config, ParakeetConfig.InferenceOptions.Fast, runtimeOptions: OnnxRuntimeOptions.Cuda()))
        {
            var startTime = DateTime.UtcNow;
            var transcription = parakeetFast.TranscribeFile(audioFile);
            var elapsed = DateTime.UtcNow - startTime;

            Console.WriteLine($"   Transcription: \"{transcription}\"");
            Console.WriteLine($"   Time taken: {elapsed.TotalMilliseconds:F0}ms");
        }

        Console.WriteLine();

        // High accuracy transcription (beam search)
        Console.WriteLine("2. High Accuracy Transcription (Beam Search):");
        using (var parakeetAccurate = new ParakeetCTC(modelPath, config, ParakeetConfig.InferenceOptions.HighAccuracy, runtimeOptions: OnnxRuntimeOptions.Cuda()))
        {
            var startTime = DateTime.UtcNow;
            var transcription = parakeetAccurate.TranscribeFile(audioFile);
            var elapsed = DateTime.UtcNow - startTime;

            Console.WriteLine($"   Transcription: \"{transcription}\"");
            Console.WriteLine($"   Time taken: {elapsed.TotalMilliseconds:F0}ms");
        }

        Console.WriteLine("\n=== Quality Comparison Complete ===\n");
    }

    /// <summary>
    /// Demonstrates raw audio data transcription.
    /// </summary>
    public static async Task RawAudioExample()
    {
        Console.WriteLine("=== Parakeet CTC Raw Audio Example ===\n");

        var config = ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B;
        var options = ParakeetConfig.InferenceOptions.Default;
        var modelPath = ExampleSettings.Current.Parakeet.ModelPath;

        using var parakeet = new ParakeetCTC(modelPath, config, options, runtimeOptions: OnnxRuntimeOptions.Cuda());

        // Generate synthetic audio data (sine wave at 440Hz for demonstration)
        var sampleRate = 16000;
        var durationSeconds = 2.0f;
        var frequency = 440.0f; // A4 note

        var audioData = GenerateSineWave(frequency, durationSeconds, sampleRate);

        Console.WriteLine($"Generated {audioData.Length} audio samples ({durationSeconds}s at {sampleRate}Hz)");

        // Validate audio input
        if (ParakeetCTC.ValidateAudioInput(audioData, sampleRate, out var errorMessage))
        {
            Console.WriteLine("Audio validation passed");

            var transcription = parakeet.Transcribe(audioData, sampleRate);
            Console.WriteLine($"Transcription: \"{transcription}\"");
            Console.WriteLine("(Note: Sine wave audio won't produce meaningful text transcription)");
        }
        else
        {
            Console.WriteLine($"Audio validation failed: {errorMessage}");
        }

        Console.WriteLine("\n=== Raw Audio Example Complete ===\n");
    }

    /// <summary>
    /// Demonstrates error handling and edge cases.
    /// </summary>
    public static async Task ErrorHandlingExample()
    {
        Console.WriteLine("=== Parakeet CTC Error Handling Example ===\n");

        var config = ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B;
        var modelPath = ExampleSettings.Current.Parakeet.ModelPath;

        try
        {
            using var parakeet = new ParakeetCTC(modelPath, config, runtimeOptions: OnnxRuntimeOptions.Cuda());

            // Test 1: Empty audio
            Console.WriteLine("1. Testing empty audio array:");
            try
            {
                var result = parakeet.Transcribe(Array.Empty<float>(), 16000);
                Console.WriteLine($"   Result: \"{result}\"");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"   Expected error: {ex.Message}");
            }

            // Test 2: Wrong sample rate
            Console.WriteLine("\n2. Testing wrong sample rate:");
            try
            {
                var audioData = new float[8000]; // 0.5 seconds at 16kHz
                var result = parakeet.Transcribe(audioData, 44100); // Wrong sample rate
                Console.WriteLine($"   Result: \"{result}\"");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"   Expected error: {ex.Message}");
            }

            // Test 3: Audio too short
            Console.WriteLine("\n3. Testing audio validation:");
            var shortAudio = new float[800]; // 0.05 seconds - too short
            if (!ParakeetCTC.ValidateAudioInput(shortAudio, 16000, out var error))
            {
                Console.WriteLine($"   Validation failed as expected: {error}");
            }

            // Test 4: Non-existent file
            Console.WriteLine("\n4. Testing non-existent file:");
            try
            {
                var result = parakeet.TranscribeFile("non_existent_file.wav");
                Console.WriteLine($"   Result: \"{result}\"");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"   Expected error: {ex.Message}");
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Model initialization error: {ex.Message}");
            Console.WriteLine("Make sure the model path is correct and the ONNX Runtime is properly installed.");
        }

        Console.WriteLine("\n=== Error Handling Example Complete ===\n");
    }

    /// <summary>
    /// Demonstrates configuration options and their effects.
    /// </summary>
    public static async Task ConfigurationExample()
    {
        Console.WriteLine("=== Parakeet CTC Configuration Example ===\n");

        // Show different model configurations
        Console.WriteLine("Available Model Configurations:");

        Console.WriteLine("\n1. Parakeet CTC 0.6B:");
        var config06B = ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B;
        PrintModelConfig(config06B);

        Console.WriteLine("\n2. Parakeet CTC 1.1B:");
        var config11B = ParakeetConfig.ModelConfigs.Parakeet_CTC_1_1B;
        PrintModelConfig(config11B);

        // Show different inference options
        Console.WriteLine("\nAvailable Inference Options:");

        Console.WriteLine("\n1. Default Options:");
        PrintInferenceOptions(ParakeetConfig.InferenceOptions.Default);

        Console.WriteLine("\n2. Fast Options:");
        PrintInferenceOptions(ParakeetConfig.InferenceOptions.Fast);

        Console.WriteLine("\n3. High Accuracy Options:");
        PrintInferenceOptions(ParakeetConfig.InferenceOptions.HighAccuracy);

        Console.WriteLine("\n=== Configuration Example Complete ===\n");
    }

    /// <summary>
    /// Run all examples sequentially.
    /// </summary>
    public static async Task RunAllExamples()
    {
        Console.WriteLine("Running all Parakeet CTC examples...\n");

        await BasicTranscriptionExampleAsync();
        await BatchTranscriptionExampleAsync();
        //await QualityComparisonExample();
        //await RawAudioExample();
        //await ErrorHandlingExample();
        //await ConfigurationExample();

        Console.WriteLine("All examples completed!");
    }

    #region Helper Methods

    /// <summary>
    /// Generates a sine wave for testing purposes.
    /// </summary>
    private static float[] GenerateSineWave(float frequency, float durationSeconds, int sampleRate)
    {
        var numSamples = (int)(durationSeconds * sampleRate);
        var audioData = new float[numSamples];

        for (int i = 0; i < numSamples; i++)
        {
            var time = i / (float)sampleRate;
            audioData[i] = (float)Math.Sin(2 * Math.PI * frequency * time) * 0.5f;
        }

        return audioData;
    }

    /// <summary>
    /// Prints model configuration details.
    /// </summary>
    private static void PrintModelConfig(ParakeetConfig config)
    {
        Console.WriteLine($"   Architecture: {config.Architecture}");
        Console.WriteLine($"   Sample Rate: {config.SampleRate}Hz");
        Console.WriteLine($"   Version: {config.Version}");

        if (config.Metadata.Any())
        {
            Console.WriteLine("   Metadata:");
            foreach (var kvp in config.Metadata)
            {
                Console.WriteLine($"     {kvp.Key}: {kvp.Value}");
            }
        }
    }

    /// <summary>
    /// Prints inference options details.
    /// </summary>
    private static void PrintInferenceOptions(ParakeetConfig.InferenceOptions options)
    {
        Console.WriteLine($"   Batch Size: {options.BatchSize}");
        Console.WriteLine($"   Decoding Strategy: {options.Decoding.Strategy}");
        Console.WriteLine($"   Beam Width: {options.Decoding.BeamWidth}");
        Console.WriteLine($"   Return Timestamps: {options.ReturnTimestamps}");
        Console.WriteLine($"   Return Confidence: {options.ReturnConfidenceScores}");
        Console.WriteLine($"   Language: {options.Language}");
    }

    #endregion Helper Methods
}