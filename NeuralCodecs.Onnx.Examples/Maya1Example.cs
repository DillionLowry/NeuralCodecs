using NAudio.Wave;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example demonstrating Maya1 text-to-speech with voice description-based synthesis.
/// </summary>
public static class Maya1Example
{
    public static void MultiModelPerformanceTest()
    {
        var modelPaths = ExampleSettings.Current.Maya1.CandidateModelDirectories;
        string snacDecoderPath = ExampleSettings.Current.Maya1.SnacDecoderPath;

        foreach (var modelPath in modelPaths)
        {
            Console.WriteLine($"\n--- Testing model: {modelPath} ---\n");
            //RunBasicGeneration(modelPath, tag: modelPath.Split('\\').Last());
            //RunTokenPerformanceTest(modelPath);
            RunPerformanceTest(modelPath, runThroughputTest: false);
        }
    }

    /// <summary>
    /// Async wrapper for basic Maya1 TTS example.
    /// </summary>
    public static async Task RunBasicGenerationAsync(string? modelDirectory = null)
    {
        string modelPath = modelDirectory ?? ExampleSettings.Current.Maya1.ModelDirectory;
        RunBasicGeneration(modelPath, useGpu: true, tag: "");
        await Task.CompletedTask; // Satisfy async requirement
    }

    /// <summary>
    /// Basic Maya1 TTS example with default settings.
    /// </summary>
    public static void RunBasicGeneration(string? modelPath = null, bool useGpu = true, string tag = "")
    {
        modelPath ??= ExampleSettings.Current.Maya1.ModelDirectory;
        Console.WriteLine("=== Maya1 Basic Generation Example ===\n");

        // Paths to models

        string snacDecoderPath = ExampleSettings.Current.Maya1.SnacDecoderPath;

        Console.WriteLine("Loading Maya1 model...");
        using var maya1 = new Maya1(modelPath, snacDecoderPath, runtimeOptions: useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);
        Console.WriteLine("Model loaded successfully!\n");

        // Generate speech with default voice description
        string text = "Hello, this is a test of the Maya text to speech system.";
        //string text = "Hello world";

        Console.WriteLine($"Generating speech for: \"{text}\"\n");

        var audioSamples = maya1.Generate(text).Samples.ToArray();

        // Save the output
        string outputPath = $"maya1_{tag}_{Guid.NewGuid()}.wav";
        SaveWav(outputPath, audioSamples, 24000);
        Console.WriteLine($"Audio saved to: {outputPath}");
        Console.WriteLine($"Duration: {audioSamples.Length / 24000.0:F2}s\n");
    }

    /// <summary>
    /// Example demonstrating different voice descriptions.
    /// </summary>
    public static void RunVoiceDescriptionExample(string? modelDirectory = null, bool useGpu = true)
    {
        Console.WriteLine("=== Maya1 Voice Description Example ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.Maya1.ModelDirectory;
        string snacDecoderPath = ExampleSettings.Current.Maya1.SnacDecoderPath;

        using var maya1 = new Maya1(modelPath, snacDecoderPath, runtimeOptions: useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);

        string text = "The quick brown fox jumps over the lazy dog.";

        // Test different voice descriptions
        var voiceDescriptions = new[]
        {
            "Young female voice with friendly tone",
            "Deep male voice with British accent",
            "Calm female voice with neutral tone",
            "Energetic male voice with American accent"
        };

        foreach (var description in voiceDescriptions)
        {
            Console.WriteLine($"Voice: {description}");
            Console.WriteLine($"Text: \"{text}\"\n");

            var options = new Maya1GenerationOptions
            {
                Description = description,
                MaxNewTokens = 800,
                Temperature = 0.4f
            };

            var audioSamples = maya1.Generate(text, options).Samples.ToArray();

            // Save with sanitized filename
            string safeDescription = description
                .Replace(" ", "_")
                .Replace("\"", "")
                .ToLowerInvariant()
                .Substring(0, Math.Min(40, description.Length));

            string outputPath = $"maya1_{safeDescription}_{Guid.NewGuid()}.wav";
            SaveWav(outputPath, audioSamples, 24000);

            Console.WriteLine($"Audio saved to: {outputPath}");
            Console.WriteLine($"Duration: {audioSamples.Length / 24000.0:F2}s\n");
        }
    }

    /// <summary>
    /// Example demonstrating custom generation parameters.
    /// </summary>
    public static void RunCustomParametersExample(string? modelDirectory = null, bool useGpu = true)
    {
        Console.WriteLine("=== Maya1 Custom Parameters Example ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.Maya1.Int4ModelDirectory;
        string snacDecoderPath = ExampleSettings.Current.Maya1.SnacDecoderPath;

        using var maya1 = new Maya1(modelPath, snacDecoderPath, runtimeOptions: useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);

        string text = "Testing different generation parameters for speech synthesis.";

        // Test different generation presets
        var testCases = new[]
        {
            ("Default", new Maya1GenerationOptions()),
            ("High Quality", Maya1GenerationOptions.HighQuality),
            ("Fast", Maya1GenerationOptions.Fast),
            ("Custom Low Temp", new Maya1GenerationOptions
            {
                Temperature = 0.2f,
                TopP = 0.95f,
                RepetitionPenalty = 1.2f,
                Description = "Professional female voice with clear pronunciation"
            })
        };

        foreach (var (label, options) in testCases)
        {
            Console.WriteLine($"Testing: {label}");
            Console.WriteLine($"  Temperature: {options.Temperature ?? maya1.DefaultOptions.Temperature}");
            Console.WriteLine($"  Top-P: {options.TopP ?? maya1.DefaultOptions.TopP}");
            Console.WriteLine($"  Repetition Penalty: {options.RepetitionPenalty ?? maya1.DefaultOptions.RepetitionPenalty}");
            Console.WriteLine($"  Description: {options.Description ?? maya1.DefaultOptions.Description}\n");

            var audioSamples = maya1.Generate(text, options).Samples.ToArray();

            string outputPath = $"maya1_{label.Replace(" ", "_").ToLower()}_{Guid.NewGuid()}.wav";
            SaveWav(outputPath, audioSamples, 24000);

            Console.WriteLine($"Audio saved to: {outputPath}");
            Console.WriteLine($"Duration: {audioSamples.Length / 24000.0:F2}s\n");
        }
    }

    /// <summary>
    /// Example demonstrating long-form text synthesis.
    /// </summary>
    public static void RunLongFormExample(string? modelDirectory = null, bool useGpu = true)
    {
        Console.WriteLine("=== Maya1 Long-Form Generation Example ===\n");

        string modelPath = modelDirectory ?? ExampleSettings.Current.Maya1.ModelDirectory;
        string snacDecoderPath = ExampleSettings.Current.Maya1.SnacDecoderPath;

        using var maya1 = new Maya1(modelPath, snacDecoderPath, runtimeOptions: useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);

        // Long-form text (multiple sentences)
        string text = @"
            Maya1 is an advanced text-to-speech model that generates natural-sounding speech.
            It uses voice descriptions to control the characteristics of the generated voice.
            This allows for flexible voice synthesis without the need for pre-trained voice models.
            The system can handle various accents, tones, and speaking styles.
        ".Trim();

        Console.WriteLine($"Generating long-form speech...\n");
        Console.WriteLine($"Text:\n{text}\n");

        var options = new Maya1GenerationOptions
        {
            Description = "Clear female voice with neutral tone",
            MaxNewTokens = 2000, // Allow for longer generation
            Temperature = 0.4f,
            DetectRepetitionLoops = true // Enable loop detection for safety
        };

        var audioSamples = maya1.Generate(text, options).Samples.ToArray();

        string outputPath = $"maya1_longform_{Guid.NewGuid()}.wav";
        SaveWav(outputPath, audioSamples, 24000);

        Console.WriteLine($"Audio saved to: {outputPath}");
        Console.WriteLine($"Duration: {audioSamples.Length / 24000.0:F2}s\n");
    }

    /// <summary>
    /// Example demonstrating performance benchmarking.
    /// </summary>
    public static void RunPerformanceTest(string? modelPath = null, bool useGpu = true, bool runThroughputTest = true)
    {
        modelPath ??= ExampleSettings.Current.Maya1.PerformanceModelDirectory;
        Console.WriteLine("=== Maya1 Performance Test ===\n");

        string snacDecoderPath = ExampleSettings.Current.Maya1.SnacDecoderPath;

        Console.WriteLine("Loading Maya1 model...");
        var loadStartTime = DateTime.Now;
        using var maya1 = new Maya1(modelPath, snacDecoderPath, runtimeOptions: useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);
        var loadTime = (DateTime.Now - loadStartTime).TotalSeconds;
        Console.WriteLine($"Model loaded in: {loadTime:F2}s\n");

        // Test cases with varying lengths
        var testCases = new[]
        {
            ("Short", "Hello world."),
            ("Medium", "The quick brown fox jumps over the lazy dog. This is a test."),
            ("Long", "Maya1 is an advanced text-to-speech model that generates natural-sounding speech. " +
                     "It uses voice descriptions to control the characteristics of the generated voice. " +
                     "This allows for flexible voice synthesis without the need for pre-trained voice models.")
        };

        var options = new Maya1GenerationOptions
        {
            //Description = "Clear female voice with neutral tone",
            //Temperature = 0.4f,
            //MaxNewTokens = 2000
        };

        Console.WriteLine("Running performance tests...\n");
        Console.WriteLine($"{"Test",-10} {"Text Length",-15} {"Gen Time",-12} {"Audio Len",-12} {"RTF",-10} {"Chars/s",-10}");
        Console.WriteLine(new string('-', 80));

        foreach (var (label, text) in testCases)
        {
            // Warm-up run (not measured)
            if (label == "Short")
            {
                Console.Write("Warming up... ");
                maya1.Generate(text, options).Samples.ToArray();
                Console.WriteLine("done.\n");
            }

            // Measured run
            var startTime = DateTime.Now;
            var audioSamples = maya1.Generate(text, options).Samples.ToArray();
            var elapsedTime = (DateTime.Now - startTime).TotalSeconds;

            var audioDuration = audioSamples.Length / 24000.0;
            var rtf = elapsedTime / audioDuration; // Real-Time Factor
            var charsPerSecond = text.Length / elapsedTime;

            Console.WriteLine($"{label,-10} {text.Length,-15} {elapsedTime,-12:F2}s {audioDuration,-12:F2}s {rtf,-10:F2}x {charsPerSecond,-10:F1}");

            // Save output
            string outputPath = $"maya1_perf_gpu-{useGpu}{label.ToLower()}_{Guid.NewGuid()}.wav";
            SaveWav(outputPath, audioSamples, 24000);
        }

        Console.WriteLine(new string('-', 80));
        Console.WriteLine("\nMetrics explanation:");
        Console.WriteLine("  Gen Time: Time to generate audio");
        Console.WriteLine("  Audio Len: Duration of generated audio");
        Console.WriteLine("  RTF: Real-Time Factor (lower is better, <1.0 = faster than real-time)");
        Console.WriteLine("  Chars/s: Characters processed per second\n");

        if (!runThroughputTest)
            return;
        // Multi-generation test (throughput)
        Console.WriteLine("\n=== Throughput Test (5 generations) ===\n");
        string throughputText = "Testing throughput with multiple generations.";
        int numGenerations = 5;

        var throughputStart = DateTime.Now;
        double totalAudioDuration = 0;

        for (int i = 0; i < numGenerations; i++)
        {
            var audioSamples = maya1.Generate(throughputText, options).Samples.ToArray();
            totalAudioDuration += audioSamples.Length / 24000.0;
            Console.Write($"  Generation {i + 1}/{numGenerations} complete\r");
        }

        var throughputElapsed = (DateTime.Now - throughputStart).TotalSeconds;
        var avgTimePerGeneration = throughputElapsed / numGenerations;
        var avgRtf = throughputElapsed / totalAudioDuration;

        Console.WriteLine($"\n\nResults:");
        Console.WriteLine($"  Total time: {throughputElapsed:F2}s");
        Console.WriteLine($"  Average per generation: {avgTimePerGeneration:F2}s");
        Console.WriteLine($"  Total audio generated: {totalAudioDuration:F2}s");
        Console.WriteLine($"  Average RTF: {avgRtf:F2}x");
        Console.WriteLine($"  Throughput: {numGenerations / throughputElapsed:F2} generations/second\n");
    }

    public static void RunTokenPerformanceTest(string? modelPath = null, bool useGpu = true)
    {
        modelPath ??= ExampleSettings.Current.Maya1.PerformanceModelDirectory;
        Console.WriteLine("=== Maya1 Performance Test ===\n");

        string snacDecoderPath = ExampleSettings.Current.Maya1.SnacDecoderPath;

        Console.WriteLine("Loading Maya1 model...");
        var loadStartTime = DateTime.Now;
        using var maya1 = new Maya1(modelPath, snacDecoderPath, runtimeOptions: useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);
        var loadTime = (DateTime.Now - loadStartTime).TotalSeconds;
        Console.WriteLine($"Model loaded in: {loadTime:F2}s\n");

        // Test cases with varying lengths
        var testCases = new[]
        {
        ("Short", "Hello world."),
        ("Medium", "The quick brown fox jumps over the lazy dog. This is a test."),
        ("Long", "Maya1 is an advanced text-to-speech model that generates natural-sounding speech. " +
                 "It uses voice descriptions to control the characteristics of the generated voice. " +
                 "This allows for flexible voice synthesis without the need for pre-trained voice models."),
        ("Very Long", "Maya1 is an advanced text-to-speech model that generates natural-sounding speech. " +
                 "It uses voice descriptions to control the characteristics of the generated voice. " +
                 "This allows for flexible voice synthesis without the need for pre-trained voice models. " +
                 "The system can handle various accents, tones, and speaking styles. " +
                 "With its cutting-edge architecture, Maya1 delivers high-quality audio output suitable for a wide range of applications, from virtual assistants to audiobooks. " +
                 "Its ability to adapt to different voice profiles makes it a versatile tool in the field of text-to-speech technology.")
    };

        var options = new Maya1GenerationOptions
        {
            //Description = "Clear female voice with neutral tone",
            //Temperature = 0.4f,
            //MaxNewTokens = 2000
        };

        Console.WriteLine("Running performance tests...\n");
        Console.WriteLine($"{"Test",-10} {"Text Length",-15} {"Gen Time",-12} {"Tokens",-12} {"Tok/s",-10}");
        Console.WriteLine(new string('-', 80));

        foreach (var (label, text) in testCases)
        {
            // Warm-up run (not measured)
            if (label == "Short")
            {
                Console.Write("Warming up... ");
                maya1.Generate(text, options).Samples.ToArray();
                Console.WriteLine("done.\n");
            }

            // Measured run
            var startTime = DateTime.Now;
            var audioTokens = maya1.GenerateTokens(text, options);
            var elapsedTime = (DateTime.Now - startTime).TotalSeconds;

            //var audioDuration = audioSamples.Length / 24000.0;
            //var rtf = elapsedTime / audioDuration; // Real-Time Factor
            var tokensPerSecond = audioTokens.Length / elapsedTime;

            Console.WriteLine($"{label,-10} {text.Length,-15} {elapsedTime,-12:F2}s {audioTokens.Length,-12} {tokensPerSecond,-10:F1}");

            // Save output
            //string outputPath = $"maya1_perf_cpu-{useGpu}{label.ToLower()}.wav";
            //SaveWav(outputPath, audioSamples, 24000);
        }

        Console.WriteLine(new string('-', 80));
        //Console.WriteLine("\nMetrics explanation:");
        //Console.WriteLine("  Gen Time: Time to generate audio");
        //Console.WriteLine("  Audio Len: Duration of generated audio");
        //Console.WriteLine("  RTF: Real-Time Factor (lower is better, <1.0 = faster than real-time)");
        //Console.WriteLine("  Chars/s: Characters processed per second\n");

        // Multi-generation test (throughput)
        Console.WriteLine("\n=== Throughput Test (5 generations) ===\n");
        string throughputText = "Testing throughput with multiple generations.";
        int numGenerations = 5;

        var throughputStart = DateTime.Now;
        double totalTokens = 0;

        for (int i = 0; i < numGenerations; i++)
        {
            var audioSamples = maya1.GenerateTokens(throughputText, options);
            totalTokens += audioSamples.Length;
            Console.Write($"  Generation {i + 1}/{numGenerations} complete\r");
        }

        var throughputElapsed = (DateTime.Now - throughputStart).TotalSeconds;
        var avgTimePerGeneration = throughputElapsed / numGenerations;
        var avgTokensPerSecond = totalTokens / throughputElapsed;

        Console.WriteLine($"\n\nResults:");
        Console.WriteLine($"  Total time: {throughputElapsed:F2}s");
        Console.WriteLine($"  Average per generation: {avgTimePerGeneration:F2}s");
        Console.WriteLine($"  Total tokens generated: {totalTokens:F2}s");
        Console.WriteLine($"  Average tokens/second: {avgTokensPerSecond:F2}x");
        Console.WriteLine($"  Throughput: {numGenerations / throughputElapsed:F2} generations/second\n");
    }

    public static void RunMultiModelPerformanceTest()
    {
        Console.WriteLine("=== Maya1 Multi-Model Performance Test ===\n");
        string modelPath = ExampleSettings.Current.Maya1.ModelDirectory;
        string snacDecoderPath = ExampleSettings.Current.Maya1.SnacDecoderPath;
        Console.WriteLine("Loading Maya1 model...");
        var loadStartTime = DateTime.Now;
        using var maya1 = new Maya1(modelPath, snacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());
        //var loadTime = (DateTime.Now - loadStartTime).TotalSeconds;
        //Console.WriteLine($"Model loaded in: {loadTime:F2}s\n");
        //RunPerformanceTest<Maya1>(maya1);

        //using var maya1_opt = new Maya1_opt(modelPath, snacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());
        //RunPerformanceTest<Maya1_opt>(maya1_opt);
    }

    ///// <summary>
    ///// Example demonstrating performance benchmarking.
    ///// </summary>
    //public static void RunPerformanceTest<T>(IMayaiModel mayaModel) where T : IMayaiModel
    //{
    //    // Test cases with varying lengths
    //    var testCases = new[]
    //    {
    //    ("Short", "Hello world."),
    //    ("Medium", "The quick brown fox jumps over the lazy dog. This is a test."),
    //    ("Long", "Maya1 is an advanced text-to-speech model that generates natural-sounding speech. " +
    //             "It uses voice descriptions to control the characteristics of the generated voice. " +
    //             "This allows for flexible voice synthesis without the need for pre-trained voice models.")
    //};

    // var options = new Maya1GenerationOptions { //Description = "Clear female voice with
    // neutral tone", //Temperature = 0.4f, //MaxNewTokens = 2000 };

    // var modelType = typeof(T).Name; Console.WriteLine($"=== Performance Test for {modelType} ===\n");

    // var maya1 = (T)mayaModel;

    // Console.WriteLine("Running performance tests...\n"); Console.WriteLine($"{"Test",-10} {"Text
    // Length",-15} {"Gen Time",-12} {"Audio Len",-12} {"RTF",-10} {"Chars/s",-10}");
    // Console.WriteLine(new string('-', 80));

    // foreach (var (label, text) in testCases) { // Warm-up run (not measured) if (label ==
    // "Short") { Console.Write("Warming up... "); maya1.Generate(text, options).Samples.ToArray();
    // Console.WriteLine("done.\n"); }

    // // Measured run var startTime = DateTime.Now; var audioSamples = maya1.Generate(text,
    // options).Samples.ToArray(); var elapsedTime = (DateTime.Now - startTime).TotalSeconds;

    // var audioDuration = audioSamples.Length / 24000.0; var rtf = elapsedTime / audioDuration; //
    // Real-Time Factor var charsPerSecond = text.Length / elapsedTime;

    // Console.WriteLine($"{label,-10} {text.Length,-15} {elapsedTime,-12:F2}s
    // {audioDuration,-12:F2}s {rtf,-10:F2}x {charsPerSecond,-10:F1}");

    // // Save output string outputPath = $"maya1_perf_{label.ToLower()}.wav"; SaveWav(outputPath,
    // audioSamples, 24000); }

    // Console.WriteLine(new string('-', 80)); Console.WriteLine("\nMetrics explanation:");
    // Console.WriteLine(" Gen Time: Time to generate audio"); Console.WriteLine(" Audio Len:
    // Duration of generated audio"); Console.WriteLine(" RTF: Real-Time Factor (lower is better,
    // <1.0 = faster than real-time)"); Console.WriteLine(" Chars/s: Characters processed per second\n");

    // //// Multi-generation test (throughput) //Console.WriteLine("\n=== Throughput Test (5
    // generations) ===\n"); //string throughputText = "Testing throughput with multiple
    // generations."; //int numGenerations = 5;

    // //var throughputStart = DateTime.Now; //double totalAudioDuration = 0;

    // //for (int i = 0; i < numGenerations; i++) //{ // var audioSamples =
    // maya1.Generate(throughputText, options).Samples.ToArray(); // totalAudioDuration += audioSamples.Length /
    // 24000.0; // Console.Write($" Generation {i + 1}/{numGenerations} complete\r"); //}

    // //var throughputElapsed = (DateTime.Now - throughputStart).TotalSeconds; //var
    // avgTimePerGeneration = throughputElapsed / numGenerations; //var avgRtf = throughputElapsed / totalAudioDuration;

    //    //Console.WriteLine($"\n\nResults:");
    //    //Console.WriteLine($"  Total time: {throughputElapsed:F2}s");
    //    //Console.WriteLine($"  Average per generation: {avgTimePerGeneration:F2}s");
    //    //Console.WriteLine($"  Total audio generated: {totalAudioDuration:F2}s");
    //    //Console.WriteLine($"  Average RTF: {avgRtf:F2}x");
    //    //Console.WriteLine($"  Throughput: {numGenerations / throughputElapsed:F2} generations/second\n");
    //}
    /// <summary>
    /// Example demonstrating token-level debugging.
    /// </summary>
    public static void RunTokenDebugExample() => throw new NotImplementedException();

    //{
    //    Console.WriteLine("=== Maya1 Token Debug Example ===\n");


    // using var maya1 = new Maya1(modelPath, snacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

    // string text = "Short test."; var options = Maya1GenerationOptions.Default;

    // Console.WriteLine($"Text: \"{text}\"\n");

    // // Step 1: Generate all tokens Console.WriteLine("Step 1: Generating tokens..."); var
    // allTokens = maya1.GenerateTokens(text, options); Console.WriteLine($"Generated
    // {allTokens.Length} total tokens\n");

    // // Step 2: Extract audio tokens Console.WriteLine("Step 2: Extracting audio tokens..."); var
    // audioTokens = maya1.ExtractAudioTokens(allTokens); Console.WriteLine($"Extracted
    // {audioTokens.Length} audio tokens\n");

    // // Step 3: Show token statistics var stats =
    // NeuralCodecs.Onnx.Modules.Maya1.Maya1TokenConverter.GetTokenStats(allTokens);
    // Console.WriteLine("Token Statistics:"); Console.WriteLine($" Total tokens:
    // {stats.totalTokens}"); Console.WriteLine($" Audio tokens: {stats.audioTokens}");
    // Console.WriteLine($" Complete frames: {stats.frames}"); Console.WriteLine($" Expected audio
    // duration: ~{stats.frames * 7 * 0.00125:F2}s\n");

    // // Step 4: Show first few tokens (for debugging) Console.WriteLine("First 20 tokens:"); for
    // (int i = 0; i < Math.Min(20, allTokens.Length); i++) { string tokenType = allTokens[i] >=
    // 128266 && allTokens[i] <= 156937 ? "AUDIO" : "SPECIAL"; Console.WriteLine($" [{i}]
    // {allTokens[i]} ({tokenType})"); } Console.WriteLine();

    //    // Step 5: Decode text portion (for verification)
    //    var textTokens = allTokens.Where(t => t < 128266).ToArray();
    //    if (textTokens.Length > 0)
    //    {
    //        Console.WriteLine("Decoded text tokens:");
    //        string decodedText = maya1.de(textTokens);
    //        Console.WriteLine($"  \"{decodedText}\"\n");
    //    }
    //}

    ///// <summary>
    ///// Helper method to save audio as WAV file.
    ///// </summary>
    //private static void SaveWav(string filePath, float[] samples, int sampleRate)
    //{
    //    using var writer = new WaveFileWriter(
    //        filePath,
    //        new WaveFormat(sampleRate, 16, 1) // 16-bit mono
    //    );

    //    // Convert float samples to 16-bit PCM
    //    foreach (var sample in samples)
    //    {
    //        short pcmSample = (short)(Math.Clamp(sample, -1f, 1f) * short.MaxValue);
    //        writer.WriteSample(pcmSample);
    //    }
    //}
    private static void SaveWav(string filePath, float[] audio, int sampleRate)
    {
        var waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);

        using var writer = new WaveFileWriter(filePath, waveFormat);
        writer.WriteSamples(audio, 0, audio.Length);
    }

    /// <summary>
    /// Run all examples.
    /// </summary>
    public static void RunAll()
    {
        try
        {
            RunBasicGeneration();
            Console.WriteLine("\nPress any key to continue to Voice Description example...");
            Console.ReadKey();
            Console.Clear();

            RunVoiceDescriptionExample();
            Console.WriteLine("\nPress any key to continue to Custom Parameters example...");
            Console.ReadKey();
            Console.Clear();

            RunCustomParametersExample();
            Console.WriteLine("\nPress any key to continue to Long-Form example...");
            Console.ReadKey();
            Console.Clear();

            RunLongFormExample();
            Console.WriteLine("\nPress any key to continue to Token Debug example...");
            Console.ReadKey();
            Console.Clear();

            RunTokenDebugExample();

            Console.WriteLine("\n=== All Examples Complete ===");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\nError: {ex.Message}");
            Console.WriteLine($"Stack trace:\n{ex.StackTrace}");
        }
    }
}