using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example demonstrating OuteTTS batch processing for efficient long-form text-to-speech
/// generation. Batch processing is inspired by the Python implementations (EXL2Async, VLLM,
/// LlamaCPP async server).
/// </summary>
public static class OuteTTSBatchExample
{
    /// <summary>
    /// Example demonstrating regular (non-batch) chunked generation. Good for: Single text
    /// generation with moderate length.
    /// </summary>
    public static async Task<float[]> ChunkedGenerationExample()
    {
        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outetts = new OuteTTS(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        var text = @"Welcome to OuteTTS, a powerful text-to-speech system. This is an example of chunked generation,
            where long texts are automatically split into manageable chunks for better processing.";
        /*Each chunk is
            processed sequentially, and the audio is concatenated at the end. This approach works well for
            moderate-length texts and provides good quality results.";
        */
        var options = new OuteTTSGenerationOptions
        {
            GenerationType = OuteTTSGenerationType.Chunked, // Default mode
            Temperature = 0.4f,
            RepetitionPenalty = 1.1f,
            MaxNewTokens = 7000
        };

        // Load speaker profile
        var speaker = OuteTTSSpeakerProfile.Default; //await OuteTTS.LoadDefaultSpeakerAsync(modelPath, "en-female-1-neutral");

        Console.WriteLine("=== Chunked Generation Example ===");
        var stopwatch = Stopwatch.StartNew();

        var audio = outetts.Generate(text, options with { Speaker = speaker }).Samples.ToArray();

        stopwatch.Stop();
        Console.WriteLine($"Generation time: {stopwatch.ElapsedMilliseconds}ms");
        Console.WriteLine($"Audio duration: {audio.Length / 24000.0:F2}s @ 24kHz");
        Console.WriteLine($"Real-time factor: {(audio.Length / 24000.0) / (stopwatch.ElapsedMilliseconds / 1000.0):F2}x\n");

        string outputPath = $"chunked_output_{Guid.NewGuid()}.wav";
        SaveWav(outputPath, audio, 24000);
        return audio;
    }

    public static async Task<float[]> RegularGenerationExample()
    {
        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outetts = new OuteTTS(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        var text = @"Welcome to OuteTTS, a powerful text-to-speech system. This is an example of chunked generation,
            where long texts are automatically split into manageable chunks for better processing.";
        /*Each chunk is
            processed sequentially, and the audio is concatenated at the end. This approach works well for
            moderate-length texts and provides good quality results.";
        */

        var options = new OuteTTSGenerationOptions
        {
            GenerationType = OuteTTSGenerationType.Regular, // Default mode
            Temperature = 0.4f,
            RepetitionPenalty = 1.1f,
            MaxNewTokens = 7000
        };

        // Load speaker profile
        var speaker = OuteTTSSpeakerProfile.Default; //await OuteTTS.LoadDefaultSpeakerAsync(modelPath, "en-female-1-neutral");

        Console.WriteLine("=== Chunked Generation Example ===");
        var stopwatch = Stopwatch.StartNew();

        var audio = outetts.Generate(text, options with { Speaker = speaker }).Samples.ToArray();

        stopwatch.Stop();
        Console.WriteLine($"Generation time: {stopwatch.ElapsedMilliseconds}ms");
        Console.WriteLine($"Audio duration: {audio.Length / 24000.0:F2}s @ 24kHz");
        Console.WriteLine($"Real-time factor: {(audio.Length / 24000.0) / (stopwatch.ElapsedMilliseconds / 1000.0):F2}x\n");

        string outputPath = $"chunked_output_{Guid.NewGuid()}.wav";
        SaveWav(outputPath, audio, 24000);
        return audio;
    }

    /// <summary>
    /// Example demonstrating async batch generation for maximum throughput. Good for: Long texts,
    /// multiple documents, or high-throughput scenarios. Processes multiple chunks in parallel for
    /// faster generation.
    /// </summary>
    public static async Task<float[]> BatchGenerationExample()
    {
        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outetts = new OuteTTS(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        // Long-form text example
        var text = @"Batch processing in OuteTTS enables efficient parallel generation of audio from long texts.
            This approach is inspired by the Python implementations used in backends like EXL2Async, VLLM,
            and LlamaCPP async server. The text is automatically split into chunks, and multiple chunks are
            processed simultaneously, constrained only by the maximum batch size. This dramatically improves
            throughput for long documents or when generating speech from multiple texts. The system uses
            semaphores to control parallelism and provides real-time progress tracking. Each chunk generates
            audio tokens independently, which are then decoded using the DAC decoder. The final audio is
            assembled by concatenating all decoded chunks in the correct order. This makes batch processing
            ideal for applications like audiobook generation, long-form content narration, or high-volume
            text-to-speech services.";

        var options = new OuteTTSGenerationOptions
        {
            GenerationType = OuteTTSGenerationType.Batch,
            MaxBatchSize = 4, // Process up to 4 chunks in parallel
            Temperature = 0.4f,
            RepetitionPenalty = 1.1f,
            MaxNewTokens = 7000
        };

        // Load speaker profile
        var speaker = OuteTTSSpeakerProfile.None;

        Console.WriteLine("=== Batch Generation Example ===");
        Console.WriteLine($"Max batch size: {options.MaxBatchSize}");
        var stopwatch = Stopwatch.StartNew();

        var audio = (await outetts.GenerateBatchedAsync(text, options with { Speaker = speaker })).Samples.ToArray();

        stopwatch.Stop();
        Console.WriteLine($"\nTotal generation time: {stopwatch.ElapsedMilliseconds}ms");
        Console.WriteLine($"Audio duration: {audio.Length / 24000.0:F2}s @ 24kHz");
        Console.WriteLine($"Real-time factor: {(audio.Length / 24000.0) / (stopwatch.ElapsedMilliseconds / 1000.0):F2}x\n");

        string outputPath = $"batch_output_{Guid.NewGuid()}.wav";
        SaveWav(outputPath, audio, 24000);

        return audio;
    }

    /// <summary>
    /// Compares batch vs chunked generation for the same text.
    /// </summary>
    public static async Task ComparisonExample()
    {
        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outetts = new OuteTTS(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        var text = @"This is a test to compare batch processing versus regular chunked generation.
            Both methods will generate the same audio content, but batch processing should be significantly
            faster due to parallel execution. The quality should be identical between both methods.";

        var speaker = OuteTTSSpeakerProfile.Default;

        // Test chunked generation
        Console.WriteLine("\n=== Testing Chunked Generation ===");
        var chunkedOptions = new OuteTTSGenerationOptions
        {
            GenerationType = OuteTTSGenerationType.Chunked,
            Temperature = 0.4f
        };

        var sw1 = Stopwatch.StartNew();
        var audio1 = outetts.Generate(text, chunkedOptions with { Speaker = speaker }).Samples.ToArray();
        sw1.Stop();

        Console.WriteLine($"Chunked: {sw1.ElapsedMilliseconds}ms, {audio1.Length} samples");

        // Test batch generation
        Console.WriteLine("\n=== Testing Batch Generation ===");
        var batchOptions = new OuteTTSGenerationOptions
        {
            GenerationType = OuteTTSGenerationType.Batch,
            MaxBatchSize = 8,
            Temperature = 0.4f
        };

        var sw2 = Stopwatch.StartNew();
        var audio2 = (await outetts.GenerateBatchedAsync(text, batchOptions with { Speaker = speaker })).Samples.ToArray();
        sw2.Stop();

        Console.WriteLine($"Batch: {sw2.ElapsedMilliseconds}ms, {audio2.Length} samples");

        // Compare results
        Console.WriteLine("\n=== Comparison ===");
        Console.WriteLine($"Speedup: {(double)sw1.ElapsedMilliseconds / sw2.ElapsedMilliseconds:F2}x faster with batch");
        Console.WriteLine($"Audio length difference: {Math.Abs(audio1.Length - audio2.Length)} samples");

        string outputPath = $"comparison_batch_{Guid.NewGuid()}.wav";
        SaveWav(outputPath, audio1, 24000);

        string outputPath2 = $"comparison_chunked_{Guid.NewGuid()}.wav";
        SaveWav(outputPath2, audio2, 24000);
    }

    /// <summary>
    /// Example with custom batch size and progress tracking.
    /// </summary>
    public static async Task CustomBatchSizeExample()
    {
        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;

        using var outetts = new OuteTTS(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        var text = @"This example demonstrates custom batch size configuration. You can adjust the max batch size
            to optimize for your hardware. Larger batch sizes can improve throughput but require more GPU memory.
            Smaller batch sizes are more conservative and work well on systems with limited resources.";

        var speaker = OuteTTSSpeakerProfile.None;

        // Test different batch sizes
        int[] batchSizes = { 4, 8, 16, 32 };

        foreach (var batchSize in batchSizes)
        {
            Console.WriteLine($"\n=== Testing Batch Size: {batchSize} ===");

            var options = new OuteTTSGenerationOptions
            {
                GenerationType = OuteTTSGenerationType.Batch,
                MaxBatchSize = batchSize,
                Temperature = 0.4f
            };

            try
            {
                var stopwatch = Stopwatch.StartNew();
                var audio = (await outetts.GenerateBatchedAsync(text, options with { Speaker = speaker })).Samples.ToArray();
                stopwatch.Stop();

                Console.WriteLine($"Time: {stopwatch.ElapsedMilliseconds}ms");
                Console.WriteLine($"Throughput: {audio.Length / 24000.0 / (stopwatch.ElapsedMilliseconds / 1000.0):F2}x realtime");

                string outputPath = $"custom_batch_size_{batchSize}_{Guid.NewGuid()}.wav";
                SaveWav(outputPath, audio, 24000);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Failed with batch size {batchSize}: {ex.Message}");
            }
        }
    }

    /// <summary>
    /// Example of saving generated audio to files.
    /// </summary>
    public static async Task SaveAudioExample()
    {
        string modelPath = ExampleSettings.Current.OuteTTS.ModelDirectory;
        string dacDecoderPath = ExampleSettings.Current.OuteTTS.DacDecoderPath;
        string outputDir = ExampleSettings.Current.OuteTTS.OutputDirectory;

        Directory.CreateDirectory(outputDir);

        using var outetts = new OuteTTS(modelPath, dacDecoderPath, runtimeOptions: OnnxRuntimeOptions.Cuda());

        var text = "This is a test of batch audio generation with file output.";
        var speaker = OuteTTSSpeakerProfile.Default;

        var options = new OuteTTSGenerationOptions
        {
            GenerationType = OuteTTSGenerationType.Batch,
            MaxBatchSize = 8
        };

        Console.WriteLine("Generating audio...");
        var audio = (await outetts.GenerateBatchedAsync(text, options with { Speaker = speaker })).Samples.ToArray();

        // Save as WAV file
        string outputPath = Path.Combine(outputDir, "batch_output.wav");
        SaveWav(outputPath, audio, 24000);

        Console.WriteLine($"Audio saved to: {outputPath}");
        Console.WriteLine($"Duration: {audio.Length / 24000.0:F2}s");
    }

    /// <summary>
    /// Simple WAV file writer.
    /// </summary>
    private static void SaveWav(string path, float[] audio, int sampleRate)
    {
        using var writer = new NAudio.Wave.WaveFileWriter(path, new NAudio.Wave.WaveFormat(sampleRate, 16, 1));
        foreach (var sample in audio)
        {
            writer.WriteSample(sample);
        }
    }

    /// <summary>
    /// Run all examples.
    /// </summary>
    public static async Task RunAllExamples()
    {
        try
        {
            Console.WriteLine("╔══════════════════════════════════════════════════════╗");
            Console.WriteLine("║     OuteTTS Batch Processing Examples               ║");
            Console.WriteLine("╚══════════════════════════════════════════════════════╝\n");

            await ChunkedGenerationExample();
            Console.WriteLine("\n" + new string('─', 60) + "\n");

            await BatchGenerationExample();
            Console.WriteLine("\n" + new string('─', 60) + "\n");

            await ComparisonExample();
            Console.WriteLine("\n" + new string('─', 60) + "\n");

            await CustomBatchSizeExample();
            Console.WriteLine("\n" + new string('─', 60) + "\n");

            await SaveAudioExample();

            Console.WriteLine("\n✓ All examples completed successfully!");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\n✗ Error: {ex.Message}");
            Console.WriteLine(ex.StackTrace);
        }
    }
}