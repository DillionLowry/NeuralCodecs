using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example demonstrating usage of the Mimi neural audio codec.
/// Mimi is a state-of-the-art audio codec by Kyutai that combines semantic and acoustic information
/// into audio tokens running at 12.5Hz with a bitrate of 1.1kbps.
/// </summary>
public static class MimiExample
{
    /// <summary>
    /// Basic example showing how to encode and decode audio using Mimi.
    /// </summary>
    public static async Task RunBasicExample()
    {
        Console.WriteLine("=== Mimi Codec Basic Example ===\n");

        // Define paths to the ONNX models
        string encoderPath = @"models\kyutai-mimi-ONNX\onnx\encoder_model.onnx";
        string decoderPath = @"models\kyutai-mimi-ONNX\onnx\decoder_model.onnx";

        // Input and output paths
        string inputAudioPath = @"input.wav";
        string outputAudioPath = @"output_mimi_reconstructed.wav";

        // Create Mimi codec instance
        using var mimi = new Mimi(encoderPath, decoderPath, useGpu: false);

        // Display model metadata
        mimi.GetModelMetadata();

        Console.WriteLine("\n=== Processing Audio ===");

        // Process audio file through encode-decode pipeline
        var reconstructedAudio = await mimi.ProcessAudioFileAsync(inputAudioPath, outputAudioPath);

        Console.WriteLine($"\nProcessing complete!");
        Console.WriteLine($"Original: {inputAudioPath}");
        Console.WriteLine($"Reconstructed: {outputAudioPath}");
        Console.WriteLine($"Output samples: {reconstructedAudio.Length}");
    }

    /// <summary>
    /// Example showing how to use Mimi with custom configuration.
    /// </summary>
    public static async Task RunCustomConfigExample()
    {
        Console.WriteLine("=== Mimi Codec Custom Config Example ===\n");

        // Load configuration from JSON file
        string configPath = @"models\kyutai-mimi-ONNX\config.json";
        var config = MimiConfig.FromJson(configPath);

        Console.WriteLine($"Loaded configuration:");
        Console.WriteLine($"  Sample Rate: {config.SamplingRate} Hz");
        Console.WriteLine($"  Frame Rate: {config.FrameRate} Hz");
        Console.WriteLine($"  Num Quantizers: {config.NumQuantizers}");
        Console.WriteLine($"  Codebook Size: {config.CodebookSize}");

        // Define paths
        string encoderPath = @"models\kyutai-mimi-ONNX\onnx\encoder_model.onnx";
        string decoderPath = @"models\kyutai-mimi-ONNX\onnx\decoder_model.onnx";

        // Create Mimi with custom config
        using var mimi = new Mimi(encoderPath, decoderPath, config, useGpu: false);

        // Process audio
        string inputPath = @"input.wav";
        string outputPath = @"output_custom.wav";
        await mimi.ProcessAudioFileAsync(inputPath, outputPath);
    }

    /// <summary>
    /// Example showing direct encode/decode operations.
    /// </summary>
    public static async Task RunDirectEncodeDecodeExample()
    {
        Console.WriteLine("=== Mimi Direct Encode/Decode Example ===\n");

        string encoderPath = @"models\kyutai-mimi-ONNX\onnx\encoder_model.onnx";
        string decoderPath = @"models\kyutai-mimi-ONNX\onnx\decoder_model.onnx";
        string inputPath = @"input.wav";

        using var mimi = new Mimi(encoderPath, decoderPath);

        // Load audio manually
        var audio = await mimi.LoadAudioAsyncPublic(inputPath, 24000);
        Console.WriteLine($"Loaded audio: {audio.Length} samples");

        // Encode
        Console.WriteLine("Encoding...");
        var codes = mimi.EncodeAudio(audio);
        Console.WriteLine($"Encoded codes shape: [{string.Join(", ", codes.Dimensions.ToArray())}]");
        // Expected: [1, 32, codes_length] where codes_length depends on input duration

        // Decode
        Console.WriteLine("Decoding...");
        var reconstructed = mimi.DecodeAudio(codes).ToArray();
        Console.WriteLine($"Reconstructed audio: {reconstructed.Length} samples");

        // Save
        await mimi.SaveAudioAsyncPublic("output_direct.wav", reconstructed, 24000);
        Console.WriteLine("Saved reconstructed audio");
    }

    /// <summary>
    /// Example showing optimized encode/decode using OrtValue bindings.
    /// This is faster for large audio files with dynamic shapes.
    /// </summary>
    public static async Task RunOptimizedExample()
    {
        Console.WriteLine("=== Mimi Optimized Encode/Decode Example ===\n");

        string encoderPath = @"models\kyutai-mimi-ONNX\onnx\encoder_model.onnx";
        string decoderPath = @"models\kyutai-mimi-ONNX\onnx\decoder_model.onnx";
        string inputPath = @"input.wav";

        using var mimi = new Mimi(encoderPath, decoderPath);

        // Load audio
        var audio = await mimi.LoadAudioAsyncPublic(inputPath, 24000);
        Console.WriteLine($"Loaded audio: {audio.Length} samples");

        // Use binding-based encode/decode for better performance
        Console.WriteLine("Encoding with OrtValue bindings...");
        var startTime = DateTime.UtcNow;
        var codes = mimi.EncodeAudioWithBinding(audio);
        var encodeTime = DateTime.UtcNow - startTime;
        Console.WriteLine($"Encoding time: {encodeTime.TotalMilliseconds:F1}ms");

        Console.WriteLine("Decoding with OrtValue bindings...");
        startTime = DateTime.UtcNow;
        var reconstructed = mimi.DecodeAudioWithBinding(codes);
        var decodeTime = DateTime.UtcNow - startTime;
        Console.WriteLine($"Decoding time: {decodeTime.TotalMilliseconds:F1}ms");

        Console.WriteLine($"Total time: {(encodeTime + decodeTime).TotalMilliseconds:F1}ms");

        // Save
        await mimi.SaveAudioAsyncPublic("output_optimized.wav", reconstructed, 24000);
    }

    /// <summary>
    /// Example showing decoder-only usage (for decoding pre-computed codes).
    /// </summary>
    public static async Task RunDecoderOnlyExample()
    {
        Console.WriteLine("=== Mimi Decoder-Only Example ===\n");

        string decoderPath = @"models\kyutai-mimi-ONNX\onnx\decoder_model.onnx";

        // Create decoder-only instance
        using var mimiDecoder = new Mimi(decoderPath);

        Console.WriteLine("Decoder-only instance created");
        Console.WriteLine("Note: This instance can only decode, not encode");

        // In a real scenario, you would have pre-computed codes from elsewhere
        // Here we would use codes from another source or a previous encoding step
        Console.WriteLine("Use this when you only need to decode pre-computed audio codes");
    }

    /// <summary>
    /// Example comparing different quantization models.
    /// </summary>
    public static async Task RunModelComparisonExample()
    {
        Console.WriteLine("=== Mimi Model Comparison Example ===\n");

        string inputPath = @"input.wav";
        var modelsDir = @"models\kyutai-mimi-ONNX\onnx\";

        // Test different model variants (fp16, int8, q4, etc.)
        var models = new[]
        {
            ("decoder_model.onnx", "Standard FP32"),
            ("decoder_model_fp16.onnx", "FP16"),
            ("decoder_model_int8.onnx", "INT8"),
            ("decoder_model_q4.onnx", "Q4"),
        };

        string encoderPath = Path.Combine(modelsDir, "encoder_model.onnx");

        foreach (var (modelFile, description) in models)
        {
            string decoderPath = Path.Combine(modelsDir, modelFile);

            if (!File.Exists(decoderPath))
            {
                Console.WriteLine($"Skipping {description}: Model not found");
                continue;
            }

            Console.WriteLine($"\n--- Testing {description} ---");

            try
            {
                using var mimi = new Mimi(encoderPath, decoderPath);
                var audio = await mimi.LoadAudioAsyncPublic(inputPath, 24000);

                var startTime = DateTime.UtcNow;
                var codes = mimi.EncodeAudioWithBinding(audio);
                var reconstructed = mimi.DecodeAudioWithBinding(codes);
                var totalTime = DateTime.UtcNow - startTime;

                Console.WriteLine($"  Processing time: {totalTime.TotalMilliseconds:F1}ms");
                Console.WriteLine($"  Output size: {reconstructed.Length} samples");

                string outputPath = $"output_{modelFile.Replace(".onnx", "")}.wav";
                await mimi.SaveAudioAsyncPublic(outputPath, reconstructed, 24000);
                Console.WriteLine($"  Saved to: {outputPath}");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"  Error: {ex.Message}");
            }
        }
    }

    /// <summary>
    /// Main entry point for running examples.
    /// </summary>
    public static async Task Main(string[] args)
    {
        try
        {
            // Choose which example to run
            Console.WriteLine("Mimi Neural Audio Codec Examples");
            Console.WriteLine("=================================\n");

            // Run basic example
            await RunBasicExample();

            // Uncomment to run other examples:
            // await RunCustomConfigExample();
            // await RunDirectEncodeDecodeExample();
            // await RunOptimizedExample();
            // await RunDecoderOnlyExample();
            // await RunModelComparisonExample();
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\nError: {ex.Message}");
            Console.WriteLine($"Stack trace: {ex.StackTrace}");
        }
    }
}
