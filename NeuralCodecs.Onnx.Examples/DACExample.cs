using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example usage of the DAC (Descript Audio Codec) neural audio codec. Demonstrates how to use DAC
/// for audio compression and reconstruction.
/// </summary>
public static class DACExample
{
    /// <summary>
    /// Legacy method for backward compatibility.
    /// </summary>
    [Obsolete("Use RunDACExampleAsync instead")]
    public static async Task RunDACExample(
        string encoderPath,
        string decoderPath,
        string inputAudioPath,
        string outputAudioPath,
        bool useGpu = false)
    {
        await RunDACExampleInternal(encoderPath, decoderPath, inputAudioPath, outputAudioPath, useGpu);
    }

    /// <summary>
    /// Example demonstrating DAC encoding and decoding with a complete audio processing pipeline.
    /// </summary>
    /// <param name="modelDirectory">
    /// Path to the directory containing DAC model files. If null, uses default paths.
    /// </param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    public static async Task RunDACExampleAsync(string? modelDirectory = null, bool useGpu = false, DACConfig? dacConfig = null)
    {
        // Use provided directory or fall back to defaults
        string encoderPath = modelDirectory ?? ExampleSettings.Current.DAC.ModelDirectory;
        string decoderPath = Path.Combine(encoderPath, "decoder_model.onnx");
        encoderPath = Path.Combine(encoderPath, "encoder_model.onnx");
        string inputAudioPath = ExampleSettings.Current.Audio.InputPath;
        string outputAudioPath = "output_dac_reconstructed.wav";

        await RunDACExampleInternal(encoderPath, decoderPath, inputAudioPath, outputAudioPath, useGpu, dacConfig);
    }

    /// <summary>
    /// Internal implementation of DAC encoding and decoding pipeline.
    /// </summary>
    private static async Task RunDACExampleInternal(
        string encoderPath,
        string decoderPath,
        string inputAudioPath,
        string outputAudioPath,
        bool useGpu = false,
        DACConfig? dacConfig = null)
    {
        try
        {
            Console.WriteLine("=== DAC (Descript Audio Codec) Example ===");
            Console.WriteLine($"Encoder: {encoderPath}");
            Console.WriteLine($"Decoder: {decoderPath}");
            Console.WriteLine($"Input: {inputAudioPath}");
            Console.WriteLine($"Output: {outputAudioPath}");
            Console.WriteLine($"GPU: {useGpu}");
            Console.WriteLine();

            // Use the requested DAC configuration, defaulting to 16kHz audio
            var config = dacConfig ?? DACConfig.DAC16kHz;
            Console.WriteLine($"Using DAC configuration:");
            Console.WriteLine($"  Sample Rate: {config.SampleRate}Hz");
            Console.WriteLine($"  Codebooks: {config.NumCodebooks}");
            Console.WriteLine($"  Codebook Size: {config.CodebookSize}");
            Console.WriteLine($"  Codebook Dimension: {config.CodebookDim}");
            Console.WriteLine();

            // Initialize DAC processor
            using var dac = new DAC(encoderPath, decoderPath, config, useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);

            // Display model metadata
            dac.GetModelMetadata();
            Console.WriteLine();

            // Process audio file through complete pipeline
            Console.WriteLine("Processing audio file through DAC pipeline...");
            var startTime = DateTime.UtcNow;

            var reconstructedAudio = await dac.ProcessAudioFileAsync(
                inputAudioPath,
                outputAudioPath,
                config.SampleRate);

            var totalTime = DateTime.UtcNow - startTime;

            Console.WriteLine($"DAC processing completed successfully!");
            Console.WriteLine($"Total processing time: {totalTime.TotalMilliseconds:F1}ms");
            Console.WriteLine($"Reconstructed audio length: {reconstructedAudio.Length} samples");
            Console.WriteLine($"Output saved to: {outputAudioPath}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error in DAC example: {ex.Message}");
            throw;
        }
    }

    /// <summary>
    /// Example demonstrating decoder-only DAC usage (when you already have encoded audio codes).
    /// </summary>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    public static void RunDecoderOnlyExample(string decoderPath, bool useGpu = false)
    {
        try
        {
            Console.WriteLine("=== DAC Decoder-Only Example ===");
            Console.WriteLine($"Decoder: {decoderPath}");
            Console.WriteLine($"GPU: {useGpu}");
            Console.WriteLine();

            // Create DAC configuration
            var config = DACConfig.DAC16kHz;

            // Initialize decoder-only DAC processor
            using var dac = new DAC(decoderPath, config, useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);

            // Display model metadata
            dac.GetModelMetadata();
            Console.WriteLine();

            Console.WriteLine("Decoder-only DAC initialized successfully!");
            Console.WriteLine("You can now use dac.DecodeAudio() with pre-encoded audio codes.");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error in DAC decoder-only example: {ex.Message}");
            throw;
        }
    }

    /// <summary>
    /// Example demonstrating different DAC configurations (16kHz, 24kHz, 44kHz).
    /// </summary>
    /// <param name="encoderPath">Path to the DAC encoder ONNX model</param>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    public static void ShowDACConfigurations(string encoderPath, string decoderPath)
    {
        Console.WriteLine("=== DAC Configuration Examples ===");
        Console.WriteLine();

        // Show different configurations
        var configs = new[]
        {
            ("16kHz", DACConfig.DAC16kHz),
            ("24kHz", DACConfig.DAC24kHz),
            ("44kHz", DACConfig.DAC44kHz)
        };

        foreach (var (name, config) in configs)
        {
            Console.WriteLine($"{name} Configuration:");
            Console.WriteLine($"  Sample Rate: {config.SampleRate}Hz");
            Console.WriteLine($"  Encoder Hidden Size: {config.EncoderHiddenSize}");
            Console.WriteLine($"  Decoder Hidden Size: {config.DecoderHiddenSize}");
            Console.WriteLine($"  Hidden Size: {config.HiddenSize}");
            Console.WriteLine($"  Hop Length: {config.HopLength}");
            Console.WriteLine($"  Downsampling Ratios: [{string.Join(", ", config.DownsamplingRatios)}]");
            Console.WriteLine($"  Upsampling Ratios: [{string.Join(", ", config.UpsamplingRatios)}]");
            Console.WriteLine($"  Number of Codebooks: {config.NumCodebooks}");
            Console.WriteLine($"  Codebook Size: {config.CodebookSize}");
            Console.WriteLine($"  Codebook Dimension: {config.CodebookDim}");
            Console.WriteLine($"  Quantizer Dropout: {config.QuantizerDropout}");
            Console.WriteLine();
        }

        // Example of using a specific configuration
        try
        {
            var config24k = DACConfig.DAC24kHz;
            using var dac24k = new DAC(encoderPath, decoderPath, config24k, OnnxRuntimeOptions.Cpu);

            Console.WriteLine("Successfully initialized DAC with 24kHz configuration!");
            dac24k.GetModelMetadata();
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Note: Could not initialize DAC with sample models: {ex.Message}");
            Console.WriteLine("This is expected if the model paths don't exist.");
        }
    }

    /// <summary>
    /// Example demonstrating memory-efficient audio processing using IO binding.
    /// </summary>
    /// <param name="encoderPath">Path to the DAC encoder ONNX model</param>
    /// <param name="decoderPath">Path to the DAC decoder ONNX model</param>
    /// <param name="inputAudioPath">Path to the input audio file</param>
    /// <param name="outputAudioPath">Path to save the reconstructed audio</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    public static async Task RunOptimizedDACExample(
        string encoderPath,
        string decoderPath,
        string inputAudioPath,
        string outputAudioPath,
        bool useGpu = false)
    {
        try
        {
            Console.WriteLine("=== DAC Optimized Processing Example ===");
            Console.WriteLine("Using IO binding for memory-efficient processing");
            Console.WriteLine();

            var config = DACConfig.DAC16kHz;
            using var dac = new DAC(encoderPath, decoderPath, config, useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);

            // Load audio
            var audio = await dac.LoadAudioAsync(inputAudioPath, config.SampleRate);
            Console.WriteLine($"Loaded audio: {audio.Length} samples at {config.SampleRate}Hz");

            // Encode using optimized IO binding
            Console.WriteLine("Encoding with IO binding...");
            var encodeStart = DateTime.UtcNow;
            var codes = dac.EncodeAudioWithBinding(audio);
            var encodeTime = DateTime.UtcNow - encodeStart;

            Console.WriteLine($"Encoding completed in {encodeTime.TotalMilliseconds:F1}ms");

            // Decode using optimized IO binding
            Console.WriteLine("Decoding with IO binding...");
            var decodeStart = DateTime.UtcNow;
            var reconstructed = dac.DecodeAudioWithBinding(codes);
            var decodeTime = DateTime.UtcNow - decodeStart;

            Console.WriteLine($"Decoding completed in {decodeTime.TotalMilliseconds:F1}ms");

            // Save result
            await dac.SaveAudioAsync(outputAudioPath, reconstructed, config.SampleRate);

            Console.WriteLine($"Total optimized processing time: {(encodeTime + decodeTime).TotalMilliseconds:F1}ms");
            Console.WriteLine($"Output saved to: {outputAudioPath}");

            // Cleanup
            foreach (var code in codes)
            {
                code?.Dispose();
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error in optimized DAC example: {ex.Message}");
            throw;
        }
    }
}