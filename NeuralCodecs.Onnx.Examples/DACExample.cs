using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example usage of the DAC (Descript Audio Codec) neural audio codec. Demonstrates how to use DAC
/// for audio compression and reconstruction.
/// </summary>
public static class DacExample
{
    /// <summary>
    /// Example demonstrating DAC encoding and decoding with a complete audio processing pipeline.
    /// </summary>
    /// <param name="modelDirectory">
    /// Path to the directory containing DAC model files. If null, uses default paths.
    /// </param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    /// <param name="dacConfig">Config to use. If null, the export's config.json is read.</param>
    /// <param name="outputAudioPath">Where to write the reconstruction.</param>
    public static async Task RunDacExampleAsync(string? modelDirectory = null, bool useGpu = false, DacConfig? dacConfig = null,
        string outputAudioPath = "output_dac_reconstructed.wav")
    {
        // Use provided directory or fall back to defaults
        string encoderPath = modelDirectory ?? ExampleSettings.Current.Dac.ModelDirectory;
        string decoderPath = Path.Combine(encoderPath, "decoder_model.onnx");
        encoderPath = Path.Combine(encoderPath, "encoder_model.onnx");
        string inputAudioPath = ExampleSettings.Current.Audio.InputPath;

        await RunDacExampleInternal(encoderPath, decoderPath, inputAudioPath, outputAudioPath, useGpu, dacConfig);
    }

    /// <summary>
    /// Internal implementation of DAC encoding and decoding pipeline.
    /// </summary>
    private static async Task RunDacExampleInternal(
        string encoderPath,
        string decoderPath,
        string inputAudioPath,
        string outputAudioPath,
        bool useGpu = false,
        DacConfig? dacConfig = null)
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

            // Initialize DAC processor. Without an explicit config, the export's config.json is used.
            using var dac = new Dac(encoderPath, decoderPath, dacConfig, useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);
            var config = dac.Config;
            Console.WriteLine($"Using DAC configuration:");
            Console.WriteLine($"  Sample Rate: {config.SampleRate}Hz");
            Console.WriteLine($"  Codebooks: {config.NumCodebooks}");
            Console.WriteLine($"  Codebook Size: {config.CodebookSize}");
            Console.WriteLine();

            // Display model metadata
            dac.GetModelMetadata();
            Console.WriteLine();

            // Process audio file through complete pipeline
            Console.WriteLine("Processing audio file through DAC pipeline...");
            var startTime = DateTime.UtcNow;

            var reconstructedAudio = await dac.ProcessAudioFileAsync(inputAudioPath, outputAudioPath);

            var totalTime = DateTime.UtcNow - startTime;

            Console.WriteLine($"DAC processing completed successfully!");
            Console.WriteLine($"Total processing time: {totalTime.TotalMilliseconds:F1}ms");
            Console.WriteLine($"Reconstructed audio length: {reconstructedAudio.Samples.Length} samples");
            Console.WriteLine($"Output saved to: {outputAudioPath}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Error in DAC example: {ex.Message}");
            throw;
        }
    }

    /// <summary>
    /// Returns the export directory for a variant name: 16kHz, 24kHz, 44.1kHz or Speech.
    /// </summary>
    public static string VariantDirectory(string variant)
    {
        var settings = ExampleSettings.Current.Dac;
        return variant switch
        {
            "16kHz" => settings.ModelDirectory,
            "24kHz" => settings.Model24kHzDirectory,
            "44.1kHz" => settings.Model44kHzDirectory,
            "Speech" => settings.SpeechModelDirectory,
            _ => throw new ArgumentOutOfRangeException(nameof(variant), variant, "Use 16kHz, 24kHz, 44.1kHz or Speech.")
        };
    }

    /// <summary>Variant names accepted by <see cref="VariantDirectory"/>.</summary>
    public static readonly string[] Variants = ["16kHz", "24kHz", "44.1kHz", "Speech"];

    /// <summary>
    /// Encodes and decodes each input clip with every DAC variant whose export is configured. Each
    /// output is written to <paramref name="outputDirectory"/>/&lt;variant&gt;/&lt;clip&gt;.wav at the
    /// variant's sample rate.
    /// </summary>
    /// <param name="inputPaths">Audio files to reconstruct. They are resampled to each variant's rate.</param>
    /// <param name="outputDirectory">Root directory for the outputs.</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    /// <returns>The written file paths.</returns>
    public static async Task<IReadOnlyList<string>> RunAllVariantsAsync(
        IReadOnlyList<string> inputPaths, string outputDirectory, bool useGpu = false)
    {
        var written = new List<string>();
        foreach (var variant in Variants)
        {
            var directory = VariantDirectory(variant);
            var encoderPath = Path.Combine(directory, "encoder_model.onnx");
            var decoderPath = Path.Combine(directory, "decoder_model.onnx");
            if (!File.Exists(encoderPath) || !File.Exists(decoderPath))
            {
                Console.WriteLine($"{variant}: skipped, no encoder and decoder in '{directory}'.");
                continue;
            }

            using var dac = new Dac(encoderPath, decoderPath, runtimeOptions: useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);
            var variantDirectory = Path.Combine(outputDirectory, variant);
            Directory.CreateDirectory(variantDirectory);
            Console.WriteLine($"{variant}: {dac.SampleRate}Hz, {dac.Config.NumCodebooks} codebooks, hop {dac.Config.HopLength}");

            foreach (var input in inputPaths)
            {
                var output = Path.Combine(variantDirectory, Path.GetFileNameWithoutExtension(input) + ".wav");
                var start = DateTime.UtcNow;
                var result = await dac.ProcessAudioFileAsync(input, output);
                var elapsed = DateTime.UtcNow - start;
                var seconds = result.Samples.Length / (double)result.SampleRate;
                Console.WriteLine($"  {Path.GetFileName(input)}: {seconds:F2}s in {elapsed.TotalMilliseconds:F0}ms -> {output}");
                written.Add(output);
            }
        }
        return written;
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
            var config = DacConfig.Dac16kHz;

            // Initialize decoder-only DAC processor
            using var dac = new Dac(decoderPath, config, useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);

            // Display model metadata
            dac.GetModelMetadata();
            Console.WriteLine();

            Console.WriteLine("Decoder-only DAC initialized successfully!");
            Console.WriteLine("You can now use dac.Decode() with pre-encoded audio codes.");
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
    public static void ShowDacConfigurations(string encoderPath, string decoderPath)
    {
        Console.WriteLine("=== DAC Configuration Examples ===");
        Console.WriteLine();

        // Show different configurations
        var configs = new[]
        {
            ("16kHz", DacConfig.Dac16kHz),
            ("24kHz", DacConfig.Dac24kHz),
            ("44kHz", DacConfig.Dac44kHz)
        };

        foreach (var (name, config) in configs)
        {
            Console.WriteLine($"{name} Configuration:");
            Console.WriteLine($"  Sample Rate: {config.SampleRate}Hz");
            Console.WriteLine($"  Hop Length: {config.HopLength}");
            Console.WriteLine($"  Downsampling Ratios: [{string.Join(", ", config.DownsamplingRatios)}]");
            Console.WriteLine($"  Number of Codebooks: {config.NumCodebooks}");
            Console.WriteLine($"  Codebook Size: {config.CodebookSize}");
            Console.WriteLine();
        }

        // Example of using a specific configuration
        try
        {
            var config24k = DacConfig.Dac24kHz;
            using var dac24k = new Dac(encoderPath, decoderPath, config24k, OnnxRuntimeOptions.Cpu);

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
    public static async Task RunOptimizedDacExample(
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

            var config = DacConfig.Dac16kHz;
            using var dac = new Dac(encoderPath, decoderPath, config, useGpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);

            // Load audio
            var audio = await dac.LoadAudioAsync(inputAudioPath);
            Console.WriteLine($"Loaded audio: {audio.Length} samples at {config.SampleRate}Hz");

            // Encode using optimized IO binding
            Console.WriteLine("Encoding with IO binding...");
            var encodeStart = DateTime.UtcNow;
            using var codes = dac.EncodeOrt(audio);
            var encodeTime = DateTime.UtcNow - encodeStart;

            Console.WriteLine($"Encoding completed in {encodeTime.TotalMilliseconds:F1}ms");

            // Decode using optimized IO binding
            Console.WriteLine("Decoding with IO binding...");
            var decodeStart = DateTime.UtcNow;
            var reconstructed = dac.DecodeOrt(codes);
            var decodeTime = DateTime.UtcNow - decodeStart;

            Console.WriteLine($"Decoding completed in {decodeTime.TotalMilliseconds:F1}ms");

            // Save result
            await dac.SaveAudioAsync(outputAudioPath, reconstructed);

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