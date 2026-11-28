using NeuralCodecs.Core;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example demonstrating usage of the Mimi neural audio codec. Mimi is a state-of-the-art audio
/// codec by Kyutai that combines semantic and acoustic information into audio tokens running at
/// 12.5Hz with a bitrate of 1.1kbps.
/// </summary>
public static class MimiExample
{
    /// <summary>
    /// Legacy method for backward compatibility.
    /// </summary>
    [Obsolete("Use RunBasicExampleAsync instead")]
    public static async Task RunBasicExample()
    {
        await RunBasicExampleAsync();
    }

    /// <summary>
    /// Basic example showing how to encode and decode audio using Mimi.
    /// </summary>
    public static async Task RunBasicExampleAsync(string? modelDirectory = null)
    {
        Console.WriteLine("=== Mimi Codec Basic Example ===\n");

        // Define paths to the ONNX models
        string basePath = modelDirectory ?? ExampleSettings.Current.Mimi.ModelDirectory;
        string encoderPath = Path.Combine(basePath, "encoder_model.onnx");
        string decoderPath = Path.Combine(basePath, "decoder_model.onnx");

        // Input and output paths
        string inputAudioPath = ExampleSettings.Current.Audio.InputPath;
        string outputAudioPath = @"output_mimi_reconstructed.wav";

        // Create Mimi codec instance
        using var mimi = new Mimi(encoderPath, decoderPath, runtimeOptions: OnnxRuntimeOptions.Cpu);

        // Display model metadata
        mimi.GetModelMetadata();

        Console.WriteLine("\n=== Processing Audio ===");

        // Process audio file through encode-decode pipeline
        var reconstructedAudio = await mimi.ProcessAudioFileAsync(inputAudioPath, outputAudioPath);

        Console.WriteLine($"\nProcessing complete!");
        Console.WriteLine($"Original: {inputAudioPath}");
        Console.WriteLine($"Reconstructed: {outputAudioPath}");
        Console.WriteLine($"Output samples: {reconstructedAudio.Samples.Length}");
    }

    /// <summary>
    /// Example showing how to use Mimi with custom configuration.
    /// </summary>
    public static async Task RunCustomConfigExample()
    {
        Console.WriteLine("=== Mimi Codec Custom Config Example ===\n");

        // Load configuration from JSON file
        string configPath = ExampleSettings.Current.Mimi.ConfigPath;
        var config = MimiConfig.FromJson(configPath);

        Console.WriteLine($"Loaded configuration:");
        Console.WriteLine($"  Sample Rate: {config.SamplingRate} Hz");
        Console.WriteLine($"  Frame Rate: {config.FrameRate} Hz");
        Console.WriteLine($"  Num Quantizers: {config.NumQuantizers}");
        Console.WriteLine($"  Codebook Size: {config.CodebookSize}");

        // Define paths
        string encoderPath = ExampleSettings.Current.Mimi.EncoderPath;
        string decoderPath = ExampleSettings.Current.Mimi.DecoderPath;

        // Create Mimi with custom config
        using var mimi = new Mimi(encoderPath, decoderPath, config, runtimeOptions: OnnxRuntimeOptions.Cpu);

        // Process audio
        string inputPath = ExampleSettings.Current.Audio.InputPath;
        string outputPath = @"output_custom.wav";
        await mimi.ProcessAudioFileAsync(inputPath, outputPath);
    }

    /// <summary>
    /// Example showing direct encode/decode operations.
    /// </summary>
    public static async Task RunDirectEncodeDecodeExample()
    {
        Console.WriteLine("=== Mimi Direct Encode/Decode Example ===\n");

        string encoderPath = ExampleSettings.Current.Mimi.EncoderPath;
        string decoderPath = ExampleSettings.Current.Mimi.DecoderPath;
        string inputPath = ExampleSettings.Current.Audio.InputPath;

        using var mimi = new Mimi(encoderPath, decoderPath);
        INeuralCodec codec = mimi;

        // Load audio manually
        var audio = await codec.LoadAudioAsync(inputPath);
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
        await codec.SaveAudioAsync("output_direct.wav", reconstructed);
        Console.WriteLine("Saved reconstructed audio");
    }

    /// <summary>
    /// Example showing optimized encode/decode using OrtValue bindings. This is faster for large
    /// audio files with dynamic shapes.
    /// </summary>
    public static async Task RunOptimizedExample()
    {
        Console.WriteLine("=== Mimi Optimized Encode/Decode Example ===\n");

        string encoderPath = ExampleSettings.Current.Mimi.EncoderPath;
        string decoderPath = ExampleSettings.Current.Mimi.DecoderPath;
        string inputPath = ExampleSettings.Current.Audio.InputPath;

        using var mimi = new Mimi(encoderPath, decoderPath);

        // Load audio
        var audio = await mimi.LoadAudioAsync(inputPath);
        Console.WriteLine($"Loaded audio: {audio.Length} samples");

        // Use binding-based encode/decode for better performance
        Console.WriteLine("Encoding with OrtValue bindings...");
        var startTime = DateTime.UtcNow;
        using var codes = mimi.EncodeOrt(audio);
        var encodeTime = DateTime.UtcNow - startTime;
        Console.WriteLine($"Encoding time: {encodeTime.TotalMilliseconds:F1}ms");

        Console.WriteLine("Decoding with OrtValue bindings...");
        startTime = DateTime.UtcNow;
        var reconstructed = mimi.DecodeOrt(codes);
        var decodeTime = DateTime.UtcNow - startTime;
        Console.WriteLine($"Decoding time: {decodeTime.TotalMilliseconds:F1}ms");

        Console.WriteLine($"Total time: {(encodeTime + decodeTime).TotalMilliseconds:F1}ms");

        // Save
        await mimi.SaveAudioAsync("output_optimized.wav", reconstructed);
    }

    /// <summary>
    /// Example showing decoder-only usage (for decoding pre-computed codes).
    /// </summary>
    public static async Task RunDecoderOnlyExample()
    {
        Console.WriteLine("=== Mimi Decoder-Only Example ===\n");

        string decoderPath = ExampleSettings.Current.Mimi.DecoderPath;

        // Create decoder-only instance
        using var mimiDecoder = new Mimi(decoderPath);

        Console.WriteLine("Decoder-only instance created");
        Console.WriteLine("Note: This instance can only decode, not encode");

        // In a real scenario, you would have pre-computed codes from elsewhere Here we would use
        // codes from another source or a previous encoding step
        Console.WriteLine("Use this when you only need to decode pre-computed audio codes");
    }

    /// <summary>
    /// Example comparing different quantization models.
    /// </summary>
    public static async Task RunModelComparisonExample()
    {
        Console.WriteLine("=== Mimi Model Comparison Example ===\n");

        string inputPath = ExampleSettings.Current.Audio.SpeechSamplePath;
        var modelsDir = ExampleSettings.Current.Mimi.ModelDirectory;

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
                var audio = await mimi.LoadAudioAsync(inputPath);

                var startTime = DateTime.UtcNow;
                using var codes = mimi.EncodeOrt(audio);
                var reconstructed = mimi.DecodeOrt(codes);
                var totalTime = DateTime.UtcNow - startTime;

                Console.WriteLine($"  Processing time: {totalTime.TotalMilliseconds:F1}ms");
                Console.WriteLine($"  Output size: {reconstructed.Length} samples");

                string outputPath = $"output_{modelFile.Replace(".onnx", "")}.wav";
                await mimi.SaveAudioAsync(outputPath, reconstructed);
                Console.WriteLine($"  Saved to: {outputPath}");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"  Error: {ex.Message}");
            }
        }
    }

    /// <summary>
    /// Example that generates Python comparison code and optionally runs it to validate C#
    /// implementation. This helps verify that the C# ONNX implementation produces identical results
    /// to Python.
    /// </summary>
    public static async Task RunPythonComparisonExample(bool executePython = false)
    {
        Console.WriteLine("=== Mimi C# vs Python Comparison ===\n");

        string inputPath = ExampleSettings.Current.Audio.SpeechSamplePath;
        string encoderPath = ExampleSettings.Current.Mimi.EncoderPath;
        string decoderPath = ExampleSettings.Current.Mimi.DecoderPath;
        string outputCSharp = @"output_csharp_mimi.wav";
        string outputPython = @"output_python_mimi.wav";
        string codesOutputCSharp = @"codes_csharp.npy";
        string codesOutputPython = @"codes_python.npy";

        // Run C# implementation
        Console.WriteLine("Running C# implementation...");
        using var mimi = new Mimi(encoderPath, decoderPath);
        INeuralCodec codec = mimi;

        var audio = await codec.LoadAudioAsync(inputPath);
        Console.WriteLine($"Loaded audio: {audio.Length} samples");

        var startTime = DateTime.UtcNow;
        var codes = mimi.EncodeAudio(audio);
        var csharpEncodeTime = DateTime.UtcNow - startTime;

        Console.WriteLine($"C# Encoding time: {csharpEncodeTime.TotalMilliseconds:F1}ms");
        Console.WriteLine($"C# Codes shape: [{string.Join(", ", codes.Dimensions.ToArray())}]");

        // Save codes to numpy file for comparison
        SaveCodesToNumpy(codes, codesOutputCSharp);
        Console.WriteLine($"Saved C# codes to: {codesOutputCSharp}");

        startTime = DateTime.UtcNow;
        var reconstructed = mimi.DecodeAudio(codes).ToArray();
        var csharpDecodeTime = DateTime.UtcNow - startTime;

        Console.WriteLine($"C# Decoding time: {csharpDecodeTime.TotalMilliseconds:F1}ms");
        Console.WriteLine($"C# Total time: {(csharpEncodeTime + csharpDecodeTime).TotalMilliseconds:F1}ms");

        await codec.SaveAudioAsync(outputCSharp, reconstructed);
        Console.WriteLine($"Saved C# output to: {outputCSharp}\n");

        // Generate Python comparison script
        string pythonScript = GeneratePythonComparisonScript(
            inputPath,
            encoderPath,
            decoderPath,
            outputPython,
            codesOutputPython,
            codesOutputCSharp);

        string scriptPath = "compare_mimi.py";
        await File.WriteAllTextAsync(scriptPath, pythonScript);
        Console.WriteLine($"Generated Python comparison script: {scriptPath}");
        Console.WriteLine("You can run this script to compare outputs:");
        Console.WriteLine($"  python {scriptPath}\n");

        // Optionally execute the Python script
        if (executePython)
        {
            Console.WriteLine("Executing Python script for comparison...\n");
            await ExecutePythonScript(scriptPath);
        }
        else
        {
            Console.WriteLine("To run the comparison automatically, call this method with executePython: true");
        }
    }

    /// <summary>
    /// Generates a Python script that runs Mimi with ONNX Runtime and compares results with C# output.
    /// </summary>
    private static string GeneratePythonComparisonScript(
        string inputPath,
        string encoderPath,
        string decoderPath,
        string outputPath,
        string codesOutputPath,
        string codesInputCSharp)
    {
        return $$$"""
import numpy as np
import onnxruntime as ort
import soundfile as sf
import time
from pathlib import Path

print("=== Python Mimi ONNX Runtime Comparison ===\n")

# Paths
INPUT_PATH = r"{{{inputPath}}}"
ENCODER_PATH = r"{{{encoderPath}}}"
DECODER_PATH = r"{{{decoderPath}}}"
OUTPUT_PATH = r"{{{outputPath}}}"
CODES_OUTPUT_PATH = r"{{{codesOutputPath}}}"
CODES_CSHARP_PATH = r"{{{codesInputCSharp}}}"

# Load audio
print(f"Loading audio from: {INPUT_PATH}")
audio, sample_rate = sf.read(INPUT_PATH, dtype='float32')
print(f"Loaded audio: {len(audio)} samples, {sample_rate} Hz")

# Resample to 24000 Hz if needed
if sample_rate != 24000:
    import librosa
    audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=24000)
    print(f"Resampled to 24000 Hz: {len(audio)} samples")

# Convert to mono if stereo
if audio.ndim > 1:
    audio = audio.mean(axis=1)
    print("Converted to mono")

# Prepare input tensor: [batch=1, channels=1, samples]
input_tensor = audio[np.newaxis, np.newaxis, :].astype(np.float32)
print(f"Input tensor shape: {input_tensor.shape}\n")

# Load ONNX sessions
print("Loading ONNX models...")
encoder_session = ort.InferenceSession(ENCODER_PATH)
decoder_session = ort.InferenceSession(DECODER_PATH)
print("Models loaded successfully\n")

# Encode
print("Encoding...")
start_time = time.time()
encoder_inputs = {encoder_session.get_inputs()[0].name: input_tensor}
codes = encoder_session.run(None, encoder_inputs)[0]
encode_time = (time.time() - start_time) * 1000
print(f"Python Encoding time: {encode_time:.1f}ms")
print(f"Python Codes shape: {codes.shape}")

# Save codes
np.save(CODES_OUTPUT_PATH, codes)
print(f"Saved Python codes to: {CODES_OUTPUT_PATH}")

# Decode
print("\nDecoding...")
start_time = time.time()
decoder_inputs = {decoder_session.get_inputs()[0].name: codes}
reconstructed = decoder_session.run(None, decoder_inputs)[0]
decode_time = (time.time() - start_time) * 1000
print(f"Python Decoding time: {decode_time:.1f}ms")
print(f"Python Total time: {encode_time + decode_time:.1f}ms")

# Save output audio
reconstructed_audio = reconstructed[0, 0, :]  # Remove batch and channel dimensions
sf.write(OUTPUT_PATH, reconstructed_audio, 24000)
print(f"Saved Python output to: {OUTPUT_PATH}")
print(f"Output shape: {reconstructed_audio.shape}\n")

# Compare with C# codes if available
if Path(CODES_CSHARP_PATH).exists():
    print("=== Comparing C# vs Python Codes ===")
    try:
        codes_csharp = np.load(CODES_CSHARP_PATH)
        print(f"C# codes shape: {codes_csharp.shape}")
        print(f"Python codes shape: {codes.shape}")

        if codes_csharp.shape == codes.shape:
            max_diff = np.abs(codes_csharp - codes).max()
            mean_diff = np.abs(codes_csharp - codes).mean()
            are_identical = np.array_equal(codes_csharp, codes)

            print(f"Shapes match: ✓")
            print(f"Arrays identical: {'✓' if are_identical else '✗'}")
            print(f"Max absolute difference: {max_diff}")
            print(f"Mean absolute difference: {mean_diff}")

            if max_diff < 1e-5:
                print("✓ Results are virtually identical!")
            elif max_diff < 1.0:
                print("✓ Results are very close (minor floating-point differences)")
            else:
                print("⚠ Significant differences detected")
        else:
            print(f"✗ Shape mismatch!")
    except Exception as e:
        print(f"Error comparing codes: {e}")
else:
    print(f"C# codes file not found: {CODES_CSHARP_PATH}")

print("\n=== Comparison Complete ===")
print(f"C# output: output_csharp_mimi.wav")
print(f"Python output: {OUTPUT_PATH}")
print("Listen to both files to verify audio quality match!")
""";
    }

    /// <summary>
    /// Saves encoded codes tensor to a numpy-compatible file format.
    /// </summary>
    private static void SaveCodesToNumpy(Microsoft.ML.OnnxRuntime.Tensors.Tensor<long> codes, string outputPath)
    {
        var dims = codes.Dimensions.ToArray();
        var data = codes.ToArray();

        // Create a simple numpy-compatible file For proper numpy format, we'll write a basic .npy file
        using var fs = new FileStream(outputPath, FileMode.Create);
        using var writer = new BinaryWriter(fs);

        // Write numpy header (simplified version for int64)
        byte[] magic = { 0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59 }; // \x93NUMPY
        writer.Write(magic);
        writer.Write((byte)1); // major version
        writer.Write((byte)0); // minor version

        // Create header dict
        string descr = "'<i8'"; // little-endian int64
        string fortran_order = "False";
        string shape = $"({string.Join(", ", dims)},)";
        string header = $"{{'descr': {descr}, 'fortran_order': {fortran_order}, 'shape': {shape}, }}";

        // Pad header to multiple of 64 bytes (including length field)
        int headerLen = header.Length + 1; // +1 for newline
        int padding = (64 - ((headerLen + 10) % 64)) % 64; // 10 = magic(6) + version(2) + len(2)
        header += new string(' ', padding) + '\n';

        writer.Write((ushort)header.Length);
        writer.Write(System.Text.Encoding.ASCII.GetBytes(header));

        // Write data
        foreach (var value in data)
        {
            writer.Write(value);
        }

        Console.WriteLine($"Saved codes as numpy file: shape [{string.Join(", ", dims)}], dtype=int64");
    }

    /// <summary>
    /// Executes a Python script and captures the output.
    /// </summary>
    private static async Task ExecutePythonScript(string scriptPath)
    {
        try
        {
            var processStartInfo = new System.Diagnostics.ProcessStartInfo
            {
                FileName = "python",
                Arguments = scriptPath,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };

            using var process = new System.Diagnostics.Process { StartInfo = processStartInfo };

            var outputBuilder = new System.Text.StringBuilder();
            var errorBuilder = new System.Text.StringBuilder();

            process.OutputDataReceived += (sender, e) =>
            {
                if (e.Data != null)
                {
                    Console.WriteLine(e.Data);
                    outputBuilder.AppendLine(e.Data);
                }
            };

            process.ErrorDataReceived += (sender, e) =>
            {
                if (e.Data != null)
                {
                    Console.WriteLine($"ERROR: {e.Data}");
                    errorBuilder.AppendLine(e.Data);
                }
            };

            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            await process.WaitForExitAsync();

            if (process.ExitCode != 0)
            {
                Console.WriteLine($"\nPython script exited with code: {process.ExitCode}");
                Console.WriteLine("Make sure Python and required packages are installed:");
                Console.WriteLine("  pip install numpy onnxruntime soundfile librosa");
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\nFailed to execute Python script: {ex.Message}");
            Console.WriteLine("Make sure Python is installed and in your PATH");
            Console.WriteLine("Install required packages:");
            Console.WriteLine("  pip install numpy onnxruntime soundfile librosa");
        }
    }

    /// <summary>
    /// Main entry point for running examples.
    /// </summary>
    public static async Task Run(string[] args)
    {
        try
        {
            // Choose which example to run
            Console.WriteLine("Mimi Neural Audio Codec Examples");
            Console.WriteLine("=================================\n");

            // Run basic example await RunBasicExample();

            // Uncomment to run other examples: await RunCustomConfigExample(); await
            // RunDirectEncodeDecodeExample(); await RunOptimizedExample(); await
            // RunDecoderOnlyExample(); await RunModelComparisonExample();

            // Run Python comparison example Set executePython: true to automatically run the
            // generated Python script
            await RunPythonComparisonExample(executePython: false);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\nError: {ex.Message}");
            Console.WriteLine($"Stack trace: {ex.StackTrace}");
        }
    }
}