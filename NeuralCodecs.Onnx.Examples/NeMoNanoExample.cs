using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Example demonstrating the NeMo Nano audio codec for audio compression and reconstruction.
/// </summary>
public class NeMoNanoExample
{
    /// <summary>
    /// Runs the NeMo Nano codec example with encoder and decoder.
    /// </summary>
    public static async Task RunFullPipelineAsync(string? modelDirectory = null, string? inputAudioPath = null)
    {
        // Default paths for NeMo Nano models
        string encoderPath, decoderPath;
        if (modelDirectory != null)
        {
            encoderPath = Path.Combine(modelDirectory, "encoder.onnx");
            decoderPath = Path.Combine(modelDirectory, "decoder.onnx");
        }
        else
        {
            encoderPath = @"repos\NeuralCodecs_WIP\python_tools\nemo-nano-codec-22khz-0.6kbps-12.5fps-ONNX\encoder.onnx";
            decoderPath = @"repos\NeuralCodecs_WIP\python_tools\nemo-nano-codec-22khz-0.6kbps-12.5fps-ONNX\decoder.onnx";
        }
        inputAudioPath ??= @"repos\tab0_Speech_EARS_3_Clean.wav";

        await RunFullPipeline(encoderPath, decoderPath, inputAudioPath);
    }

    /// <summary>
    /// Internal implementation of the NeMo Nano codec pipeline.
    /// </summary>
    public static async Task RunFullPipeline(string encoderPath, string decoderPath, string inputAudioPath = @"repos\tab0_Speech_EARS_3_Clean.wav")
    {
        Console.WriteLine("========================================");
        Console.WriteLine("NeMo Nano Audio Codec - Full Pipeline");
        Console.WriteLine("========================================\n");

        // Paths to the ONNX models (update these to your actual paths)
        //var encoderPath = @"models\nemo-nano-ONNX\nano_codec_encoder.onnx";
        //var decoderPath = @"models\nemo-nano-ONNX\nano_codec_decoder.onnx";

        // Check if models exist
        if (!File.Exists(encoderPath))
        {
            Console.WriteLine($"Error: Encoder model not found at {encoderPath}");
            Console.WriteLine("Please update the path to your NeMo Nano encoder model.");
            return;
        }

        if (!File.Exists(decoderPath))
        {
            Console.WriteLine($"Error: Decoder model not found at {decoderPath}");
            Console.WriteLine("Please update the path to your NeMo Nano decoder model.");
            return;
        }

        try
        {
            // Initialize codec with both encoder and decoder
            // Note: Config is automatically set with proper values in constructor
            using var codec = new NeMoNano(encoderPath, decoderPath, useGpu: false);

            Console.WriteLine($"Configuration: {codec.Config}\n");

            // Display model metadata
            codec.GetModelMetadata();

            // Example 1: Process an audio file
            Console.WriteLine("\n========================================");
            Console.WriteLine("Example 1: Process Audio File");
            Console.WriteLine("========================================\n");

            //var inputAudioPath = @"F:\Audio\test_input.wav";
            var outputAudioPath = @"nemo_nano_test_reconstructed.wav";

            if (File.Exists(inputAudioPath))
            {
                await codec.ProcessAudioFileAsync(inputAudioPath, outputAudioPath, 22050);
                Console.WriteLine($"\n✓ Audio processing complete!");
                Console.WriteLine($"  Input: {inputAudioPath}");
                Console.WriteLine($"  Output: {outputAudioPath}");
            }
            else
            {
                Console.WriteLine($"Input audio file not found: {inputAudioPath}");
                Console.WriteLine("Please provide a test audio file or update the path.");
            }

            // Example 2: Process raw audio array
            Console.WriteLine("\n========================================");
            Console.WriteLine("Example 2: Process Raw Audio Array");
            Console.WriteLine("========================================\n");

            // Generate a test sine wave (1 second at 440 Hz)
            var sampleRate = 22050;
            var duration = 1.0;
            var frequency = 440.0;
            var testAudio = GenerateSineWave(frequency, duration, sampleRate);

            Console.WriteLine($"Generated test audio:");
            Console.WriteLine($"  Duration: {duration} seconds");
            Console.WriteLine($"  Frequency: {frequency} Hz");
            Console.WriteLine($"  Samples: {testAudio.Length}");

            // Encode
            Console.WriteLine("\nEncoding...");
            var (tokens, frameCount) = codec.EncodeAudio(testAudio);
            Console.WriteLine($"Encoded shape: [{string.Join(", ", tokens.Dimensions.ToArray())}]");
            Console.WriteLine($"Frame count: {frameCount}");

            // Decode
            Console.WriteLine("Decoding...");
            var reconstructed = codec.DecodeAudio(tokens, frameCount);
            Console.WriteLine($"Reconstructed samples: {reconstructed.Length}");

            // Calculate quality metrics
            var minLen = Math.Min(testAudio.Length, reconstructed.Length);
            var mse = CalculateMSE(testAudio, reconstructed, minLen);
            var snr = CalculateSNR(testAudio, reconstructed, minLen);

            Console.WriteLine($"\nQuality Metrics:");
            Console.WriteLine($"  MSE: {mse:E6}");
            Console.WriteLine($"  SNR: {snr:F2} dB");

            Console.WriteLine("\n✓ Example completed successfully!");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\nError: {ex.Message}");
            Console.WriteLine($"Stack trace: {ex.StackTrace}");
        }
    }

    /// <summary>
    /// Runs a decoder-only example (useful for playback scenarios).
    /// </summary>
    public static void RunDecoderOnly()
    {
        Console.WriteLine("========================================");
        Console.WriteLine("NeMo Nano Audio Codec - Decoder Only");
        Console.WriteLine("========================================\n");

        var decoderPath = @"models\nemo-nano-ONNX\nano_codec_decoder.onnx";

        if (!File.Exists(decoderPath))
        {
            Console.WriteLine($"Error: Decoder model not found at {decoderPath}");
            return;
        }

        try
        {
            // Initialize decoder-only codec
            using var codec = new NeMoNano(decoderPath, useGpu: false);

            codec.GetModelMetadata();
            Console.WriteLine($"\nConfiguration: {codec.Config}");
            Console.WriteLine("\n✓ Decoder-only codec initialized successfully!");
            Console.WriteLine("  Ready to decode pre-encoded tokens.");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\nError: {ex.Message}");
        }
    }

    /// <summary>
    /// Generates a sine wave for testing.
    /// </summary>
    private static float[] GenerateSineWave(double frequency, double duration, int sampleRate)
    {
        var numSamples = (int)(duration * sampleRate);
        var audio = new float[numSamples];

        for (int i = 0; i < numSamples; i++)
        {
            var t = i / (double)sampleRate;
            audio[i] = (float)(Math.Sin(2 * Math.PI * frequency * t));
        }

        return audio;
    }

    /// <summary>
    /// Calculates Mean Squared Error between two signals.
    /// </summary>
    private static double CalculateMSE(float[] signal1, float[] signal2, int length)
    {
        double sum = 0;
        for (int i = 0; i < length; i++)
        {
            var diff = signal1[i] - signal2[i];
            sum += diff * diff;
        }
        return sum / length;
    }

    /// <summary>
    /// Calculates Signal-to-Noise Ratio in dB.
    /// </summary>
    private static double CalculateSNR(float[] signal, float[] reconstructed, int length)
    {
        double signalPower = 0;
        double noisePower = 0;

        for (int i = 0; i < length; i++)
        {
            signalPower += signal[i] * signal[i];
            var noise = signal[i] - reconstructed[i];
            noisePower += noise * noise;
        }

        signalPower /= length;
        noisePower /= length;

        if (noisePower == 0) return double.PositiveInfinity;

        return 10 * Math.Log10(signalPower / noisePower);
    }
}