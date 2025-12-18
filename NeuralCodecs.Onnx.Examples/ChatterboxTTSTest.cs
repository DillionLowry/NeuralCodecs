using ChatterboxTTS;
using System;
using System.Diagnostics;
using System.IO;

namespace NeuralCodecs.Onnx.Examples
{
    /// <summary>
    /// Simple test runner for ChatterboxTTS generation.
    /// </summary>
    public static class ChatterboxTTSTest
    {
        /// <summary>
        /// Runs a simple generation test.
        /// </summary>
        /// <param name="modelCachePath">Path to cache/store models</param>
        /// <param name="referenceAudioPath">Path to reference audio WAV file (24kHz)</param>
        /// <param name="outputPath">Path for output WAV file</param>
        /// <param name="text">Text to synthesize</param>
        public static void RunTest(
            string modelCachePath = "./models",
            string? referenceAudioPath = null,
            string outputPath = "./output.wav",
            string text = "Hello, this is a test of the Chatterbox text to speech system.")
        {
            Console.WriteLine("=== ChatterboxTTS Generation Test ===");
            Console.WriteLine($"Model cache: {modelCachePath}");
            Console.WriteLine($"Reference audio: {referenceAudioPath ?? "(will create default)"}");
            Console.WriteLine($"Output: {outputPath}");
            Console.WriteLine($"Text: {text}");
            Console.WriteLine();

            // Ensure model cache directory exists
            Directory.CreateDirectory(modelCachePath);

            // Create reference audio if not provided
            if (string.IsNullOrEmpty(referenceAudioPath) || !File.Exists(referenceAudioPath))
            {
                referenceAudioPath = Path.Combine(modelCachePath, "reference.wav");
                if (!File.Exists(referenceAudioPath))
                {
                    Console.WriteLine("Creating default reference audio (1 second of noise)...");
                    CreateDefaultReferenceAudio(referenceAudioPath);
                }
            }

            var stopwatch = Stopwatch.StartNew();

            try
            {
                Console.WriteLine("Initializing ChatterboxTTS...");
                using var tts = new ChatterboxTTS.ChatterboxTTS(modelCachePath);

                var initTime = stopwatch.Elapsed;
                Console.WriteLine($"Model initialization took: {initTime.TotalSeconds:F2}s");
                stopwatch.Restart();

                Console.WriteLine("Generating speech...");
                tts.Generate(text, referenceAudioPath, outputPath, maxTokens: 512, repetitionPenalty: 1.2f);

                stopwatch.Stop();
                Console.WriteLine($"Generation took: {stopwatch.Elapsed.TotalSeconds:F2}s");

                if (File.Exists(outputPath))
                {
                    var fileInfo = new FileInfo(outputPath);
                    Console.WriteLine($"Output file size: {fileInfo.Length / 1024.0:F2} KB");
                    
                    // Calculate approximate audio duration (24kHz, 16-bit mono)
                    long dataBytes = fileInfo.Length - 44; // Subtract WAV header
                    double durationSeconds = dataBytes / (24000.0 * 2); // 24kHz * 2 bytes per sample
                    Console.WriteLine($"Approximate audio duration: {durationSeconds:F2}s");
                    
                    Console.WriteLine("=== Test completed successfully! ===");
                }
                else
                {
                    Console.WriteLine("ERROR: Output file was not created.");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"ERROR: {ex.Message}");
                Console.WriteLine(ex.StackTrace);
            }
        }

        /// <summary>
        /// Runs a quick validation test without actual generation.
        /// Useful for checking if models load correctly.
        /// </summary>
        public static void RunValidationTest(string modelCachePath = "./models")
        {
            Console.WriteLine("=== ChatterboxTTS Validation Test ===");
            Console.WriteLine($"Model cache: {modelCachePath}");
            Console.WriteLine();

            var stopwatch = Stopwatch.StartNew();

            try
            {
                Console.WriteLine("Initializing ChatterboxTTS...");
                using var tts = new ChatterboxTTS.ChatterboxTTS(modelCachePath);

                stopwatch.Stop();
                Console.WriteLine($"Model initialization took: {stopwatch.Elapsed.TotalSeconds:F2}s");
                Console.WriteLine("=== Validation passed! Models loaded successfully. ===");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"ERROR: {ex.Message}");
                Console.WriteLine(ex.StackTrace);
            }
        }

        private static void CreateDefaultReferenceAudio(string path)
        {
            var directory = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(directory))
            {
                Directory.CreateDirectory(directory);
            }

            // Create 1 second of low-level noise at 24kHz as default reference
            // Using noise instead of silence since some models may have issues with pure silence
            var audioData = new float[24000];
            var random = new Random(42); // Fixed seed for reproducibility
            
            for (int i = 0; i < audioData.Length; i++)
            {
                // Very low amplitude noise (-60dB to -50dB range)
                audioData[i] = (float)(random.NextDouble() * 0.002 - 0.001);
            }
            
            AudioHelper.SaveWav(path, audioData, 24000);
            Console.WriteLine($"Created reference audio: {path}");
        }

        /// <summary>
        /// Entry point for running the test directly.
        /// Usage: 
        ///   No args: Run full test with defaults
        ///   --validate: Run validation test only
        ///   modelPath [refAudio] [output] [text]: Run full test with custom parameters
        /// </summary>
        public static void Main(string[] args)
        {
            if (args.Length > 0 && args[0] == "--validate")
            {
                string modelPath = args.Length > 1 ? args[1] : "./models";
                RunValidationTest(modelPath);
                return;
            }

            string modelCachePath = args.Length > 0 ? args[0] : "./models";
            string? refAudio = args.Length > 1 ? args[1] : null;
            string output = args.Length > 2 ? args[2] : "./output.wav";
            string text = args.Length > 3 ? args[3] : "Hello, this is a test of the Chatterbox text to speech system.";

            RunTest(modelCachePath, refAudio, output, text);
        }
    }
}
