using NAudio.Wave;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

namespace NeuralCodecs.Onnx.Examples;

internal class Program
{
    static async Task<int> Main(string[] args)
    {
        string[] options = ["", "_bnb4", "_fp16", "_int8", "_q4", "_q4f16", "_quantized", "_uint8"];
        // Use correct paths relative to the repo root
        string modelsDir = "models\\SNAC\\snac_24khz-ONNX\\onnx";
        string encoderPath = Path.Combine(modelsDir, $"encoder_model{options[5]}.onnx");
        string decoderPath = Path.Combine(modelsDir, $"decoder_model{options[5]}.onnx");
        string inputPath = @"repos\snaconnx\audio_samples\harvard.wav"; //en_sample_24khz
        string outputPath = "output_reconstructed.wav";
        int sampleRate = 24000;
        bool useGpu = true;

        //string orpheusModelPath = @"models\Fhrozen-orpheus-3b-0.1-ft-ONNX\cuda_bf16"; //Path.Combine(@"models\onnx-community-orpheus-3b-0.1-ft-ONNX\", $"model{options[4]}.onnx");
        //models\Prince1-OrpheusTTS-ONNX
        string orpheusModelPath = @"models\Prince1-orpheus_3b_0.1_ft_16bit\onnx-int4";//@"models\Prince1-OrpheusTTS-ONNX";
        return await DemoOrpheusFullPipelineAsync(orpheusModelPath, decoderPath, useGpu);
        return await SnacEncodeDecodeAsync(encoderPath, decoderPath, inputPath, outputPath, useGpu, sampleRate);

    }
    private static async Task<int> SnacEncodeDecodeAsync(string encoderPath, string decoderPath,
    string inputPath, string outputPath, bool useGpu, int sampleRate)
    {
        try
        {
            Console.WriteLine($"Encoder: {encoderPath}");
            Console.WriteLine($"Decoder: {decoderPath}");
            Console.WriteLine($"Input: {inputPath}");
            Console.WriteLine($"Sample Rate: {sampleRate}Hz");
            Console.WriteLine($"GPU Acceleration: {(useGpu ? "Enabled" : "Disabled")}");
            Console.WriteLine();

            // Validate input files
            if (!File.Exists(encoderPath))
                throw new FileNotFoundException($"Encoder model not found: {encoderPath}");

            if (!File.Exists(decoderPath))
                throw new FileNotFoundException($"Decoder model not found: {decoderPath}");

            if (!File.Exists(inputPath))
                throw new FileNotFoundException($"Input audio file not found: {inputPath}");

            // Initialize processor
            SNAC processor = new SNAC(encoderPath, decoderPath, useGpu);

            // Display model metadata
            processor.GetModelMetadata();

            // Process audio
            Console.WriteLine("\nProcessing audio...");
            //var (reconstructedAudio, codes) = await _processor.ProcessAudioFileAsync(inputPath, outputPath, sampleRate);
            var reconstructedAudio = await processor.ProcessAudioFileAsync(inputPath, outputPath, sampleRate);

            Console.WriteLine($"\nProcessing completed successfully!");
            Console.WriteLine($"Reconstructed audio saved to: {outputPath}");
            // Console.WriteLine($"Original audio length: {reconstructedAudio.Length} samples");

            return 0;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Processing error: {ex.Message}");
            return 1;
        }
    }




    /// <summary>
    /// Demonstrates the complete Orpheus TTS pipeline (text -> audio).
    /// This is the full end-to-end implementation combining Orpheus LLM and SNAC decoder.
    /// </summary>
    private static async Task<int> DemoOrpheusFullPipelineAsync(string orpheusModelPath, string snacDecoderPath, bool useGpu)
    {
        try
        {
            Console.WriteLine("=== ORPHEUS TTS FULL PIPELINE DEMO ===\n");
            Console.WriteLine("This demo shows the complete text-to-speech pipeline:");
            Console.WriteLine("  1. Text input");
            Console.WriteLine("  2. Orpheus Llama-3B generates audio tokens");
            Console.WriteLine("  3. SNAC decoder converts tokens to audio");
            Console.WriteLine("  4. Audio output\n");

            // Check if model directories exist
            if (!Directory.Exists(orpheusModelPath))
            {
                Console.WriteLine($"Orpheus model not found at: {orpheusModelPath}");
                Console.WriteLine("Please download an Orpheus ONNX model and update the path.");
                Console.WriteLine("See: https://github.com/canopyai/Orpheus-TTS");
                return 1;
            }

            if (!File.Exists(snacDecoderPath))
            {
                Console.WriteLine($"SNAC decoder not found at: {snacDecoderPath}");
                Console.WriteLine("Please ensure you have the SNAC decoder ONNX model.");
                return 1;
            }

            // Initialize pipeline
            using var pipeline = new Orpheus(orpheusModelPath, snacDecoderPath, useGpu);

            // Demo 1: Basic text-to-speech
            Console.WriteLine("Demo 1: Basic Text-to-Speech");
            Console.WriteLine("-----------------------------");
            //string text1 = "Hello, this is Orpheus text to speech. It uses neural audio codecs for high-quality speech synthesis.";
            string text1 = File.ReadAllText(@"C:\Users\user\Documents\audio_gen_delete.txt");

            var options1 = new OrpheusConfig.GenerationOptions
            {
                Voice = OrpheusConfig.Voices.Tara,
                //Temperature = 0.8f,
                TopP = 0.95f,
                //RepetitionPenalty = 1.1f,
                MaxLength = 4000,
                ////TopK = 40
                //MaxLength = 131072,
                RepetitionPenalty = 1.2f,
                Temperature = 0.8f,
                TopK = 40
            };
            //var audioWarmup = pipeline.GenerateSpeech("warmup this is a warmup", options1);
            var audio = pipeline.GenerateSpeech(text1, options1);
            await SaveAudioAsync("orpheus_basic.wav", audio, 24000, 0);// (int)Math.Ceiling(24000 * 1.5));

            options1.Temperature = 1.0f;
            audio = pipeline.GenerateSpeech(text1, options1);
            await SaveAudioAsync("orpheus_basic_textdelete2.wav", audio, 24000, 0);// (int)Math.Ceiling(24000 * 1.5));


            // decent for int4:
            options1.Temperature = 0.8f;
            options1.TopP = 0.95f;
            audio = pipeline.GenerateSpeech(text1, options1);
            await SaveAudioAsync("orpheus_basic_textdelete3.wav", audio, 24000, 0);// (int)Math.Ceiling(24000 * 1.5));


            // BEST for int4, max length around 8-10 seconds:
            options1.TopP = 0.9f;
            options1.Temperature = 0.8f;
            options1.TopK = 40;
            options1.RepetitionPenalty = 1.2f;
            audio = pipeline.GenerateSpeech(text1, options1);
            await SaveAudioAsync("orpheus_basic_textdelete4.wav", audio, 24000, 0);

            // decent for int4:
            options1.TopP = 0.9f;
            options1.Temperature = 1.1f;
            options1.TopK = 40;
            options1.RepetitionPenalty = 1.3f;
            audio = pipeline.GenerateSpeech(text1, options1);
            await SaveAudioAsync("orpheus_basic_textdelete5.wav", audio, 24000, 0);

            string text1_2 = @"Orpheus is a state-of-the-art text-to-speech system.
                    It uses neural audio codecs for high-quality speech synthesis.
                    The system can generate expressive and natural-sounding speech.";

            //await pipeline.GenerateSpeechToFileAsync(text1_2, "orpheus_basic_long.wav", options1);
            //return 1;

            //// Demo 2: Different voices
            //Console.WriteLine("\nDemo 2: Different Voices");
            //Console.WriteLine("------------------------");
            //string text2 = "Each voice has its own unique character.";

            //foreach (var voice in new[] { OrpheusConfig.Voices.Leo, OrpheusConfig.Voices.Jess })
            //{
            //    Console.WriteLine($"\nGenerating with voice: {voice}");
            //    var voiceOptions = new OrpheusConfig.GenerationOptions { Voice = voice };
            //    await pipeline.GenerateSpeechToFileAsync(text2, $"orpheus_voice_{voice}.wav", voiceOptions);
            //}

            // Demo 3: Emotive speech
            Console.WriteLine("\nDemo 3: Emotive Speech");
            Console.WriteLine("----------------------");
            string text3 = Orpheus.AddEmotiveTag(
                "That was really funny",
                OrpheusConfig.EmotiveTags.Laugh,
                -1);

            Console.WriteLine($"Text with emotive tag: {text3}");
            await GenerateSpeechToFileAsync(pipeline, text3, new OrpheusConfig.GenerationOptions(), "orpheus_emotive.wav");

            //// Demo 4: Streaming TTS
            //Console.WriteLine("\nDemo 4: Streaming Text-to-Speech");
            //Console.WriteLine("---------------------------------");
            //string text4 = "Streaming allows for real-time audio generation.";

            //var audioSamples = new List<float>();
            //int chunkCount = 0;

            //await foreach (var sample in pipeline.GenerateSpeechStreamAsync(text4))
            //{
            //    audioSamples.Add(sample);

            //    // Show progress every 24000 samples (1 second of audio)
            //    if (audioSamples.Count % 24000 == 0)
            //    {
            //        chunkCount++;
            //        Console.WriteLine($"  Streamed {chunkCount} seconds of audio...");
            //    }
            //}

            //// Save the streamed audio (will need to access the SNAC processor directly)
            //Console.WriteLine("Saving streamed audio...");
            //Console.WriteLine($"Streaming completed: {audioSamples.Count} samples");

            //// Demo 5: Long-form text
            //Console.WriteLine("\nDemo 5: Long-Form Text");
            //Console.WriteLine("----------------------");
            //string longText = @"Orpheus is a state-of-the-art text-to-speech system.
            //        It uses neural audio codecs for high-quality speech synthesis.
            //        The system can generate expressive and natural-sounding speech.";

            //await pipeline.GenerateLongFormSpeechAsync(longText, "orpheus_longform.wav");

            //// Demo 6: Fast generation settings
            //Console.WriteLine("\nDemo 6: Fast Generation");
            //Console.WriteLine("----------------------");
            //string text6 = "This is generated with fast settings for lower latency.";
            //await pipeline.GenerateSpeechToFileAsync(
            //    text6,
            //    "orpheus_fast.wav",
            //    OrpheusConfig.GenerationOptions.Fast);

            //// Demo 7: High-quality generation settings
            //Console.WriteLine("\nDemo 7: High-Quality Generation");
            //Console.WriteLine("-------------------------------");
            //string text7 = "This is generated with high-quality settings for best results.";
            //await pipeline.GenerateSpeechToFileAsync(
            //    text7,
            //    "orpheus_highquality.wav",
            //    OrpheusConfig.GenerationOptions.HighQuality);

            //// Show available options
            //Console.WriteLine("\n=== Available Options ===");
            //Console.WriteLine($"Voices: {string.Join(", ", Orpheus.GetAvailableVoices())}");
            //Console.WriteLine($"Emotive Tags: {string.Join(", ", Orpheus.GetAvailableEmotiveTags())}");

            //Console.WriteLine("\n=== ORPHEUS TTS FULL PIPELINE DEMO COMPLETED ===\n");
            //Console.WriteLine("Generated files:");
            //Console.WriteLine("  - orpheus_basic.wav");
            //Console.WriteLine("  - orpheus_voice_*.wav");
            //Console.WriteLine("  - orpheus_emotive.wav");
            //Console.WriteLine("  - orpheus_streaming.wav");
            //Console.WriteLine("  - orpheus_longform.wav");
            //Console.WriteLine("  - orpheus_fast.wav");
            //Console.WriteLine("  - orpheus_highquality.wav");

            return 0;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Orpheus pipeline error: {ex.Message}");
            Console.WriteLine($"Stack trace: {ex.StackTrace}");
            return 1;
        }
    }

    public static async Task GenerateSpeechToFileAsync(Orpheus model, string text, OrpheusConfig.GenerationOptions options, string outputPath)
    {
        var audio = model.GenerateSpeech(text, options);
        await SaveAudioAsync(outputPath, audio, 24000, 0);
    }

    /// <summary>
    /// Saves audio data to a WAV file.
    /// </summary>
    /// <param name="filePath">Output file path</param>
    /// <param name="audio">Audio data</param>
    /// <param name="sampleRate">Sample rate</param>
    private static async Task SaveAudioAsync(string filePath, float[] audio, int sampleRate, int bufferSize = 0)
    {
        await Task.Run(() =>
        {
            var waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, 1);

            using var writer = new WaveFileWriter(filePath, waveFormat);
            writer.WriteSamples(audio, bufferSize, audio.Length);
        });
    }
}
