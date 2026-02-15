using NAudio.Wave;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Onnx.WIP.qwen3;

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

        string orpheusModelPath = @"models\Orpheus\Prince1-OrpheusTTS-ONNX"; //Path.Combine(@"models\onnx-community-orpheus-3b-0.1-ft-ONNX\", $"model{options[4]}.onnx");
                                                                                //models\Prince1-OrpheusTTS-ONNX
                                                                                //string orpheusModelPath = @"models\Prince1-orpheus_3b_0.1_ft_16bit\onnx-int4";//@"models\Prince1-OrpheusTTS-ONNX";
                                                                                //ChatterboxTTSGLMExample();
                                                                                //        return 1;

        //var lTok = Qwen3TTS.BpeTokenizer.Create(new Qwen3TTS.TokenizerConfig
        //{
        //    MergesPath = @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\models\Qwen3-TTS-12Hz-0.6B-Base\merges.txt",
        //    VocabPath = @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\models\Qwen3-TTS-12Hz-0.6B-Base\vocab.json",
        //    TokenizerConfigPath = @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\models\Qwen3-TTS-12Hz-0.6B-Base\tokenizer_config.json"
        //});

        //var rustTok = new Qwen3TTS.DllApi(@"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\qwen3_tts_rust.dll");

        //var testSentences = new List<string>()
        //{
        //    "Hello, this is a test of the Qwen3 TTS system.",
        //    "The quick brown fox jumps over the lazy dog.",
        //    "Pack my box with five dozen liquor jugs.",
        //    "How vexingly quick daft zebras jump!",
        //    "Sphinx of black quartz judge my vow."
        //};

        //var longSentences = new List<string>()
        //{
        //    "Orpheus is a state-of-the-art text-to-speech system. It uses neural audio codecs for high-quality speech synthesis. The system can generate expressive and natural-sounding speech.",
        //    "In a village of La Mancha, the name of which I have no desire to call to mind, there lived not long since one of those gentlemen that keep a lance in the lance-rack, an old buckler, a lean hack, and a greyhound for coursing."

        //};

        //foreach (var sentence in testSentences)
        //{
        //    var encodedL = lTok.Encode(sentence);
        //    var encodedR = rustTok.EncodeTokenizer(rustTok.CreateTokenizer(
        //        @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\models\Qwen3-TTS-12Hz-0.6B-Base\vocab.json",
        //        @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\models\Qwen3-TTS-12Hz-0.6B-Base\merges.txt",
        //        @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\models\Qwen3-TTS-12Hz-0.6B-Base\tokenizer_config.json"),
        //        sentence);

        //    Console.WriteLine($"\nSentence: {sentence}");
        //    Console.WriteLine("Local Tokenizer: " + string.Join(", ", encodedL));
        //    Console.WriteLine("Rust Tokenizer: " + string.Join(", ", encodedR.Cast<long>()));
        //}



        //Qwen3TTSManagedExample.Main([]);
        Qwen3TtsProg.Main(new string[] { });
        return 1;
        await ChatterboxExample.RunBasicInference();
        //await ChatterboxTurboExample.RunAllAsync(args);
        return 1;
        //ChatterboxTTSTest.RunTest(
        //    modelCachePath: @"models\chatterbox-ONNX",
        //    referenceAudioPath: null,
        //    outputPath: @"chatterbox_output.wav",
        //    text: "Hello, this is a test of the Chatterbox text to speech system."
        //);

        var outemodelPath = @"models\OuteTTS\Llama-OuteTTS-1.0-1B-ONNX";
        var outedecoderPath = @"models\OuteTTS\DAC-speech-v1.0-ONNX\onnx\decoder_model.onnx";
        await DemoOrpheusFullPipelineAsync(orpheusModelPath, decoderPath, useGpu);

        //await NeuTTSExample.RunExamples();
        //return 1;
        //Maya1Example.MultiModelPerformanceTest();
        //var mayaModelPath = @"models\maya1\cuda-onnx\maya1-cuda-fp16-genai";
        //Maya1Example.RunBasicGeneration(mayaModelPath);
        //Maya1Example.RunPerformanceTest(mayaModelPath);
        return 1;
        //return 0;
        // Run OuteTTS test
        Console.WriteLine("=== Testing OuteTTS Implementation ===");
        //OuteTTSCustomGeneratorExample.RunSimpleExample(outemodelPath, outedecoderPath);
        await OuteTTSBatchExample.RegularGenerationExample();
        await OuteTTSBatchExample.ChunkedGenerationExample();
        //await OuteTTSBatchExample.BatchGenerationExample();
        ////await OuteTTSBatchExample.ComparisonExample();
        //await OuteTTSBatchExample.CustomBatchSizeExample();

        await OuteTTSExample.RunBasicGenerationAsync();

        //OuteTTSCustomGeneratorExample.RunSimpleExample(outemodelPath, outedecoderPath, "Sphinx of black quartz judge my vow.");
        //await OuteTTSExample.RunBasicGenerationAsync("Sphinx of black quartz judge my vow.");

        //OuteTTSCustomGeneratorExample.RunSimpleExample(outemodelPath, outedecoderPath, "Pack my box with five dozen liquor jugs.");
        // await OuteTTSExample.RunBasicGenerationAsync("Pack my box with five dozen liquor jugs.");

        //OuteTTSCustomGeneratorExample.RunSimpleExample(outemodelPath, outedecoderPath, "The quick brown fox jumps over the lazy dog.");
        //await OuteTTSExample.RunBasicGenerationAsync("The quick brown fox jumps over the lazy dog.");

        //OuteTTSCustomGeneratorExample.RunSimpleExample(outemodelPath, outedecoderPath, "How vexingly quick daft zebras jump!");

        //OuteTTSCustomGeneratorExample.RunExample(@"models\OuteTTS\Llama-OuteTTS-1.0-1B-ONNX", @"models\OuteTTS\DAC-speech-v1.0-ONNX\onnx\decoder_model.onnx", @"models\OuteTTS\Llama-OuteTTS-1.0-1B-ONNX\en-female-1-neutral.json");

        //await OuteTTSExample.RunCustomSpeakerAsync();
        //await OuteTTSExample.RunPromptFormattingTestAsync();
        //Console.WriteLine("=== OuteTTS Test Complete ===");
        //return 0;
        // Use the new bypass-padding models with dynamic shape support
        await NeMoNanoExample.RunFullPipeline(
            @"repos\NeuralCodecs_WIP\python_tools\nemo-nano-codec-22khz-0.6kbps-12.5fps-ONNX\encoder.onnx",
            @"repos\NeuralCodecs_WIP\python_tools\nemo-nano-codec-22khz-0.6kbps-12.5fps-ONNX\decoder.onnx");
        //await MimiExample.RunPythonComparisonExample(executePython: true);
        //await TestDAC();
        //return 1;
        await DemoOrpheusFullPipelineAsync(orpheusModelPath, decoderPath, useGpu);
        return await SnacEncodeDecodeAsync(encoderPath, decoderPath, inputPath, outputPath, useGpu, sampleRate);

    }
    public static void ChatterboxTTSGLMExample()
    {
        string modelPath = @"models\chatterbox-ONNX"; //Path.Combine(@"models\onnx-community-orpheus-3b-0.1-ft-ONNX\", $"model{options[4]}.onnx");
        using var chatterbox = new ChatterboxTTS(modelPath);
        var options = ChatterboxConfig.GenerationOptions.HighQuality;
        string text = "Hello, this is a test of the Chatterbox text to speech system.";
        chatterbox.Generate(text, @"models\chatterbox-ONNX\default_voice.wav", "chatter-TTS-output.wav");
        //Console.WriteLine($"Audio generated: {audioSamples.Length} samples");
        //Console.WriteLine($"Duration: {audioSamples.Length / (double)24000:F2} seconds");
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
            SNAC processor = new SNAC(encoderPath, decoderPath, null, useGpu);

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

 static async Task TestDAC()
    {
        Console.WriteLine("=== DAC (Descript Audio Codec) Test ===");
        Console.WriteLine();
        
        // DAC model paths (adjust these paths as needed)
        var encoderPath = @"models\dac_16khz-ONNX\onnx\encoder_model.onnx";
        var decoderPath = @"models\dac_16khz-ONNX\onnx\decoder_model.onnx";
        
        // Check if model files exist
        if (!File.Exists(encoderPath))
        {
            Console.WriteLine($"❌ DAC encoder not found: {encoderPath}");
            Console.WriteLine("Please ensure the DAC model files are available.");
            return;
        }
        
        if (!File.Exists(decoderPath))
        {
            Console.WriteLine($"❌ DAC decoder not found: {decoderPath}");
            Console.WriteLine("Please ensure the DAC model files are available.");
            return;
        }
        
        try
        {
            Console.WriteLine("🔄 Loading DAC models...");
            
            // Test DAC configuration
            var config = DACConfig.DAC16kHz;
            Console.WriteLine($"✅ DAC Configuration loaded:");
            Console.WriteLine($"   Sample Rate: {config.SampleRate}Hz");
            Console.WriteLine($"   Codebooks: {config.NumCodebooks}");
            Console.WriteLine($"   Codebook Size: {config.CodebookSize}");
            Console.WriteLine($"   Codebook Dimension: {config.CodebookDim}");
            Console.WriteLine();
            
            // Initialize DAC
            using var dac = new DAC(encoderPath, decoderPath, config, useGpu: false);
            Console.WriteLine("✅ DAC models loaded successfully!");
            
            // Display model metadata
            dac.GetModelMetadata();
            Console.WriteLine();
            
            // Test with synthetic audio data
            Console.WriteLine("🧪 Testing with synthetic audio data...");
            var testAudio = GenerateSineWave(config.SampleRate, 2.0f, 44000); // 2 second 440Hz sine wave
            Console.WriteLine($"   Generated sine wave: {testAudio.Length} samples at {config.SampleRate}Hz");
            
            // Test encoding
            Console.WriteLine("🔄 Testing encoding...");
            var encodeStart = DateTime.UtcNow;
            var codes = dac.EncodeAudio(testAudio);
            var encodeTime = DateTime.UtcNow - encodeStart;
            
            Console.WriteLine($"✅ Encoding completed in {encodeTime.TotalMilliseconds:F1}ms");
            Console.WriteLine($"   Encoded shape: {string.Join("x", codes.Dimensions.ToArray())}");
            
            // Test decoding
            Console.WriteLine("🔄 Testing decoding...");
            var decodeStart = DateTime.UtcNow;
            var reconstructed = dac.DecodeAudio(codes).ToArray();
            var decodeTime = DateTime.UtcNow - decodeStart;
            
            Console.WriteLine($"✅ Decoding completed in {decodeTime.TotalMilliseconds:F1}ms");
            Console.WriteLine($"   Reconstructed length: {reconstructed.Length} samples");
            
            // Test optimized binding methods
            Console.WriteLine("🔄 Testing optimized IO binding...");
            var bindingStart = DateTime.UtcNow;
            var codesBinding = dac.EncodeAudioWithBinding(testAudio);
            var reconstructedBinding = dac.DecodeAudioWithBinding(codesBinding);
            var bindingTime = DateTime.UtcNow - bindingStart;
            
            Console.WriteLine($"✅ IO Binding completed in {bindingTime.TotalMilliseconds:F1}ms");
            Console.WriteLine($"   Binding reconstructed length: {reconstructedBinding.Length} samples");
            
            // Cleanup
            foreach (var ortValue in codesBinding)
            {
                ortValue?.Dispose();
            }
            
            Console.WriteLine();
            Console.WriteLine("🎉 All DAC tests passed! Codec is working correctly.");
            
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ DAC test failed: {ex.Message}");
            if (ex.InnerException != null)
            {
                Console.WriteLine($"   Inner exception: {ex.InnerException.Message}");
            }
            Console.WriteLine();
            Console.WriteLine("Stack trace:");
            Console.WriteLine(ex.StackTrace);
        }
    }

    public static float[] GenerateSineWave(double frequency, double durationSeconds, int sampleRate)
    {
        int sampleCount = (int)(durationSeconds * sampleRate);
        float[] samples = new float[sampleCount];
        double increment = 2.0 * Math.PI * frequency / sampleRate;
        for (int i = 0; i < sampleCount; i++)
        {
            samples[i] = (float)Math.Sin(i * increment);
        }
        return samples;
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
            string text1 = "Hello, this is Orpheus text to speech. It uses neural audio codecs for high-quality speech synthesis.";
            //string text1 = File.ReadAllText(@"C:\Users\user\Documents\audio_gen_delete.txt");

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
            //var audio = pipeline.GenerateSpeech(text1, options1);
            //await SaveAudioAsync($"orpheus_basic_{Guid.NewGuid()}.wav", audio, 24000, 0);// (int)Math.Ceiling(24000 * 1.5));
            await GenerateSpeechToFileAsync(pipeline, text1, options1, $"orpheus_basic_{Guid.NewGuid()}.wav");

            //options1.Temperature = 1.0f;
            //audio = pipeline.GenerateSpeech(text1, options1);
            //await SaveAudioAsync($"orpheus_basic_{Guid.NewGuid()}.wav", audio, 24000, 0);// (int)Math.Ceiling(24000 * 1.5));


            //// decent for int4:
            //options1.Temperature = 0.8f;
            //options1.TopP = 0.95f;
            //audio = pipeline.GenerateSpeech(text1, options1);
            //await SaveAudioAsync("orpheus_basic_textdelete3.wav", audio, 24000, 0);// (int)Math.Ceiling(24000 * 1.5));


            //// BEST for int4, max length around 8-10 seconds:
            //options1.TopP = 0.9f;
            //options1.Temperature = 0.8f;
            //options1.TopK = 40;
            //options1.RepetitionPenalty = 1.2f;
            //audio = pipeline.GenerateSpeech(text1, options1);
            //await SaveAudioAsync("orpheus_basic_textdelete4.wav", audio, 24000, 0);

            //// decent for int4:
            //options1.TopP = 0.9f;
            //options1.Temperature = 1.1f;
            //options1.TopK = 40;
            //options1.RepetitionPenalty = 1.3f;
            //audio = pipeline.GenerateSpeech(text1, options1);
            //await SaveAudioAsync("orpheus_basic_textdelete5.wav", audio, 24000, 0);

            string text1_2 = @"Orpheus is a state-of-the-art text-to-speech system. It uses neural audio codecs for high-quality speech synthesis. The system can generate expressive and natural-sounding speech.";

            await GenerateSpeechToFileAsync(pipeline, text1_2, options1, $"orpheus_basic_long_{Guid.NewGuid()}.wav");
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
            string text3b = $"That was really funny {OrpheusConfig.EmotiveTags.Laugh}";
            Console.WriteLine($"Text with emotive tag: {text3}");
            await GenerateSpeechToFileAsync(pipeline, text3b, new OrpheusConfig.GenerationOptions(), $"orpheus_emotive_{Guid.NewGuid()}.wav");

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
        var timeStart = DateTime.UtcNow;
        var audio = model.GenerateSpeech(text, options);
        var timeEnd = DateTime.UtcNow;
        Console.WriteLine($"Generated {audio.Length} samples in {(timeEnd - timeStart).TotalSeconds:F2} seconds. Real-time factor: {(timeEnd - timeStart).TotalSeconds / (audio.Length / 24000f):F2}");
        
        await SaveAudioAsync(outputPath, audio, 24000, 0);
    }

    public static async Task TestOuteTTSAsync()
    {
        //string modelPath = @"models\OuteTTS-ONNX"; //Path.Combine(@"models\onnx-community-orpheus-3b-0.1-ft-ONNX\", $"model{options[4]}.onnx");
        //models\Prince1-OrpheusTTS-ONNX
        //string orpheusModelPath = @"models\Prince1-orpheus_3b_0.1_ft_16bit\onnx-int4";//@"models\Prince1-OrpheusTTS-ONNX";

       // var audio = await OuteTTSExample.RunBasicGenerationAsync();
        //Console.WriteLine($"Generated audio length: {audio.Length} samples");
        Console.WriteLine("Saving output to outetts_basic.wav");
        //await SaveAudioAsync("outetts_basic.wav", audio, 24000, 0);// (int)Math.Ceiling(24000 * 1.5));
        Console.WriteLine("Audio saved successfully.");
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
