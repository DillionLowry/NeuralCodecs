using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Onnx.Models.NeuTTS;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Examples
{
    /// <summary>
    /// Example program demonstrating the usage of NeuTTS and NeuCodec models
    /// for text-to-speech synthesis with voice cloning capabilities.
    /// </summary>
    public class NeuTTSExample
    {
        public static async Task RunExamples()
        {
            try
            {
                Console.WriteLine("=== NeuTTS + NeuCodec Example ===");
                Console.WriteLine();


                // fp32-olive-opt is the same as the official onnx hf mod el

                // Configuration - Using real samples from neutts-source
                //var ttsModelPath = @"models\NeuTTS\neutts-cuda-fp32-olive-opt";
                var ttsModelPath = @"models\NeuTTS\neutts-air-onnx";
                var codecModelPath = @"models\NeuCodec\neucodec-onnx-decoder-int8\model.onnx";

                // First, demonstrate reference loading
                //DemonstrateReferenceLoading();

                // Load reference codes and text from samples
                // Note: Run 'python scripts/convert_samples.py' first to generate JSON files
                long[] referenceCodes;
                string referenceText;

                try
                {
                    referenceCodes = NeuTTSModel.LoadReferenceCodes(@"repos\snaconnx\samples\dave.json");
                    referenceText = File.ReadAllText(@"repos\snaconnx\samples\dave.txt");
                    Console.WriteLine($"✓ Loaded reference: {referenceCodes.Length} codes");
                    Console.WriteLine();
                }
                catch (FileNotFoundException)
                {
                    Console.WriteLine("ERROR: Reference files not found!");
                    Console.WriteLine("Please run: python scripts/convert_samples.py");
                    Console.WriteLine("This will convert the .pt files to JSON format.");
                    Console.WriteLine();
                    Console.WriteLine("Press any key to exit...");
                    Console.ReadKey();
                    return;
                }

                var targetText = "Welcome to Neural TTS with voice cloning. This technology allows us to synthesize speech in different voices.";

                //TTSDiagnostics.DiagnosePerformance(ttsModelPath, codecModelPath, referenceCodes, referenceText, targetText);

                // Example 1: Basic TTS synthesis
                Console.WriteLine("1. Basic TTS Synthesis");
                var paths = new[]
                {
                    //@"models\NeuTTS\neutts-air-onnx\model_optimized\ort_basic",
                   //@"models\NeuTTS\neutts-air-onnx\model_optimized\ort_extended",
                    //@"models\NeuTTS\neutts-air-onnx\model_optimized\slim",
                    //@"models\NeuTTS\neutts-air-onnx\model_optimized\quant_dynamic_int8",
                    //@"models\NeuTTS\neutts-onnx-genai",
                    @"models\NeuTTS\neutts-onnx-genai-fp16",
                    //@"models\NeuTTS\neutts-onnx-genai-fp16",
                    //@"models\NeuTTS\neutts-air-onnx-slim",
                    //@"models\NeuTTS\neutts-onnx-genai-bfp16_onnx117"
                };
                //foreach (var path in paths)
                //{
                //    try
                //    {
                //        await BasicTTSExampleFp16(path, codecModelPath, targetText, referenceCodes, referenceText, tag: path?.Split(Path.DirectorySeparatorChar).Last() ?? "");
                //    }
                //    catch (Exception ex)
                //    {
                //        Console.WriteLine($"Basic TTS Synthesis failed for {path}: {ex}");
                //    }
                //}
                //return;
                try
                {
                    await BasicTTSExample(ttsModelPath, codecModelPath, targetText, referenceCodes, referenceText);
                    Console.WriteLine("Basic Synthesis Complete");
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Basic TTS Synthesis failed: {ex}");

                }
                //return;
                //await BasicTTSExample(@"models\NeuTTS\neutts-onnx-genai-fp16", codecModelPath, targetText, referenceCodes, referenceText);




                //Example 2: Streaming synthesis
                //Console.WriteLine("2. Streaming TTS Synthesis");
                //await StreamingTTSExample(ttsModelPath, codecModelPath, targetText, referenceCodes, referenceText);
                //Console.WriteLine();

                // Example 3: Batch processing
                Console.WriteLine("3. Batch Processing Example");
                //await BatchProcessingExample(ttsModelPath, codecModelPath, referenceCodes, referenceText);
                Console.WriteLine();

                //// Example 4: Model information
                //Console.WriteLine("4. Model Information");
                //DisplayModelInfo(ttsModelPath, codecModelPath);
                //Console.WriteLine();

                // Example 5: Advanced configuration
                Console.WriteLine("5. Advanced Configuration Example");
                //await AdvancedConfigExample(ttsModelPath, codecModelPath, targetText, referenceCodes, referenceText);

                Console.WriteLine("All examples completed successfully!");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Error: {ex.Message}");
                Console.WriteLine(ex);
                Console.WriteLine($"Stack trace: {ex.StackTrace}");
            }

        }

        /// <summary>
        /// Example 1: Basic text-to-speech synthesis
        /// </summary>
        static async Task BasicTTSExample(string ttsModelPath, string codecModelPath, string text, long[] refCodes, string refText, string tag = "")
        {
            using var model = new NeuTTSModel(ttsModelPath, codecModelPath);

            var stopwatch = Stopwatch.StartNew();
            //var options = NeuTTSModel.GenerationOptions.Fp16Default;
            var options = NeuTTSModel.GenerationOptions.Default;
            float[] result = model.Synthesize(text, refCodes, refText);
            stopwatch.Stop();

            Console.WriteLine($"  Synthesized: \"{text}\"");
            Console.WriteLine($"  Audio duration: {result.Length / (float)NeuCodecDecoder.SampleRate:F2}s");
            //Console.WriteLine($"  Generated codes: {result.CodeCount}");
            Console.WriteLine($"  Processing time: {stopwatch.ElapsedMilliseconds}ms");
            Console.WriteLine($"  Real-time factor: { stopwatch.Elapsed.TotalSeconds / (result.Length / (float)NeuCodecDecoder.SampleRate):F2}x");

            if (!string.IsNullOrEmpty(tag))
            {
                tag = $"_{tag}";
            }
            // Save audio to file
            await SaveAudioToWav(result, $"neutts_basic_synthesis{tag}_{Guid.NewGuid()}.wav");
            //Console.WriteLine("  Saved to: basic_synthesis.wav");
        }
        static async Task BasicTTSExampleFp16(string ttsModelPath, string codecModelPath, string text, long[] refCodes, string refText, string tag = "")
        {
            using var model = new NeuTTSModel(ttsModelPath, codecModelPath);

            //var stopwatch = Stopwatch.StartNew();
            var options = NeuTTSModel.GenerationOptions.Fp16Default;
            
            var topKOptions = new[] { 5, 10, 15, 25, 35, 50 };

            foreach (var topK in topKOptions)
            {
                options.TopK = topK;
                var result = model.Synthesize(text, refCodes, refText, options);
                Console.WriteLine($"  [TopK={topK}] RTF: {result.Stats.AudioRealTimeFactor:F2}x, Duration: {result.DurationSeconds:F2}s, Codes: {result.CodeCount}");
                if (result.Audio is not null && result.Audio.Length > 0)
                {
                    if (!string.IsNullOrEmpty(tag))
                    {
                        tag = $"_{tag}";
                    }
                    await SaveAudioToWav(result.Audio, $"basic_synthesis{tag}_topk{topK}_{Guid.NewGuid()}.wav");
                }
            }

        }
        /// <summary>
        /// Example 2: Streaming synthesis for real-time applications
        /// </summary>
        static async Task StreamingTTSExample(string ttsModelPath, string codecModelPath, string text, long[] refCodes, string refText)
        {
            using var model = new NeuTTSModel(ttsModelPath, codecModelPath);
            using var audioStreamer = new RealTimeAudioStreamer();
            
            var allChunks = new List<float[]>();
            var stopwatch = Stopwatch.StartNew();
            var firstChunkTime = TimeSpan.Zero;
            var chunkTimes = new List<TimeSpan>();
            int chunkCount = 0;

            Console.WriteLine($"  Starting real-time streaming synthesis...");
            Console.WriteLine($"  Text: \"{text}\"");
            Console.WriteLine($"  Expected chunks: ~{text.Length / 10} (estimated)");
            Console.WriteLine($"  🔊 Audio will play in real-time as it's generated...");
            Console.WriteLine();

            // Initialize audio streaming
            await audioStreamer.InitializeAsync(NeuCodecDecoder.SampleRate);

            await foreach (var audioChunk in model.SynthesizeStreamAsync(text, refCodes, refText))
            {
                var chunkTime = stopwatch.Elapsed;
                chunkTimes.Add(chunkTime);
                
                if (chunkCount == 0)
                {
                    firstChunkTime = chunkTime;
                    Console.WriteLine($"  🎵 First chunk received! Time-to-first-audio: {firstChunkTime.TotalMilliseconds:F0}ms");
                    Console.WriteLine($"  🔊 Starting audio playback...");
                }

                chunkCount++;
                allChunks.Add(audioChunk);
                
                var audioDurationMs = (double)audioChunk.Length / NeuCodecDecoder.SampleRate * 1000;
                var latencyMs = chunkTime.TotalMilliseconds;
                
                Console.WriteLine($"  📦 Chunk #{chunkCount}: {audioChunk.Length} samples ({audioDurationMs:F0}ms audio) - Latency: {latencyMs:F0}ms");
                
                // Stream audio chunk immediately to audio output
                await audioStreamer.StreamAudioChunkAsync(audioChunk);
                
                // Show real-time performance
                if (chunkCount % 3 == 0) // Every 3rd chunk, show performance
                {
                    var totalAudioSoFar = allChunks.Sum(c => c.Length);
                    var totalAudioDurationMs = (double)totalAudioSoFar / NeuCodecDecoder.SampleRate * 1000;
                    var currentRTF = chunkTime.TotalMilliseconds / totalAudioDurationMs;
                    Console.WriteLine($"     ⚡ Current RTF: {currentRTF:F2}x (lower is better for real-time)");
                    Console.WriteLine($"     🎧 Audio buffer: {audioStreamer.GetBufferStatus()}");
                }
            }

            stopwatch.Stop();

            // Wait for audio playback to complete
            Console.WriteLine($"  ⏳ Waiting for audio playback to complete...");
            await audioStreamer.FlushAndWaitAsync();

            // Combine all chunks for final output
            var totalSamples = allChunks.Sum(chunk => chunk.Length);
            var combinedAudio = new float[totalSamples];
            int offset = 0;
            foreach (var chunk in allChunks)
            {
                Array.Copy(chunk, 0, combinedAudio, offset, chunk.Length);
                offset += chunk.Length;
            }

            // Calculate streaming performance metrics
            var totalAudioDuration = (double)totalSamples / NeuCodecDecoder.SampleRate;
            var totalProcessingTime = stopwatch.Elapsed.TotalSeconds;
            var overallRTF = totalProcessingTime / totalAudioDuration;
            var avgChunkLatency = chunkTimes.Average(t => t.TotalMilliseconds);

            Console.WriteLine();
            Console.WriteLine($"  🏁 Streaming synthesis complete!");
            Console.WriteLine($"     Chunks received: {allChunks.Count}");
            Console.WriteLine($"     Total audio: {totalAudioDuration:F2}s ({totalSamples} samples)");
            Console.WriteLine($"     Processing time: {totalProcessingTime:F2}s");
            Console.WriteLine($"     Overall RTF: {overallRTF:F2}x");
            Console.WriteLine($"     Time to first chunk: {firstChunkTime.TotalMilliseconds:F0}ms");
            Console.WriteLine($"     Average chunk latency: {avgChunkLatency:F0}ms");
            
            if (overallRTF < 1.0)
            {
                Console.WriteLine($"     ✅ Real-time capable! (RTF < 1.0)");
            }
            else
            {
                Console.WriteLine($"     ⚠️  Not real-time (RTF > 1.0) - consider optimization");
            }

            await SaveAudioToWav(combinedAudio, "streaming_synthesis.wav");
            Console.WriteLine($"     💾 Saved to: streaming_synthesis.wav");
        }

        /// <summary>
        /// Real-time audio streamer for immediate playback of synthesized audio chunks.
        /// </summary>
        public class RealTimeAudioStreamer : IDisposable
        {
            private readonly Queue<float[]> _audioQueue = new();
            private readonly object _queueLock = new();
            private Task? _playbackTask;
            private CancellationTokenSource? _cancellationTokenSource;
            private bool _isInitialized = false;
            private int _sampleRate;
            private volatile bool _isPlaying = false;
            private volatile int _queuedSamples = 0;

            public async Task InitializeAsync(int sampleRate)
            {
                _sampleRate = sampleRate;
                _cancellationTokenSource = new CancellationTokenSource();
                
                // Start the audio playback task
                _playbackTask = Task.Run(AudioPlaybackLoop);
                _isInitialized = true;
                
                Console.WriteLine($"       🎧 Audio streamer initialized (Sample rate: {sampleRate}Hz)");
                await Task.Delay(100); // Give time for initialization
            }

            public async Task StreamAudioChunkAsync(float[] audioChunk)
            {
                if (!_isInitialized)
                    throw new InvalidOperationException("Audio streamer not initialized");

                lock (_queueLock)
                {
                    _audioQueue.Enqueue(audioChunk);
                    _queuedSamples += audioChunk.Length;
                }

                var audioDurationMs = (double)audioChunk.Length / _sampleRate * 1000;
                var rms = Math.Sqrt(audioChunk.Select(s => s * s).Average());
                var peak = audioChunk.Max(Math.Abs);
                
                Console.WriteLine($"       🔊 Streaming {audioChunk.Length} samples ({audioDurationMs:F0}ms) - RMS: {rms:F3}, Peak: {peak:F3}");
                
                // Small delay to prevent overwhelming the console and allow audio processing
                await Task.Delay(10);
            }

            public string GetBufferStatus()
            {
                lock (_queueLock)
                {
                    var bufferDurationMs = (double)_queuedSamples / _sampleRate * 1000;
                    return $"{_audioQueue.Count} chunks, {bufferDurationMs:F0}ms buffered";
                }
            }

            public async Task FlushAndWaitAsync()
            {
                // Wait for queue to empty
                var timeout = TimeSpan.FromSeconds(30);
                var start = DateTime.Now;
                
                while (DateTime.Now - start < timeout)
                {
                    bool isEmpty;
                    lock (_queueLock)
                    {
                        isEmpty = _audioQueue.Count == 0;
                    }
                    
                    if (isEmpty && !_isPlaying)
                        break;
                        
                    await Task.Delay(100);
                }
                
                Console.WriteLine($"       ✅ Audio playback completed");
            }

            private async Task AudioPlaybackLoop()
            {
                Console.WriteLine($"       🎵 Audio playback thread started");
                
                try
                {
                    while (!_cancellationTokenSource!.Token.IsCancellationRequested)
                    {
                        float[]? chunk = null;
                        
                        lock (_queueLock)
                        {
                            if (_audioQueue.Count > 0)
                            {
                                chunk = _audioQueue.Dequeue();
                                _queuedSamples -= chunk.Length;
                            }
                        }

                        if (chunk != null)
                        {
                            _isPlaying = true;
                            await PlayAudioChunk(chunk);
                            _isPlaying = false;
                        }
                        else
                        {
                            // No audio to play, wait briefly
                            await Task.Delay(10, _cancellationTokenSource.Token);
                        }
                    }
                }
                catch (OperationCanceledException)
                {
                    // Expected when shutting down
                }
                
                Console.WriteLine($"       🛑 Audio playback thread stopped");
            }

            private async Task PlayAudioChunk(float[] audioChunk)
            {

                // - NAudio for Windows audio output
                // - PortAudio for cross-platform audio
                // - DirectSound/WASAPI for low-latency Windows audio
                // - CoreAudio for macOS
                
                // For this example, we'll simulate playback timing
                var playbackDurationMs = (double)audioChunk.Length / _sampleRate * 1000;
                
                // Write audio to system (simulated with delay matching audio duration)
                Console.WriteLine($"       ▶️  Playing {audioChunk.Length} samples ({playbackDurationMs:F0}ms)");
                await Task.Delay(TimeSpan.FromMilliseconds(playbackDurationMs * 0.95)); // Slightly faster to prevent buffer underrun
                
                // In real implementation:
                // var waveOut = new WaveOutEvent();
                // var provider = new SampleToWaveProvider(audioChunk, sampleRate);
                // waveOut.Init(provider);
                // waveOut.Play();
                // await WaitForPlaybackCompletion(waveOut);
            }

            public void Dispose()
            {
                _cancellationTokenSource?.Cancel();
                _playbackTask?.Wait(TimeSpan.FromSeconds(5));
                _cancellationTokenSource?.Dispose();
                
                Console.WriteLine($"       �️  Audio streamer disposed");
            }
        }

        /// <summary>
        /// Example 3: Batch processing multiple texts
        /// </summary>
        static async Task BatchProcessingExample(string ttsModelPath, string codecModelPath, long[] refCodes, string refText)
        {
            var texts = new[]
            {
                "The quick brown fox jumps over the lazy dog.",
                "Artificial intelligence is transforming the world.",
                "Neural text-to-speech synthesis produces natural sounding voices.",
                "Voice cloning technology enables personalized speech synthesis."
            };

            using var model = new NeuTTSModel(ttsModelPath, codecModelPath);

            var totalStopwatch = Stopwatch.StartNew();
            var results = new List<float[]>();

            for (int i = 0; i < texts.Length; i++)
            {
                Console.WriteLine($"  Processing text {i + 1}/{texts.Length}: \"{texts[i][..Math.Min(50, texts[i].Length)]}...\"");
                
                var result = model.Synthesize(texts[i], refCodes, refText);
                results.Add(result);

                await SaveAudioToWav(result, $"batch_{i + 1}.wav");
                //Console.WriteLine($"    Duration: {result.DurationSeconds:F2}s, RTF: {result.Stats.AudioRealTimeFactor:F2}x");
            }

            totalStopwatch.Stop();

            var totalAudioDuration = results.Sum(r => r.Length);
            var averageRTF = totalStopwatch.Elapsed.TotalSeconds / totalAudioDuration;

            Console.WriteLine($"  Batch processing complete:");
            Console.WriteLine($"    Processed {texts.Length} texts");
            Console.WriteLine($"    Total audio: {totalAudioDuration:F2} seconds");
            Console.WriteLine($"    Total time: {totalStopwatch.ElapsedMilliseconds}ms");
            Console.WriteLine($"    Average RTF: {averageRTF:F2}x");
        }

        ///// <summary>
        ///// Example 4: Display detailed model information
        ///// </summary>
        //static void DisplayModelInfo(string ttsModelPath, string codecModelPath)
        //{
        //    try
        //    {
        //        using var model = new NeuTTSModel(ttsModelPath, codecModelPath);
        //        var info = model.GetModelInfo();

        //        Console.WriteLine("  Model Configuration:");
        //        Console.WriteLine($"    TTS Model: {info.TtsModelPath}");
        //        Console.WriteLine($"    Codec Model: {info.CodecModelPath}");
        //        Console.WriteLine($"    Sample Rate: {info.SampleRate} Hz");
        //        Console.WriteLine($"    Hop Length: {info.HopLength} samples");
        //        Console.WriteLine($"    Has Decoder: {info.HasDecoder}");
        //    }
        //    catch (Exception ex)
        //    {
        //        Console.WriteLine($"  Could not load models: {ex.Message}");
        //        Console.WriteLine("  Note: Ensure model files exist and are valid ONNX models");
        //    }
        //}

        /// <summary>
        /// Example 5: Advanced configuration with custom options
        /// </summary>
        static async Task AdvancedConfigExample(string ttsModelPath, string codecModelPath, string text, long[] refCodes, string refText)
        {
            // Create custom synthesis options for high-quality synthesis
            var options = new SynthesisOptions
            {
                //TtsOptions = new GenerationOptions
                //{
                //    Temperature = 0.8f,
                //    TopK = 100,
                //    MaxLength = 4096,
                //    MinNewTokens = 100
                //},
                OutputGain = 0.9f,
                ValidateCodes = true,
                ApplyPostProcessing = true
            };

            // Create decoder options for the model
            var decodingOptions = new DecodingOptions
            {
                IntraOpNumThreads = Environment.ProcessorCount,
                OptimizationLevel = Microsoft.ML.OnnxRuntime.GraphOptimizationLevel.ORT_ENABLE_ALL
            };

            using var model = new NeuTTSModel(ttsModelPath, codecModelPath);

            var result = model.Synthesize(text, refCodes, refText);

            Console.WriteLine($"  High-quality synthesis:");
            //Console.WriteLine($"    Temperature: {options.TtsOptions.Temperature}");
            //Console.WriteLine($"    Top-K: {options.TtsOptions.TopK}");
            Console.WriteLine($"    Output gain: {options.OutputGain}");
            //Console.WriteLine($"    Processing time: {result.Stats.TotalProcessingTime.TotalMilliseconds:F1}ms");
            //Console.WriteLine($"    Audio quality: {result.DurationSeconds:F2}s, {result.CodeCount} codes");

            await SaveAudioToWav(result, "high_quality_synthesis.wav");
            Console.WriteLine("  Saved to: high_quality_synthesis.wav");
        }

        /// <summary>
        /// Demonstrates loading reference codes from different sources.
        /// </summary>
        static void DemonstrateReferenceLoading()
        {
            Console.WriteLine("=== Loading Reference Codes ===");
            Console.WriteLine();

            // Method 1: Load from JSON file (preferred for C#)
            Console.WriteLine("1. Loading from JSON file:");
            try
            {
                var codes = NeuTTSModel.LoadReferenceCodes(@"repos\snaconnx\samples\dave.json");
                var refText = File.ReadAllText(@"repos\snaconnx\samples\dave.txt");
                Console.WriteLine($"   ✓ Loaded {codes.Length} codes for reference: \"{refText.Substring(0, 50)}...\"");
                Console.WriteLine($"   Code range: [{codes.Min()}, {codes.Max()}]");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"   ✗ Failed: {ex.Message}");
                Console.WriteLine($"   Note: Run 'python scripts/convert_samples.py' to generate JSON files");
            }
            Console.WriteLine();

            // Method 2: Explain encoding process for new audio
            Console.WriteLine("2. Encoding new reference audio:");
            Console.WriteLine("   The C# implementation only has the NeuCodec decoder.");
            Console.WriteLine("   To encode new reference audio, use Python:");
            Console.WriteLine();
            Console.WriteLine("   python neutts/examples/encode_reference.py \\");
            Console.WriteLine("       --ref_audio your_audio.wav \\");
            Console.WriteLine("       --output_path reference_codes.pt");
            Console.WriteLine();
            Console.WriteLine("   Then convert to JSON:");
            Console.WriteLine("   python scripts/convert_pt_to_json.py reference_codes.pt");
            Console.WriteLine();

            // Note about FSQ codes
            Console.WriteLine("3. FSQ Code Information:");
            Console.WriteLine("   Valid range: [0, 65535] (16-bit codes)");
            Console.WriteLine("   Code rate: 50 codes/second (50Hz)");
            Console.WriteLine("   Typical reference: 100-300 codes (2-6 seconds of audio)");
            Console.WriteLine();
        }

        /// <summary>
        /// Saves audio data to WAV file format.
        /// This is a simplified implementation - for production, use a proper audio library.
        /// </summary>
        static async Task SaveAudioToWav(float[] audio, string filename)
        {
            try
            {
                // This is a very basic WAV file writer
                // For production use, consider using NAudio or similar library
                
                var sampleRate = 24000;
                var bitsPerSample = 16;
                var channels = 1;
                
                using var fs = new FileStream(filename, FileMode.Create);
                using var writer = new BinaryWriter(fs);

                // WAV header
                writer.Write("RIFF".ToCharArray());
                writer.Write(36 + audio.Length * 2); // File size
                writer.Write("WAVE".ToCharArray());
                writer.Write("fmt ".ToCharArray());
                writer.Write(16); // Format chunk size
                writer.Write((short)1); // PCM format
                writer.Write((short)channels);
                writer.Write(sampleRate);
                writer.Write(sampleRate * channels * bitsPerSample / 8); // Byte rate
                writer.Write((short)(channels * bitsPerSample / 8)); // Block align
                writer.Write((short)bitsPerSample);
                writer.Write("data".ToCharArray());
                writer.Write(audio.Length * 2); // Data size

                // Audio data (convert float to 16-bit PCM)
                foreach (var sample in audio)
                {
                    var pcm = (short)(Math.Max(-1.0f, Math.Min(1.0f, sample)) * 32767);
                    writer.Write(pcm);
                }

                await fs.FlushAsync();
                Console.WriteLine($"    Saved {audio.Length} samples to {filename}");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"    Failed to save audio: {ex.Message}");
            }
        }

    }
}