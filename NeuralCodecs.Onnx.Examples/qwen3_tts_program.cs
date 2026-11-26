using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Example program demonstrating Qwen3 TTS usage including single synthesis, batch processing, and streaming.
    /// </summary>
    public class Qwen3TtsProg
    {

        /// <summary>
        /// Main entry point for Qwen3 TTS synthesis examples.
        /// </summary>
        public static void Main(string[] args)
        {
            var options = ParseArgs(args);

            if (OperatingSystem.IsLinux())
            {
                options = Options.DefaultLinux;
            }

            var model = new Qwen3TTS(options.ModelDir, options.OnnxDir,
                string.Equals(options.Device, "cpu", StringComparison.OrdinalIgnoreCase) ? OnnxRuntimeOptions.Cpu : null);
            Guid runId = Guid.NewGuid();

            // Run single synthesis
            options.Out = $"qwen3_tts_csharp_{runId}.wav";
            RunModel(model, options);

            // Run batch synthesis
            var results = model.GenerateBatch(new[] { "This is text one.", "This is text two.", "This is text three." });
            for (int i = 0; i < results.Count; i++)
            {
                AudioFile.WriteWav($"batched_{runId}_{i}.wav", results[i].Audio, results[i].SampleRate);
            }

            // Run streaming synthesis
            RunModelStreaming(model, options, prefix: "Streaming: ");
        }


        /// <summary>
        /// Runs synthesis with optional voice cloning from reference audio.
        /// </summary>
        /// <param name="model">Qwen3 TTS model instance.</param>
        /// <param name="options">Synthesis options.</param>
        /// <param name="voiceClone">If true, uses voice cloning mode.</param>
        /// <param name="prefix">Optional prefix for console output.</param>
        private static void RunModel(IQwenTTS model, Options options, bool voiceClone = false, string prefix = "")
        {
            var timer = System.Diagnostics.Stopwatch.StartNew();

            SynthesisResult result = voiceClone
                ? model.GenerateWithVoiceClone(
                    ReadTextArg(options.Text),
                    options.RefAudio,
                    string.IsNullOrEmpty(options.RefText) ? null : ReadTextArg(options.RefText),
                    options.Language,
                    options.XVecOnly,
                    options.MaxNewTokens,
                    options.Seed)
                : model.Generate(
                    ReadTextArg(options.Text),
                    options.MaxNewTokens,
                    options.Seed);

            timer.Stop();

            Console.WriteLine($"{prefix}Generated {result.DurationSeconds:F2}s of audio in {timer.Elapsed.TotalSeconds:F2}s. RTF: {result.DurationSeconds / timer.Elapsed.TotalSeconds:F2}");
            AudioFile.WriteWav(options.Out, result.Audio, result.SampleRate);
        }
/// <param name="model">Qwen3 TTS model instance.</param>
        /// <param name="options">Synthesis options.</param>
        /// <param name="voiceClone">If true, uses voice cloning mode.</param>
        /// <param name="prefix">Optional prefix for console output.</param>
        
        /// <summary>
        /// Runs streaming synthesis with optional voice cloning, displaying real-time progress.
        /// </summary>
        private static void RunModelStreaming(IQwenTTS model, Options options, bool voiceClone = true, string prefix = "")
        {
            var timer = System.Diagnostics.Stopwatch.StartNew();
            var audioChunks = new List<float>();
            int totalFrames = 0;

            IEnumerable<StreamingChunk> stream = voiceClone
                ? model.GenerateStreamingWithVoiceClone(
                    ReadTextArg(options.Text),
                    options.RefAudio,
                    string.IsNullOrEmpty(options.RefText) ? "" : ReadTextArg(options.RefText),
                    options.Language,
                    options.XVecOnly,
                    options.MaxNewTokens,
                    chunkSizeFrames: 10)
                : model.GenerateStreaming(new StreamingOptions
                {
                    Text = ReadTextArg(options.Text),
                    MaxNewTokens = options.MaxNewTokens,
                    Seed = options.Seed,
                    ChunkSizeFrames = 10,
                    DecodeChunks = true
                });

            foreach (var chunk in stream)
            {
                audioChunks.AddRange(chunk.Audio ?? []);
                if (chunk.IsLast)
                {
                    totalFrames = chunk.TotalFramesSoFar;
                    break;
                }
            }

            timer.Stop();
            double durationSeconds = audioChunks.Count / 24000.0;
            Console.WriteLine($"{prefix}Generated {totalFrames} frames, {durationSeconds:F2}s of audio in {timer.Elapsed.TotalSeconds:F2}s. RTF: {durationSeconds / timer.Elapsed.TotalSeconds:F2}");
            AudioFile.WriteWav($"streaming_{Guid.NewGuid()}.wav", audioChunks.ToArray(), 24000);
        }

        /// <summary>
        /// Reads text from a file path or returns the input as-is if not a file.
        /// </summary>
        private static string ReadTextArg(string textOrPath)
        {
            return File.Exists(textOrPath) ? File.ReadAllText(textOrPath).Trim() : textOrPath;
        }

        /// <summary>
        /// Parses command-line arguments into Options.
        /// </summary>
        private static Options ParseArgs(string[] args)
        {
            var opts = new Options();

            for (int i = 0; i < args.Length; i++)
            {
                switch (args[i])
                {
                    case "--onnx-dir":
                        opts.OnnxDir = args[++i];
                        break;

                    case "--model-dir":
                        opts.ModelDir = args[++i];
                        break;

                    case "--ref-audio":
                        opts.RefAudio = args[++i];
                        break;

                    case "--ref-text":
                        opts.RefText = args[++i];
                        break;

                    case "--text":
                        opts.Text = args[++i];
                        break;

                    case "--out":
                        opts.Out = args[++i];
                        break;

                    case "--language":
                        opts.Language = args[++i];
                        break;

                    case "--xvec-only":
                        opts.XVecOnly = true;
                        break;

                    case "--device":
                        opts.Device = args[++i];
                        break;

                    case "--max-new-tokens":
                        opts.MaxNewTokens = int.Parse(args[++i]);
                        break;

                    case "--seed":
                        opts.Seed = int.Parse(args[++i]);
                        break;
                }
            }

            return opts;
        }

        /// <summary>
        /// Configuration options for TTS synthesis.
        /// </summary>
        public class Options
        {
            /// <summary>Path to ONNX model directory.</summary>
            public string OnnxDir { get; set; } = @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\onnx_kv_06b";

            /// <summary>Path to model configuration directory.</summary>
            public string ModelDir { get; set; } = @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\models\Qwen3-TTS-12Hz-0.6B-Base";

            /// <summary>Path to reference audio file for voice cloning.</summary>
            public string RefAudio { get; set; } = @"repos\neutts-air\samples\dave.wav";

            /// <summary>Path to reference text transcript.</summary>
            public string RefText { get; set; } = @"repos\neutts-air\samples\dave.txt";

            /// <summary>Text to synthesize.</summary>
            public string Text { get; set; } = "Hello world, this is Qwen 3 speaking. We have a successful generation of output audio.";

            /// <summary>Output audio file path.</summary>
            public string Out { get; set; } = "qwen3_tts_csharp_output.wav";

            /// <summary>Language code for synthesis (e.g., "auto", "chinese", "english").</summary>
            public string Language { get; set; } = "auto";

            /// <summary>Use only x-vector speaker embedding without reference codes.</summary>
            public bool XVecOnly { get; set; } = false;

            /// <summary>Execution device ("gpu" or "cpu").</summary>
            public string Device { get; set; } = "gpu";

            /// <summary>Maximum codec tokens to generate.</summary>
            public int MaxNewTokens { get; set; } = 1024;

            /// <summary>Random seed for reproducible generation (null for non-deterministic).</summary>
            public int? Seed { get; set; } = null;

            /// <summary>
            /// Linux configuration preset.
            /// </summary>
            public static Options DefaultLinux => new Options
            {
                OnnxDir = @"/mnt/e/Models/Qwen3-TTS/Qwen3-TTS-ONNX-DLL/onnx_kv_06b/",
                ModelDir = @"/mnt/e/Models/Qwen3-TTS/Qwen3-TTS-ONNX-DLL/models/Qwen3-TTS-12Hz-0.6B-Base/",
                RefAudio = @"/mnt/f/samples/dave.wav",
                RefText = @"/mnt/f/samples/dave.txt",
                Text = "Hello world, this is Qwen 3 speaking. We have a successful generation of output audio.",
                Out = "qwen3_tts_csharp_output.wav",
                Language = "auto",
                XVecOnly = false,
                Device = "gpu",
                MaxNewTokens = 1024,
                Seed = null
            };
        }   
    }
}