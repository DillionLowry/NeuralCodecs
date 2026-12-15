using NAudio.Utils;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Torch.AudioTools;
using NeuralCodecs.Torch.Config.DAC;
using NeuralCodecs.Torch.Config.Dia;
using NeuralCodecs.Torch.Config.Encodec;
using NeuralCodecs.Torch.Config.SNAC;
using NeuralCodecs.Torch.Modules.Encodec;
using ScottPlot.TickGenerators.TimeUnits;
using Spectre.Console;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading.Channels;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torchaudio;
using NeuralCodecs.Core.Utils;
using NeuralCodecs.Torch.Utils;
using NeuralCodecs.Torch.Models;
using SkiaSharp;

namespace NeuralCodecs.Torch.Examples
{
    internal class Program
    {
        private static async Task Main(string[] args)
        {
            while (true)
            {
                string outputAudioPath = $"output_{DateTime.Now:ddmmss}.wav";

                AnsiConsole.Clear();
                AnsiConsole.Write(new FigletText("Neural Codecs").Centered().Color(Spectre.Console.Color.Blue));
                var codec = await AnsiConsole.PromptAsync(
                    new SelectionPrompt<string>()
                        .Title("Choose your [green]codec[/]:")
                        .PageSize(5)
                        .AddChoices("SNAC", "DAC", "Encodec", "Dia TTS", "Exit"));

                if (codec == "Exit")
                    break;

                var sampleRate = codec == "Dia TTS" ? "44.1khz" : await AnsiConsole.PromptAsync(
                    new SelectionPrompt<string>()
                        .Title($"Select sample rate for [green]{codec}[/]:")
                        .PageSize(5)
                        .AddChoices(codec switch
                        {
                            "SNAC" => new[] { "24khz", "32khz", "44.1khz" },
                            "DAC" => new[] { "16khz", "24khz", "44.1khz", "44.1khz-16kbps" },
                            "Encodec" => new[] { "24khz", "48khz" },
                            _ => Array.Empty<string>()
                        }));

                var useCustomModel = await AnsiConsole.ConfirmAsync("Would you like to use a custom model path?", defaultValue: false);

                string modelPath;
                if (useCustomModel)
                {
                    modelPath = await AnsiConsole.PromptAsync(
                        new TextPrompt<string>("Enter the path to your [green]model[/]:")
                            .ValidationErrorMessage("[red]Please enter a valid model path[/]")
                            .Validate(path =>
                            {
                                if (string.IsNullOrEmpty(path))
                                    return ValidationResult.Error("[red]Path cannot be empty[/]");
                                if (!Directory.Exists(path) && !File.Exists(path))
                                    return ValidationResult.Error("[red]Model path does not exist[/]");
                                return ValidationResult.Success();
                            }));
                }
                else
                {
                    modelPath = (codec, sampleRate) switch
                    {
                        ("SNAC", "24khz") => "hubertsiuzdak/snac_24khz",
                        ("SNAC", "32khz") => "hubertsiuzdak/snac_32khz",
                        ("SNAC", "44.1khz") => "hubertsiuzdak/snac_44khz",
                        ("DAC", "16khz") => "descript/dac_16khz",
                        ("DAC", "24khz") => "descript/dac_24khz",
                        ("DAC", "44.1khz") => "descript/dac_44khz",
                        ("DAC", "44.1khz-16kbps") => @"https://github.com/descriptinc/descript-audio-codec/",
                        ("Encodec", "24khz") => "facebook/encodec_24khz",
                        ("Encodec", "48khz") => "facebook/encodec_48khz",
                        ("Dia TTS", _) => "nari-labs/Dia-1.6B",
                        _ => throw new InvalidDataException("Selection was invalid")
                    };
                }
                var config = (codec, sampleRate) switch
                {
                    ("SNAC", "24khz") => (IModelConfig)SNACConfig.SNAC24kHz,
                    ("SNAC", "32khz") => (IModelConfig)SNACConfig.SNAC32kHz,
                    ("SNAC", "44.1khz") => (IModelConfig)SNACConfig.SNAC44kHz,
                    ("DAC", "16khz") => (IModelConfig)DACConfig.DAC16kHz,
                    ("DAC", "24khz") => (IModelConfig)DACConfig.DAC24kHz,
                    ("DAC", "44.1khz") => (IModelConfig)DACConfig.DAC44kHz,
                    ("DAC", "44.1khz-16kbps") => (IModelConfig)DACConfig.DAC44kHz_16kbps,
                    ("Encodec", "24khz") => (IModelConfig)EncodecConfig.Encodec24Khz,
                    ("Encodec", "48khz") => (IModelConfig)EncodecConfig.Encodec48Khz,
                    ("Dia TTS", _) => (IModelConfig)new DiaConfig(),
                    _ => throw new InvalidDataException("Selection was invalid")
                }; 
                
                string filePath;
                string textInput = "";

                if (codec == "Dia TTS")
                {
                    AnsiConsole.WriteLine("Voice annotations available (Can produce unpredictable results): (laughs), (clears throat), (sighs), (gasps), (coughs), (singing), (sings), (mumbles), (beep), (groans), (sniffs), (claps), (screams), (inhales), (exhales), (applause), (burps), (humming), (sneezes), (chuckle), (whistles)\n");
                    AnsiConsole.WriteLine("Input expects two speakers denoted by \"[S1]\" and \"[S2]\" with at least 5 seconds of expected audio output\n");
                    textInput = (await AnsiConsole.PromptAsync(
                        new TextPrompt<string>("Enter the [green]text[/] you want to convert to speech:")
                            .DefaultValue("[S1] Dia is an open weights text to dialogue model. [S2] You get full control over scripts and voices. [S1] Wow. Amazing. (laughs) [S2] Try it now on Git hub or Hugging Face.".EscapeMarkup())
                            .ValidationErrorMessage("[red]Text cannot be empty[/]")
                            .Validate(text =>
                            {
                                if (string.IsNullOrWhiteSpace(text))
                                    return ValidationResult.Error("[red]Text cannot be empty[/]");
                                return ValidationResult.Success();
                            })));
                    // Use a placeholder path for output
                    filePath = "not_used.wav";
                }
                else
                {
                    filePath = (await AnsiConsole.PromptAsync(
                        new TextPrompt<string>("Enter the path to your [green]WAV file[/]:")
                            .ValidationErrorMessage("[red]Please enter a valid file path[/]")
                            .Validate(path =>
                            {
                                if (string.IsNullOrEmpty(path))
                                {
                                    return ValidationResult.Error("[red]Path cannot be empty[/]");
                                }
                                if (!File.Exists(path))
                                    return ValidationResult.Error("[red]File does not exist[/]");
                                if (!path.EndsWith(".wav", StringComparison.OrdinalIgnoreCase))
                                    return ValidationResult.Error("[red]File must be a WAV file[/]");
                                return ValidationResult.Success();
                            }))).EscapeMarkup();
                }
                AnsiConsole.MarkupLine($"Encoding [blue]{(codec == "Dia TTS" ? "text to speech" : Path.GetFileName(filePath))}[/] with [green]{codec}[/] at [green]{sampleRate}[/]");

                try
                {
                    await AnsiConsole.Status()
                        .StartAsync("Loading model...", async ctx =>
                        {
                            if (codec == "SNAC")
                            {
                                await SNACEncodeDecode(modelPath, filePath, outputAudioPath, (SNACConfig)config, ctx);
                            }
                            else if (codec == "DAC")
                            {
                                await DACEncodeDecode(modelPath, filePath, outputAudioPath, (DACConfig)config, ctx: ctx);
                            }
                            else if (codec == "Dia TTS")
                            {
                                await DiaTTS(modelPath, textInput, outputAudioPath, (DiaConfig)config, ctx);
                            }
                            else // Encodec
                            {
                                await EncodecEncodeDecode(modelPath, filePath, outputAudioPath, (EncodecConfig)config, ctx);
                            }
                        });
                    AnsiConsole.MarkupLine("[green]Encoding completed successfully[/]");
                    AnsiConsole.WriteLine();
                    if (codec != "Dia TTS" && AnsiConsole.Confirm("Would you like to visualize the audio?"))
                    {
                        AnsiConsole.WriteLine();

                        AnsiConsole.WriteLine("Opening image...");
                        var t = new Table();
                        t.AddColumn("Spectrogram Comparison");
                        t.AddRow("Top:    Original Audio");
                        t.AddRow("Middle: Encoded Audio");
                        t.AddRow("Bottom: Difference");
                        AnsiConsole.Write(t);

                        AudioVisualizer.CompareAudioSpectrograms(filePath, outputAudioPath, config.SampleRate, "spectrogram_comparison.png");
                        AnsiConsole.WriteLine();

                        OpenImage("spectrogram_comparison.png");
                    }
                }
                catch (Exception ex)
                {
                    AnsiConsole.MarkupLine($"[red]Error during encoding: {Markup.Escape(ex.Message)} {Markup.Escape(ex.InnerException?.Message ?? string.Empty)}[/]");
                }
                AnsiConsole.WriteLine();

                if (!AnsiConsole.Confirm("Would you like to encode another file?"))
                    break;
            }

            AnsiConsole.MarkupLine("[blue]Exiting...[/]");
        }

        /// <summary>
        /// Tests all combinations of codec models and sample rates on a given input file.
        /// Generates spectrograms for comparison and saves the processed audio files.
        /// </summary>
        /// <param name="inputFilePath">Path to the input WAV file to test</param>
        /// <param name="outputDirectory">Directory to save output files (will be created if it doesn't exist)</param>
        /// <param name="generateSpectrograms">Whether to generate comparison spectrograms</param>
        /// <returns>A task for the operation</returns>
        public static async Task TestAllModelCombinations(string inputFilePath, string outputDirectory = "model_test_results", bool generateSpectrograms = true)
        {
            if (!File.Exists(inputFilePath))
            {
                throw new FileNotFoundException($"Input file not found: {inputFilePath}");
            }

            // Create output directory if it doesn't exist
            Directory.CreateDirectory(outputDirectory);

            // Define all codec and sample rate combinations to test
            var combinations = new List<(string Codec, string SampleRate, IModelConfig Config, string ModelPath)>
    {
        // SNAC models
        //("SNAC", "24khz", SNACConfig.SNAC24kHz, "hubertsiuzdak/snac_24khz"),
        //("SNAC", "32khz", SNACConfig.SNAC32kHz, "hubertsiuzdak/snac_32khz"),
        //("SNAC", "44.1khz", SNACConfig.SNAC44kHz, "hubertsiuzdak/snac_44khz"),

        // DAC models
        ("DAC", "16khz", DACConfig.DAC16kHz, "descript/dac_16khz"),
        ("DAC", "24khz", DACConfig.DAC24kHz, "descript/dac_24khz"),
        ("DAC", "44.1khz", DACConfig.DAC44kHz, "descript/dac_44khz"),
        ("DAC", "44.1khz-16kbps", DACConfig.DAC44kHz_16kbps, @"https://github.com/descriptinc/descript-audio-codec/"),

        //// Encodec models
        //("Encodec", "24khz", EncodecConfig.Encodec24Khz, "facebook/encodec_24khz"),
        //("Encodec", "48khz", EncodecConfig.Encodec48Khz, "facebook/encodec_48khz")
    };

            // Create a summary file
            string summaryFilePath = Path.Combine(outputDirectory, "test_results_summary.txt");
            using var summaryWriter = new StreamWriter(summaryFilePath, false);
            summaryWriter.WriteLine($"Model Test Results - {DateTime.Now}");
            summaryWriter.WriteLine($"Input file: {Path.GetFileName(inputFilePath)}");
            summaryWriter.WriteLine("---------------------------------------------------");
            summaryWriter.WriteLine($"{"Codec",-10} {"Sample Rate",-12} {"Status",-10} {"Duration (ms)",-15} {"Notes",-30}");
            summaryWriter.WriteLine("---------------------------------------------------");

            // Process each combination
            foreach (var (codec, sampleRate, config, modelPath) in combinations)
            {
                string outputFilename = Path.Combine(outputDirectory, $"{codec}_{sampleRate}_output.wav");
                string spectrogramFilename = Path.Combine(outputDirectory, $"{codec}_{sampleRate}_spectrogram.png");

                AnsiConsole.MarkupLine($"Testing [blue]{codec}[/] at [green]{sampleRate}[/]...");

                Stopwatch stopwatch = new Stopwatch();
                string status = "Success";
                string notes = "";

                try
                {
                    stopwatch.Start();

                    await AnsiConsole.Status()
                        .StartAsync($"Processing {codec} {sampleRate}...", async ctx =>
                        {
                            if (codec == "SNAC")
                            {
                                await SNACEncodeDecode(modelPath, inputFilePath, outputFilename, (SNACConfig)config, ctx);
                            }
                            else if (codec == "DAC")
                            {
                                await DACEncodeDecode(modelPath, inputFilePath, outputFilename, (DACConfig)config, ctx: ctx);
                            }
                            else // Encodec
                            {
                                await EncodecEncodeDecode(modelPath, inputFilePath, outputFilename, (EncodecConfig)config, ctx);
                            }
                        });

                    stopwatch.Stop();

                    // Generate spectrogram if requested
                    if (generateSpectrograms && File.Exists(outputFilename))
                    {
                        AudioVisualizer.CompareAudioSpectrograms(inputFilePath, outputFilename, config.SampleRate, spectrogramFilename);
                    }
                }
                catch (Exception ex)
                {
                    status = "Failed";
                    notes = ex.Message;
                    stopwatch.Stop();
                    string errorMessage = ex.Message.Length > 100 ? ex.Message.Substring(0, 100) : ex.Message;

                    AnsiConsole.MarkupLine($"[red]Error processing {codec} {sampleRate}: {errorMessage}[/]");
                }

                // Log results to summary
                summaryWriter.WriteLine($"{codec,-10} {sampleRate,-12} {status,-10} {stopwatch.ElapsedMilliseconds,-15} {notes,-30}");

                // Force garbage collection between models
                GC.Collect();
                await Task.Delay(500); // Small delay to ensure resources are released
            }

            summaryWriter.WriteLine("---------------------------------------------------");
            summaryWriter.WriteLine($"Test completed at: {DateTime.Now}");

            AnsiConsole.MarkupLine($"[green]Testing completed! Results saved to:[/] {outputDirectory}");
            AnsiConsole.MarkupLine($"[green]Summary report:[/] {summaryFilePath}");
        }

        /// <summary>
        /// Tests all combinations of codec models and sample rates with appropriate input files.
        /// Generates spectrograms for comparison and saves the processed audio files.
        /// </summary>
        /// <param name="inputDirectory">Directory containing input WAV files (optional)</param>
        /// <param name="outputDirectory">Directory to save output files (will be created if it doesn't exist)</param>
        /// <param name="generateSpectrograms">Whether to generate comparison spectrograms</param>
        /// <returns>A task for the operation</returns>
        public static async Task TestAllModelCombinationsDifferentAudio(string inputDirectory = "test_audio", string outputDirectory = "model_test_results", bool generateSpectrograms = true)
        {
            // Create directories if they don't exist
            Directory.CreateDirectory(inputDirectory);
            Directory.CreateDirectory(outputDirectory);

            // Define test combinations with matching test file requirements
            var combinations = new List<(string Codec, string SampleRate, IModelConfig Config, string ModelPath, string InputFileName)>
    {
        // SNAC models
        ("SNAC", "24khz", SNACConfig.SNAC24kHz, "hubertsiuzdak/snac_24khz", "test_24khz.wav"),
        ("SNAC", "32khz", SNACConfig.SNAC32kHz, "hubertsiuzdak/snac_32khz", "test_32khz.wav"),
        ("SNAC", "44.1khz", SNACConfig.SNAC44kHz, "hubertsiuzdak/snac_44khz", "test_44khz.wav"),

        // DAC models
        ("DAC", "16khz", DACConfig.DAC16kHz, "descript/dac_16khz", "test_16khz.wav"),
        ("DAC", "24khz", DACConfig.DAC24kHz, "descript/dac_24khz", "test_24khz.wav"),
        ("DAC", "44.1khz", DACConfig.DAC44kHz, "descript/dac_44khz", "test_44khz.wav"),
        ("DAC", "44.1khz-16kbps", DACConfig.DAC44kHz_16kbps, @"https://github.com/descriptinc/descript-audio-codec/", "test_44khz.wav"),

        // Encodec models
        ("Encodec", "24khz", EncodecConfig.Encodec24Khz, "facebook/encodec_24khz", "test_24khz.wav"),
        ("Encodec", "48khz", EncodecConfig.Encodec48Khz, "facebook/encodec_48khz", "test_48khz.wav")
    };

            // Check for missing test files
            var missingFiles = combinations
                .Select(c => Path.Combine(inputDirectory, c.InputFileName))
                .Where(path => !File.Exists(path))
                .ToList();

            if (missingFiles.Any())
            {
                AnsiConsole.MarkupLine("[yellow]Warning: The following test audio files are missing:[/]");
                foreach (var file in missingFiles)
                {
                    AnsiConsole.MarkupLine($"  [yellow]- {file}[/]");
                }
                return;
                //if (!AnsiConsole.Confirm("Some required test files are missing. Do you want to generate sample files?", false))
                //{
                //    AnsiConsole.MarkupLine("[red]Test aborted. Please provide the required test audio files.[/]");
                //    return;
                //}

                //await GenerateSampleFiles(inputDirectory, combinations);
            }

            // Create a summary file
            string summaryFilePath = Path.Combine(outputDirectory, "test_results_summary.txt");
            using var summaryWriter = new StreamWriter(summaryFilePath, false);
            summaryWriter.WriteLine($"Model Test Results - {DateTime.Now}");
            summaryWriter.WriteLine("---------------------------------------------------");
            summaryWriter.WriteLine($"{"Codec",-10} {"Sample Rate",-12} {"Status",-10} {"Duration (ms)",-15} {"Input File",-20} {"Notes",-30}");
            summaryWriter.WriteLine("---------------------------------------------------");

            // Process each combination
            foreach (var (codec, sampleRate, config, modelPath, inputFileName) in combinations)
            {
                string inputFilePath = Path.Combine(inputDirectory, inputFileName);
                if (!File.Exists(inputFilePath))
                {
                    summaryWriter.WriteLine($"{codec,-10} {sampleRate,-12} {"Skipped",-10} {0,-15} {inputFileName,-20} {"Input file not found",-30}");
                    continue;
                }

                string outputFilename = Path.Combine(outputDirectory, $"{codec}_{sampleRate}_output.wav");
                string spectrogramFilename = Path.Combine(outputDirectory, $"{codec}_{sampleRate}_spectrogram.png");

                AnsiConsole.MarkupLine($"Testing [blue]{codec}[/] at [green]{sampleRate}[/] with input file [yellow]{inputFileName}[/]...");

                Stopwatch stopwatch = new Stopwatch();
                string status = "Success";
                string notes = "";

                try
                {
                    stopwatch.Start();

                    await AnsiConsole.Status()
                        .StartAsync($"Processing {codec} {sampleRate}...", async ctx =>
                        {
                            if (codec == "SNAC")
                            {
                                await SNACEncodeDecode(modelPath, inputFilePath, outputFilename, (SNACConfig)config, ctx);
                            }
                            else if (codec == "DAC")
                            {
                                await DACEncodeDecode(modelPath, inputFilePath, outputFilename, (DACConfig)config, ctx: ctx);
                            }
                            else // Encodec
                            {
                                await EncodecEncodeDecode(modelPath, inputFilePath, outputFilename, (EncodecConfig)config, ctx);
                            }
                        });

                    stopwatch.Stop();

                    // Generate spectrogram if requested
                    if (generateSpectrograms && File.Exists(outputFilename))
                    {
                        AudioVisualizer.CompareAudioSpectrograms(inputFilePath, outputFilename, config.SampleRate, spectrogramFilename);
                    }
                }
                catch (Exception ex)
                {
                    status = "Failed";
                    notes = ex.Message;
                    stopwatch.Stop();
                    AnsiConsole.MarkupLine($"[red]Error processing {codec} {sampleRate}: {ex.Message}[/]");
                }

                // Log results to summary
                summaryWriter.WriteLine($"{codec,-10} {sampleRate,-12} {status,-10} {stopwatch.ElapsedMilliseconds,-15} {inputFileName,-20} {notes,-30}");

                // Force garbage collection between models
                GC.Collect();
                await Task.Delay(500); // Small delay to ensure resources are released
            }

            summaryWriter.WriteLine("---------------------------------------------------");
            summaryWriter.WriteLine($"Test completed at: {DateTime.Now}");

            AnsiConsole.MarkupLine($"[green]Testing completed! Results saved to:[/] {outputDirectory}");
            AnsiConsole.MarkupLine($"[green]Summary report:[/] {summaryFilePath}");

            // Open summary report
            if (AnsiConsole.Confirm("Open the summary report?", true))
            {
                try
                {
                    var psi = new ProcessStartInfo
                    {
                        FileName = summaryFilePath,
                        UseShellExecute = true
                    };
                    Process.Start(psi);
                }
                catch (Exception ex)
                {
                    AnsiConsole.MarkupLine($"[red]Failed to open summary report: {ex.Message}[/]");
                }
            }
        }

        private static async Task EncodeAllSpeech()
        {
            var sconfig = EncodecConfig.Encodec24Khz;
            var inputPath = @"models\encodec_48khz\encodec_24khz_clean_speech_1_ground_truth.wav";
            for (int i = 0; i < sconfig.TargetBandwidths.Length; i++)
            {
                sconfig.Bandwidth = sconfig.TargetBandwidths[i];
                var outputPath = $"encodec_output_24khz_clean_speech_1_{sconfig.TargetBandwidths[i].ToString()}kbps.wav";
                await EncodecEncodeDecode("models\\encodec_24khz\\pytorch_model.bin", inputPath, outputPath, sconfig);
                AudioVisualizer.CompareAudioSpectrograms(inputPath, outputPath, sconfig.SampleRate, $"spectrogram_encodec_24khz_clean_speech_1_{sconfig.TargetBandwidths[i].ToString()}kbps.png");
            }
        }

        private static async Task EncodeAllMusic(string addToFilenames = "")
        {
            var sconfig = EncodecConfig.Encodec48Khz;
            var inputPath = @"models\encodec_48khz\encodec_48khz_music_ground_truth_1.wav";
            for (int i = 0; i < sconfig.TargetBandwidths.Length; i++)
            {
                sconfig.Bandwidth = sconfig.TargetBandwidths[i];
                var outputPath = $"encodec_output_48khz_music_2_{sconfig.TargetBandwidths[i].ToString()}kbps_{addToFilenames}.wav";
                await EncodecEncodeDecode("models\\encodec_48khz\\pytorch_model.bin", inputPath, outputPath, sconfig);
                AudioVisualizer.CompareAudioSpectrograms(inputPath, outputPath, sconfig.SampleRate, $"spectrogram_encodec_48khz_music_1_{sconfig.TargetBandwidths[i].ToString()}kbps_{addToFilenames}.png");
            }
        }

        public static async Task CompressAllBandwidths(string inputPath, string addToFilenames = "", EncodecConfig? config = null)
        {
            config ??= EncodecConfig.Encodec48Khz;
            var khz = $"{config.SampleRate / 1000}khz";
            var modelPath = $"models\\encodec_{khz}\\pytorch_model.bin";
            var model = await NeuralCodecs.CreateEncodecAsync(modelPath, config);
            for (int i = 0; i < config.TargetBandwidths.Length; i++)
            {
                model.SetTargetBandwidth(config.TargetBandwidths[i]);
                await Compress(model, inputPath, addToFilenames, config);
            }
        }

        private static async Task Compress(string inputPath, string addToFilenames = "", EncodecConfig? config = null)
        {
            config ??= EncodecConfig.Encodec48Khz;
            var khz = $"{config.SampleRate / 1000}khz";
            var modelPath = $"models\\encodec_{khz}\\pytorch_model.bin";

            var model = await NeuralCodecs.CreateEncodecAsync(modelPath, config);

            await Compress(model, inputPath, addToFilenames, config);
        }

        public static async Task Compress(Encodec model, string inputPath, string addToFilenames = "", EncodecConfig? config = null)
        {
            config ??= EncodecConfig.Encodec48Khz;
            var khz = $"{config.SampleRate / 1000}khz";

            Tensor tensor = config.Channels switch
            {
                1 => LoadAudioTensor(inputPath, config.SampleRate, config.Channels).squeeze(0),
                2 => torch.tensor(LoadAndDeinterleaveWavMultidimensional(inputPath, config.SampleRate)),
                _ => throw new NotImplementedException("Only mono and stereo are supported")
            };

            tensor = tensor.to(model.Device);

            await EncodecCompressor.CompressToFileAsync(model, tensor,
                $"output_{khz}_{model.CurrentBandwidth}_compressed{(string.IsNullOrWhiteSpace(addToFilenames) ? "" : $"_{addToFilenames}")}.ecdc",
                true);

            Thread.Sleep(500);

            var (waveform, sampleRate) = await EncodecCompressor.DecompressFromFileAsync(
                $"output_{khz}_{model.CurrentBandwidth}_compressed{(string.IsNullOrWhiteSpace(addToFilenames) ? "" : $"_{addToFilenames}")}.ecdc",
                model.Device);

            SaveEncodecAudio(waveform, $"output_{khz}_{config.Bandwidth}_decompressed{(string.IsNullOrWhiteSpace(addToFilenames) ? "" : $"_{addToFilenames}")}.wav", sampleRate, rescale: false);
        }

        public static async Task SNACEncodeDecode(string modelPath, string inputPath, string outputPath, SNACConfig config, StatusContext? ctx = null)
        {
            using var scope = NewDisposeScope();
            if (cuda.is_available())
            {
                config.Device = DeviceConfiguration.CUDA();
            }

            Report("Creating Model...", ctx);
            var model = await NeuralCodecs.CreateSNACAsync(modelPath, config);

            Report("Loading audio...", ctx);
            var buffer = LoadAudio(inputPath, model.Config.SampleRate);

            Report("Encoding audio...", ctx);
            var codes = model.Encode(buffer);

            Report("Decoding codes...", ctx);
            var processedAudio = model.Decode(codes);

            Report("Saving Audio...", ctx);
            SaveAudio(outputPath, processedAudio.ToArray(), processedAudio.SampleRate, channels: 1);
        }

        public static async Task DACEncodeDecode(string modelPath, string inputPath, string outputPath, DACConfig config, bool useAudioSignal = false, StatusContext? ctx = null)
        {
            using var scope = NewDisposeScope();
            if (cuda.is_available())
            {
                config.Device = DeviceConfiguration.CUDA();
            }

            Report("Creating Model...", ctx);
            var model = await NeuralCodecs.CreateDACAsync(modelPath, config, null);

            Report("Loading audio...", ctx);
            Tensor audioTensor;
            if (useAudioSignal)
            {
                var audio = new AudioSignal(inputPath, device: config.Device.Type.ToString());

                audioTensor = audio.AudioData;
                Report("Encoding audio...", ctx);
                (var tAudio, var _, var _, var _, var _) = model.Encode(audioTensor);

                Report("Decoding audio...", ctx);
                var decoded = model.Decode(tAudio);
                Report("Saving Audio...", ctx);
                SaveAudio(outputPath, decoded.cpu().detach().data<float>().ToArray(), model.Config.SampleRate, channels: 1);
            }
            else
            {
                var buffer = LoadAudio(inputPath, model.Config.SampleRate);

                Report("Encoding audio...", ctx);
                var encoded = model.Encode(buffer);

                Report("Decoding audio...", ctx);
                var decoded = model.Decode(encoded);

                Report("Saving Audio...", ctx);
                SaveAudio(outputPath, decoded.ToArray(), decoded.SampleRate, channels: 1);
            }
        }

        public static async Task EncodecEncodeDecode(string modelPath, string inputPath, string outputPath, EncodecConfig config, StatusContext? ctx = null)
        {
            try
            {
                using var scope = NewDisposeScope();
                if (cuda.is_available())
                {
                    config.Device = DeviceConfiguration.CUDA();
                }

                Report("Creating Model...", ctx);
                var model = await NeuralCodecs.CreateEncodecAsync(modelPath, config);

                Report("Loading audio...", ctx);
                var audio = LoadEncodecAudio(inputPath, config.SampleRate, config.Channels);
                Report("Encoding audio...", ctx);
                List<EncodedFrame> encoded = model.Encode(audio);

                Report("Decoding audio...", ctx);
                var decoded = model.DecodeTensor(encoded);

                Report("Saving Audio...", ctx);
                SaveEncodecAudio(decoded, outputPath, model.Config.SampleRate, rescale: false);
            }
            catch (Exception e)
            {
                Debug.WriteLine(e);
                throw;
            }
        }

        public static async Task DiaTTS(string modelPath, string textInput, string outputPath, DiaConfig config, StatusContext? ctx = null)
        {
            try
            {
                using var scope = NewDisposeScope();
                if (cuda.is_available())
                {
                    config.Device = DeviceConfiguration.CUDA();
                }
                // Remove escape chars added for Spectre console
                textInput = textInput.Replace("[[", "[").Replace("]]", "]");

                Report("Creating Dia TTS Model...", ctx);
                var model = await NeuralCodecs.CreateDiaAsync(modelPath, config);

                Report($"Converting text to speech: \"{textInput.EscapeMarkup()}\"", ctx);
                var audio = model.Generate(textInput);

                Report("Saving generated audio...", ctx);
                Dia.SaveAudio(outputPath, audio);

                Report($"Text-to-speech completed successfully. Output saved to {outputPath}", ctx);
            }
            catch (Exception ex)
            {
                Report($"Error during TTS generation: {ex.Message}", ctx);
                Report($"Stack Trace: {ex.StackTrace}", ctx);
                throw;
            }
        }
        #region Audio Loading and Saving

        public static float[] LoadAndDeinterleaveWav(string filePath, int targetSampleRate, int bitDepth = 16)
        {
            if (bitDepth is not 16 and not 32)
            {
                throw new ArgumentException("Bit depth must be either 16 or 32");
            }

            using var reader = new WaveFileReader(filePath);
                if (reader.WaveFormat.Channels != 2)
                {
                    throw new ArgumentException("Input file must be stereo (2 channels)");
                }

                if (reader.WaveFormat.BitsPerSample != bitDepth)
                {
                    throw new ArgumentException($"Input file has {reader.WaveFormat.BitsPerSample} bits per sample, but {bitDepth} was requested");
                }
                if (reader.WaveFormat.SampleRate != targetSampleRate)
                {
                    throw new NotImplementedException("Encodec stereo resampling is not implemented");
                }

                int bytesPerSample = bitDepth / 8;
                long totalSamplesPerChannel = reader.Length / (bytesPerSample * 2);
                float[] result = new float[totalSamplesPerChannel * 2];

                byte[] audioData = new byte[reader.Length];

                if (reader.Read(audioData, 0, audioData.Length) == 0)
                {
                    throw new ArgumentException("Input file is empty");
                }

                if (bitDepth == 16)
                {
                    // convert value range -32768 to 32767 => -1.0 to 1.0
                    for (long i = 0; i < totalSamplesPerChannel; i++)
                    {
                        int leftOffset = (int)(i * 2 * bytesPerSample);
                        short leftSample = BitConverter.ToInt16(audioData, leftOffset);
                        result[i] = leftSample / 32768f;

                        // Get right channel sample and convert to float
                    int rightOffset = (int)((i * 2 * bytesPerSample) + bytesPerSample);
                        short rightSample = BitConverter.ToInt16(audioData, rightOffset);
                        result[i + totalSamplesPerChannel] = rightSample / 32768f;
                    }
                }
                else
                {
                    // Convert value range -2147483648 to 2147483647 => -1.0 to 1.0
                    for (long i = 0; i < totalSamplesPerChannel; i++)
                    {
                        int leftOffset = (int)(i * 2 * bytesPerSample);
                        int leftSample = BitConverter.ToInt32(audioData, leftOffset);
                        result[i] = leftSample / 2147483648f;

                    int rightOffset = (int)((i * 2 * bytesPerSample) + bytesPerSample);
                        int rightSample = BitConverter.ToInt32(audioData, rightOffset);
                        result[i + totalSamplesPerChannel] = rightSample / 2147483648f;
                    }
                }

                return result;
            }

        public static float[,] LoadAndDeinterleaveWavMultidimensional(string filePath, int targetSampleRate, int bitDepth = 16)
        {
            if (bitDepth is not 16 and not 32)
            {
                throw new ArgumentException("Bit depth must be either 16 or 32");
            }

            using var reader = new WaveFileReader(filePath);
                if (reader.WaveFormat.Channels != 2)
                {
                    throw new ArgumentException("Input file must be stereo (2 channels)");
                }

                if (reader.WaveFormat.BitsPerSample != bitDepth)
                {
                    throw new ArgumentException($"Input file has {reader.WaveFormat.BitsPerSample} bits per sample, but {bitDepth} was requested");
                }
                if (reader.WaveFormat.SampleRate != targetSampleRate)
                {
                    throw new NotImplementedException("Encodec stereo resampling is not implemented");
                }

                int bytesPerSample = bitDepth / 8;
                long totalSamplesPerChannel = reader.Length / (bytesPerSample * 2);
                float[,] result = new float[2, totalSamplesPerChannel];

                byte[] audioData = new byte[reader.Length];

                if (reader.Read(audioData, 0, audioData.Length) == 0)
                {
                    throw new ArgumentException("Input file is empty");
                }

                if (bitDepth == 16)
                {
                    // convert value range -32768 to 32767 => -1.0 to 1.0
                    for (long i = 0; i < totalSamplesPerChannel; i++)
                    {
                        int leftOffset = (int)(i * 2 * bytesPerSample);
                        short leftSample = BitConverter.ToInt16(audioData, leftOffset);
                        result[0, i] = leftSample / 32768f;

                        // Get right channel sample and convert to float
                    int rightOffset = (int)((i * 2 * bytesPerSample) + bytesPerSample);
                        short rightSample = BitConverter.ToInt16(audioData, rightOffset);
                        result[1, i] = rightSample / 32768f;
                    }
                }
                else
                {
                    // Convert value range -2147483648 to 2147483647 => -1.0 to 1.0
                    for (long i = 0; i < totalSamplesPerChannel; i++)
                    {
                        int leftOffset = (int)(i * 2 * bytesPerSample);
                        int leftSample = BitConverter.ToInt32(audioData, leftOffset);
                        result[0, i] = leftSample / 2147483648f;

                    int rightOffset = (int)((i * 2 * bytesPerSample) + bytesPerSample);
                        int rightSample = BitConverter.ToInt32(audioData, rightOffset);
                        result[1, i] = rightSample / 2147483648f;
                    }
                }

                return result;
            }

        public static void InterleaveAndSaveAudio(Tensor audioTensor, string outputPath, int channels, int sampleRate)
        {
            int samples = (int)audioTensor.size(-1);

            var format = WaveFormat.CreateCustomFormat(
                WaveFormatEncoding.Pcm,
                sampleRate,
                channels,
                sampleRate * channels * 2, // Average bytes per second
                channels * 2,              // Block align
                16);                       // Bits per sample

            using var writer = new WaveFileWriter(outputPath, format);
            float[][] channelData = new float[channels][];
            for (int ch = 0; ch < channels; ch++)
            {
                channelData[ch] = audioTensor[ch].data<float>().ToArray();
            }

            byte[] sampleBuffer = new byte[2]; // 16-bit samples
            for (int i = 0; i < samples; i++)
            {
                for (int ch = 0; ch < channels; ch++)
                {
                    // Convert float [-1,1] to short [−32,768, 32,767]
                    short value = (short)(channelData[ch][i] * 32767.0f);

                    // Convert to bytes (respecting endianness)
                    sampleBuffer[0] = (byte)(value & 0xFF); // Low byte
                    sampleBuffer[1] = (byte)((value >> 8) & 0xFF); // High byte

                    writer.Write(sampleBuffer, 0, sampleBuffer.Length);
                }
            }
        }

        public static float[] LoadEncodecAudio(string filePath, int sampleRate, int channels, int bitDepth = 16)
        {
            return channels switch
            {
                1 => LoadAudio(filePath, sampleRate, mono: true),
                2 => LoadAndDeinterleaveWav(filePath, sampleRate, bitDepth),
                _ => throw new ArgumentException("Unsupported number of channels"),
            };
        }

        public static void SaveEncodecAudio(Tensor audioTensor, string outputPath, int sampleRate, bool rescale = false)
        {
            if (audioTensor.dim() == 3)
            {
                audioTensor.squeeze_(0);
            }
            var audio = audioTensor.cpu().detach();
            int channels = (int)audio.size(-2);
            float limit = 0.99f;

            if (rescale)
            {
                var max = audio.abs().max().item<float>();
                if (max > 0)
                {
                    audio = audio.mul(Math.Min(limit / max, 1.0f));
                }
            }
            else
            {
                audio = audio.clamp(-limit, limit);
            }

            if (channels == 1)
            {
                SaveAudio(outputPath, audio.cpu().detach().data<float>().ToArray(), sampleRate, channels);
            }
            else if (channels == 2)
            {
                InterleaveAndSaveAudio(audio, outputPath, channels, sampleRate);
            }
            else
            {
                throw new ArgumentException($"Unsupported number of channels: {channels}");
            }
        }

        public static float[] LoadAudio(string path, int targetSampleRate, bool mono = true)
        {
            using var audioFile = new AudioFileReader(path);
            var buffer = new List<float>();
            var readBuffer = new float[audioFile.WaveFormat.SampleRate * 4];
            int samplesRead;
            while ((samplesRead = audioFile.Read(readBuffer.AsSpan(0, readBuffer.Length))) > 0)
            {
                buffer.AddRange(readBuffer.Take(samplesRead));
            }
            // Convert to mono, resample if necessary
            if (mono && audioFile.WaveFormat.Channels > 1)
            {
                buffer = AudioUtils.ConvertToMono(buffer, audioFile.WaveFormat.Channels);
            }
            if (audioFile.WaveFormat.SampleRate != targetSampleRate)
            {
                buffer = AudioUtils.ResampleLinear(buffer.ToArray(), audioFile.WaveFormat.SampleRate, targetSampleRate).ToList();
            }
            return buffer.ToArray();
        }

        public static void SaveAudio(string path, float[] buffer, int sampleRate, int channels)
        {
            using var writer = new WaveFileWriter(
                path,
                new WaveFormat(sampleRate, channels)
            );
            writer.WriteSamples(buffer, 0, buffer.Length);
        }

        public static Tensor LoadAudioTensor(string path, int? targetSampleRate = null, int targetChannels = 2)
        {
            using var reader = new AudioFileReader(path);

            // Read all samples
            var allSamples = new List<float>();
            var readBuffer = new float[reader.WaveFormat.SampleRate * reader.WaveFormat.Channels];
            int samplesRead;

            while ((samplesRead = reader.Read(readBuffer.AsSpan(0, readBuffer.Length))) > 0)
            {
                allSamples.AddRange(readBuffer.Take(samplesRead));
            }

            var samples = allSamples.ToArray();
            var inputChannels = reader.WaveFormat.Channels;
            var length = samples.Length / inputChannels;

            // Convert to tensor with shape [batch=1, channels, time]
            var audio = torch.tensor(samples).reshape(1, inputChannels, length);

            // Convert number of channels if needed
            if (targetChannels != inputChannels)
            {
                if (targetChannels == 1 && inputChannels == 2)
                {
                    // Stereo to mono
                    audio = audio.mean([1], keepdim: true);
                }
                else if (targetChannels == 2 && inputChannels == 1)
                {
                    // Mono to stereo
                    audio = audio.repeat(1, 2, 1);
                }
                else
                {
                    throw new ArgumentException($"Unsupported channel conversion {inputChannels}->{targetChannels}");
                }
            }

            // Resample if needed and requested
            if (targetSampleRate.HasValue && targetSampleRate.Value != reader.WaveFormat.SampleRate)
            {
                var scale = targetSampleRate.Value / (float)reader.WaveFormat.SampleRate;
                var newLength = (int)(audio.size(-1) * scale);
                audio = torch.nn.functional.interpolate(
                    audio,
                    size: new long[] { newLength },
                    mode: InterpolationMode.Linear,
                    align_corners: true);
            }

            return audio;
        }

        public static Tensor LoadAudio(string path, int? targetSampleRate = null, int? targetChannels = null)
        {
            using var reader = new AudioFileReader(path);
            var sampleRate = reader.WaveFormat.SampleRate;
            var channels = reader.WaveFormat.Channels;

            // Read all samples
            var buffer = new List<float>();
            var readBuffer = new float[reader.WaveFormat.SampleRate * channels];
            int samplesRead;
            while ((samplesRead = reader.Read(readBuffer.AsSpan(0, readBuffer.Length))) > 0)
            {
                buffer.AddRange(readBuffer.Take(samplesRead));
            }

            // Convert to tensor
            var audio = torch.tensor(buffer.ToArray())
                .reshape(1, channels, -1);

            // Resample if needed
            if (targetSampleRate.HasValue && targetSampleRate.Value != sampleRate)
            {
                // Simple linear resampling - could be improved with better algorithm
                var scale = targetSampleRate.Value / (float)sampleRate;
                var newLength = (int)(audio.size(-1) * scale);
                audio = torch.nn.functional.interpolate(
                    audio,
                    size: new long[] { newLength },
                    mode: InterpolationMode.Linear);
            }

            // Convert channels if needed
            if (targetChannels.HasValue && targetChannels.Value != channels)
            {
                if (targetChannels.Value == 1)
                {
                    // Convert to mono by averaging
                    audio = audio.mean([1], keepdim: true);
                }
                else if (targetChannels.Value == 2 && channels == 1)
                {
                    // Duplicate mono to stereo
                    audio = audio.repeat(1, 2, 1);
                }
                else
                {
                    throw new ArgumentException($"Unsupported channel conversion {channels}->{targetChannels.Value}");
                }
            }

            return audio;
        }

        #endregion Audio Loading and Saving

        private static void Report(string output, StatusContext? ctx = null)
        {
            if (ctx is null)
            {
                Console.WriteLine(output);
            }
            else
            {
                ctx.Status(output);
            }
        }

        // Helper method to validate the audio content
        public static void PrintAudioStats(Tensor audio, string label = "Audio")
        {
            var min = audio.min().item<float>();
            var max = audio.max().item<float>();
            var mean = audio.mean().item<float>();
            var std = audio.std().item<float>();

            Console.WriteLine($"{label} stats:");
            Console.WriteLine($"Shape: [{string.Join(", ", audio.shape)}]");
            Console.WriteLine($"Min: {min:F6}");
            Console.WriteLine($"Max: {max:F6}");
            Console.WriteLine($"Mean: {mean:F6}");
            Console.WriteLine($"Std: {std:F6}");

            // Print per-channel stats for stereo
            if (audio.size(1) == 2)
            {
                for (int c = 0; c < 2; c++)
                {
                    var channel = audio[0, c];
                    Console.WriteLine($"Channel {c}:");
                    Console.WriteLine($"  Min: {channel.min().item<float>():F6}");
                    Console.WriteLine($"  Max: {channel.max().item<float>():F6}");
                    Console.WriteLine($"  Mean: {channel.mean().item<float>():F6}");
                }
            }
        }

        public static void OpenImage(string imagePath)
        {
            try
            {
                var psi = new ProcessStartInfo();
                psi.UseShellExecute = true;

                if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
                {
                    psi.FileName = imagePath;
                }
                else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
                {
                    psi.FileName = "xdg-open";
                    psi.Arguments = imagePath;
                }
                else if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
                {
                    psi.FileName = "open";
                    psi.Arguments = imagePath;
                }
                else
                {
                    throw new PlatformNotSupportedException("Current OS platform is not supported.");
                }

                Process.Start(psi);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Failed to open image: {ex.Message}");
            }
        }

        /// <summary>
        /// Demonstrates Dia voice cloning capabilities using an audio prompt file.
        /// </summary>
        /// <param name="modelPath">Path to the Dia model weights</param>
        /// <param name="audioPromptPath">Path to the reference audio file (5-10 seconds recommended)</param>
        /// <param name="referenceTranscript">Transcript of the reference audio with proper [S1]/[S2] tags</param>
        /// <param name="targetText">Text to generate in the cloned voice</param>
        /// <param name="outputPath">Output path for the generated audio</param>
        /// <param name="config">Dia configuration</param>
        /// <param name="ctx">Optional status context for progress reporting</param>
        public static async Task DiaVoiceCloning(
            string modelPath, 
            string audioPromptPath, 
            string referenceTranscript, 
            string targetText, 
            string outputPath, 
            DiaConfig config, 
            StatusContext? ctx = null)
        {
            try
            {
                using (var scope = NewDisposeScope())
                {
                    if (cuda.is_available())
                    {
                        config.Device = DeviceConfiguration.CUDA();
                    }

                    // Remove escape chars added for Spectre console
                    referenceTranscript = referenceTranscript.Replace("[[", "[").Replace("]]", "]");
                    targetText = targetText.Replace("[[", "[").Replace("]]", "]");

                    // Validate reference audio exists
                    if (!File.Exists(audioPromptPath))
                    {
                        throw new FileNotFoundException($"Audio prompt file not found: {audioPromptPath}");
                    }

                    Report("Creating Dia TTS Model with DAC support for voice cloning...", ctx);
                    
                    // Enable DAC model loading for audio prompt processing
                    config.LoadDACModel = true;
                    config.Model.WeightDtype = "float16";

                    using var model = await NeuralCodecs.CreateDiaAsync(modelPath, config);

                    Report($"Loading audio prompt: {Path.GetFileName(audioPromptPath)}", ctx);
                    
                    // Construct the full text prompt: reference transcript + target text
                    var fullTextPrompt = $"{referenceTranscript.Trim()} {targetText.Trim()}";
                    
                    Report($"Reference transcript: \"{referenceTranscript.EscapeMarkup()}\"", ctx);
                    Report($"Target text: \"{targetText.EscapeMarkup()}\"", ctx);
                    Report("Generating speech with voice cloning...", ctx);

                    //var aud = tensor(LoadAudio(audioPromptPath, config.SampleRate, mono: true)); // Ensure audio is loaded for processing

                    // Generate audio with voice cloning using audio prompt
                    var audio = model.Generate(
                        text: fullTextPrompt,
                        maxTokens: null, // Let the model determine based on text length
                        cfgScale: 3.0f,
                        temperature: 1.2f,
                        topP: 0.95f,
                        cfgFilterTopK: 45,
                        audioPrompt: null,
                        audioPromptPath: audioPromptPath,
                        verbose: true);

                    Report("Saving cloned voice audio...", ctx);
                    Dia.SaveAudio(outputPath, audio);

                    // Get audio duration estimate (approximately 86 tokens per second)
                    var estimatedDuration = audio.Length / (float)config.SampleRate;
                    Report($"Voice cloning completed successfully!", ctx);
                    Report($"Output saved to: {outputPath}", ctx);
                    Report($"Generated audio duration: {estimatedDuration:F2} seconds", ctx);
                }
            }
            catch (Exception ex)
            {
                Report($"Error during voice cloning: {ex.Message}", ctx);
                Report($"Stack Trace: {ex.StackTrace}", ctx);
                throw;
            }
        }

        /// <summary>
        /// Demonstrates batch voice cloning with multiple target texts using the same reference voice.
        /// </summary>
        /// <param name="modelPath">Path to the Dia model weights</param>
        /// <param name="audioPromptPath">Path to the reference audio file</param>
        /// <param name="referenceTranscript">Transcript of the reference audio</param>
        /// <param name="targetTexts">List of texts to generate in the cloned voice</param>
        /// <param name="outputDirectory">Directory to save the generated audio files</param>
        /// <param name="config">Dia configuration</param>
        /// <param name="ctx">Optional status context for progress reporting</param>
        public static async Task DiaBatchVoiceCloning(
            string modelPath,
            string audioPromptPath,
            string referenceTranscript,
            List<string> targetTexts,
            string outputDirectory,
            DiaConfig config,
            StatusContext? ctx = null)
        {
            try
            {
                using (var scope = NewDisposeScope())
                {
                    if (cuda.is_available())
                    {
                        config.Device = DeviceConfiguration.CUDA();
                    }

                    // Ensure output directory exists
                    Directory.CreateDirectory(outputDirectory);

                    // Remove escape chars
                    referenceTranscript = referenceTranscript.Replace("[[", "[").Replace("]]", "]");
                    targetTexts = targetTexts.Select(t => t.Replace("[[", "[").Replace("]]", "]")).ToList();

                    // Validate reference audio exists
                    if (!File.Exists(audioPromptPath))
                    {
                        throw new FileNotFoundException($"Audio prompt file not found: {audioPromptPath}");
                    }

                    Report("Creating Dia TTS Model for batch voice cloning...", ctx);
                    config.LoadDACModel = true;
                    config.Model.WeightDtype = "float16";

                    // voice cloning seems to produce faster audio
                    config.DynamicSlowdownStartLength = 250;
                    using var model = await NeuralCodecs.CreateDiaAsync(modelPath, config);

                    // Prepare batch prompts
                    var fullTextPrompts = targetTexts
                        .Select(targetText => $"{referenceTranscript.Trim()} {targetText.Trim()}")
                        .ToList();

                    Report($"Processing {targetTexts.Count} texts with voice cloning...", ctx);
                    Report($"Reference: \"{referenceTranscript.EscapeMarkup()}\"", ctx);

                    // Prepare audio prompt paths for batch generation
                    var audioPromptPaths = Enumerable.Repeat(audioPromptPath, targetTexts.Count).ToList();


                    // Generate batch audio with voice cloning
                    var audioResults = model.Generate(
                        text: fullTextPrompts,
                        maxTokens: null,
                        cfgScale: 3.0f,
                        temperature: 1.2f,
                        topP: 0.95f,
                        cfgFilterTopK: 45,
                        audioPrompt: null,
                        audioPromptPath: audioPromptPaths,
                        verbose: true);

                    // Save each result
                    for (int i = 0; i < audioResults.Count; i++)
                    {
                        var outputPath = Path.Combine(outputDirectory, $"cloned_voice_{i + 1:D3}.wav");
                        Dia.SaveAudio(outputPath, audioResults[i]);
                        
                        var duration = audioResults[i].Length / (float)config.SampleRate;
                        Report($"Saved cloned voice {i + 1}/{audioResults.Count}: {Path.GetFileName(outputPath)} ({duration:F2}s)", ctx);
                    }

                    Report($"Batch voice cloning completed! {audioResults.Count} files saved to: {outputDirectory}", ctx);
                }
            }
            catch (Exception ex)
            {
                Report($"Error during batch voice cloning: {ex.Message}", ctx);
                Report($"Stack Trace: {ex.StackTrace}", ctx);
                throw;
            }
        }
    }
}