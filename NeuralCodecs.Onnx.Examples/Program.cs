using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using Spectre.Console;
using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// NeuralCodecs ONNX Examples - Interactive console application for testing TTS and audio codec models.
/// 
/// Features:
/// - Interactive model selection with Spectre.Console UI
/// - Configurable sample rates and model paths
/// - Default configurations for each model
/// - Input/output file path selection with validation
/// - Batch processing and testing capabilities
/// </summary>
internal class Program
{
    private static async Task<int> Main(string[] args)
    {
        if (SmokeRunner.IsSmokeCommand(args))
            return await SmokeRunner.RunAsync(args);
        if (args.Contains("--dac-variants"))
            return await RunDacVariantsAsync(args);

        try
        {
            while (true)
            {
                AnsiConsole.Clear();
                AnsiConsole.Write(new FigletText("Neural Codecs").Centered().Color(Spectre.Console.Color.Blue));
                AnsiConsole.WriteLine();

                var model = AnsiConsole.Prompt(
                    new SelectionPrompt<string>()
                        .Title("Choose your [green]model[/]:")
                        .PageSize(10)
                        .AddChoices(new[]
                        {
                            "Chatterbox TTS",
                            "OuteTTS",
                            "Maya1 TTS",
                            "NeuTTS",
                            "Qwen3 TTS",
                            "Parakeet (ASR)",
                            "Supertonic TTS",
                            "DAC (Audio Codec)",
                            "Mimi (Audio Codec)",
                            "NeMo Nano (Audio Codec)",
                            "Other models (smoke run)",
                            "Run All Tests",
                            "Exit"
                        }));

                if (model == "Exit")
                    break;

                if (model == "Run All Tests")
                {
                    await RunAllTests();
                    continue;
                }

                if (model == "Other models (smoke run)")
                {
                    await RunSmokeModel();
                    AnsiConsole.WriteLine();
                    if (!AnsiConsole.Confirm("Would you like to test another model?"))
                        break;
                    continue;
                }

                // Get configuration for the selected model
                var (modelPath, config) = GetModelConfiguration(model);

                if (modelPath == null || config == null)
                    continue;

                try
                {
                    AnsiConsole.MarkupLine($"[green]Loading {model}...[/]");

                    await AnsiConsole.Status()
                        .StartAsync("Processing...", async ctx =>
                        {
                            ctx.Spinner(Spinner.Known.Dots);
                            await RunModelExample(model, modelPath, config, ctx);
                        });

                    AnsiConsole.MarkupLine("[green]✓ Processing completed successfully[/]");
                }
                catch (Exception ex)
                {
                    AnsiConsole.MarkupLine($"[red]✗ Error: {Markup.Escape(ex.Message)}[/]");
                    if (ex.InnerException != null)
                        AnsiConsole.MarkupLine($"[yellow]Details: {Markup.Escape(ex.InnerException.Message)}[/]");
                }

                AnsiConsole.WriteLine();
                if (!AnsiConsole.Confirm("Would you like to test another model?"))
                    break;
            }

            AnsiConsole.MarkupLine("[blue]Exiting...[/]");
            return 0;
        }
        catch (Exception ex)
        {
            AnsiConsole.MarkupLine($"[red]Fatal error: {Markup.Escape(ex.Message)}[/]");
            return 1;
        }
    }

    private static (string? modelPath, string? config) GetModelConfiguration(string model)
    {
        // Define default paths and configurations for each model
        var (defaultPath, configOptions) = model switch
        {
            "Chatterbox TTS" => (
                ExampleSettings.Current.Chatterbox.ModelDirectory,
                new[] { "Default", "Voice Cloning", "Compare Settings" }
            ),
            "OuteTTS" => (
                ExampleSettings.Current.OuteTts.ModelDirectory,
                new[] { "Default", "Speaker Cloning", "Custom Speaker", "Prompt Formatting" }
            ),
            "Maya1 TTS" => (
                ExampleSettings.Current.Maya1.ModelDirectory,
                new[] { "Default", "Voice Description", "Custom Parameters", "Long-form" }
            ),
            "NeuTTS" => (
                ExampleSettings.Current.NeuTts.ModelDirectory,
                new[] { "Default" }
            ),
            "Qwen3 TTS" => (
                ExampleSettings.Current.Qwen3.ModelDirectory,
                new[] { "Default", "Voice Cloning", "Streaming", "Batch" }
            ),
            "Parakeet (ASR)" => (
                ExampleSettings.Current.Parakeet.ModelPath,
                new[] { "Basic", "Batch Processing" }
            ),
            "Supertonic TTS" => (
                ExampleSettings.Current.Supertonic.ModelDirectory,
                new[] { "Default", "Custom Options", "Batch Processing" }
            ),
            "DAC (Audio Codec)" => (
                ExampleSettings.Current.Dac.ModelDirectory,
                new[] { "16kHz", "24kHz", "44.1kHz", "Speech", "All variants" }
            ),
            "Mimi (Audio Codec)" => (
                ExampleSettings.Current.Mimi.ModelDirectory,
                new[] { "Default" }
            ),
            "NeMo Nano (Audio Codec)" => (
                ExampleSettings.Current.NeMoNano.ModelDirectory,
                new[] { "Default" }
            ),
            _ => ((string?)null, Array.Empty<string>())
        };

        if (defaultPath == null)
            return (null, null);

        // Ask if user wants custom path
        bool useCustomPath = AnsiConsole.Confirm("Use custom model path?", defaultValue: false);
        string modelPath;

        if (useCustomPath)
        {
            modelPath = AnsiConsole.Prompt(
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
            modelPath = defaultPath;
            AnsiConsole.MarkupLine($"Using default path: [yellow]{modelPath}[/]");
        }

        // Select configuration
        var config = AnsiConsole.Prompt(
            new SelectionPrompt<string>()
                .Title($"Select [green]configuration[/] for {model}:")
                .AddChoices(configOptions));

        return (modelPath, config);
    }

    private static async Task RunModelExample(string model, string modelPath, string config, StatusContext ctx)
    {
        ctx.Status($"[green]Running {model}...[/]");

        switch (model)
        {
            case "Chatterbox TTS":
                switch (config)
                {
                    case "Voice Cloning":
                        await ChatterboxExample.RunVoiceCloningAsync(modelPath);
                        break;
                    case "Compare Settings":
                        await ChatterboxExample.CompareGenerationSettingsAsync(modelPath);
                        break;
                    default:
                        await ChatterboxExample.RunBasicInference(modelPath);
                        break;
                }
                break;

            case "OuteTTS":
                switch (config)
                {
                    case "Speaker Cloning":
                        await OuteTtsExample.RunSpeakerCloningAsync(modelPath);
                        break;
                    case "Custom Speaker":
                        await OuteTtsExample.RunCustomSpeakerAsync(modelPath);
                        break;
                    case "Prompt Formatting":
                        await OuteTtsExample.RunPromptFormattingTestAsync(modelPath);
                        break;
                    default:
                        await OuteTtsExample.RunBasicGenerationAsync(modelPath);
                        break;
                }
                break;

            case "Maya1 TTS":
                switch (config)
                {
                    case "Voice Description":
                        Maya1Example.RunVoiceDescriptionExample(modelPath);
                        break;
                    case "Custom Parameters":
                        Maya1Example.RunCustomParametersExample(modelPath);
                        break;
                    case "Long-form":
                        Maya1Example.RunLongFormExample(modelPath);
                        break;
                    default:
                        await Maya1Example.RunBasicGenerationAsync(modelPath);
                        break;
                }
                break;

            case "NeuTTS":
                await NeuTtsExample.RunExamplesAsync(modelPath);
                break;

            case "Qwen3 TTS":
                switch (config)
                {
                    case "Voice Cloning":
                        await Qwen3TtsExample.RunVoiceCloningAsync(modelPath);
                        break;
                    case "Streaming":
                        await Qwen3TtsExample.RunStreamingAsync(modelPath);
                        break;
                    case "Batch":
                        await Qwen3TtsExample.RunBatchAsync(modelPath);
                        break;
                    default:
                        await Qwen3TtsExample.RunBasicGenerationAsync(modelPath);
                        break;
                }
                break;

            case "Parakeet (ASR)":
                if (config == "Batch Processing")
                    await ParakeetExample.BatchTranscriptionExampleAsync(modelPath);
                else
                    await ParakeetExample.BasicTranscriptionExampleAsync(modelPath);
                break;

            case "Supertonic TTS":
                switch (config)
                {
                    case "Custom Options":
                        await SupertonicExample.RunCustomOptionsExampleAsync(modelPath);
                        break;
                    case "Batch Processing":
                        await SupertonicExample.RunBatchProcessingExampleAsync(modelPath);
                        break;
                    default:
                        await SupertonicExample.RunBasicGenerationAsync(modelPath);
                        break;
                }
                break;

            case "DAC (Audio Codec)":
                if (config == "All variants")
                {
                    var audio = ExampleSettings.Current.Audio;
                    await DacExample.RunAllVariantsAsync([audio.InputPath, audio.SpeechSamplePath],
                        Path.Combine("output", "dac"), useGpu: true);
                    break;
                }

                // The default path is the 16 kHz export, so each variant uses its own directory.
                // A custom path is used as given. Both read the config from the export's config.json.
                var dacDirectory = modelPath == ExampleSettings.Current.Dac.ModelDirectory
                    ? DacExample.VariantDirectory(config)
                    : modelPath;
                await DacExample.RunDacExampleAsync(dacDirectory, outputAudioPath: $"output_dac_{config}.wav");
                break;

            case "Mimi (Audio Codec)":
                await MimiExample.RunBasicExampleAsync(modelPath);
                break;

            case "NeMo Nano (Audio Codec)":
                await NeMoNanoExample.RunFullPipelineAsync(modelPath);
                break;

            default:
                throw new InvalidOperationException($"Unknown model: {model}");
        }
    }

    /// <summary>Models that only have a smoke run, with the smoke runner name for each.</summary>
    private static readonly (string Label, string Name)[] SmokeModels =
    [
        ("SNAC (Audio Codec)", "snac"),
        ("Orpheus TTS", "orpheus"),
        ("Kokoro TTS", "kokoro"),
        ("KittenTTS", "kitten"),
        ("Piper TTS", "piper"),
        ("PocketTTS", "pockettts"),
        ("OmniVoice TTS", "omnivoice"),
        ("Nemotron (Streaming ASR)", "nemotron"),
    ];

    /// <summary>
    /// Runs one of the models without a dedicated example: it loads the model with the paths in appsettings,
    /// synthesizes or transcribes a short sample, and saves the audio under smoke_output.
    /// </summary>
    private static async Task RunSmokeModel()
    {
        var label = AnsiConsole.Prompt(
            new SelectionPrompt<string>()
                .Title("Choose a [green]model[/]:")
                .PageSize(12)
                .AddChoices(SmokeModels.Select(m => m.Label)));
        var name = SmokeModels.First(m => m.Label == label).Name;
        var device = AnsiConsole.Prompt(
            new SelectionPrompt<string>()
                .Title("Choose a [green]device[/]:")
                .AddChoices("CUDA", "CPU"));

        try
        {
            string summary = "";
            await AnsiConsole.Status().StartAsync($"Running {label}...", async ctx =>
            {
                ctx.Spinner(Spinner.Known.Dots);
                summary = await SmokeRunner.RunSingleAsync(name, device == "CUDA");
            });
            AnsiConsole.MarkupLine($"[green]✓ {Markup.Escape(summary)}[/]");
        }
        catch (Exception ex)
        {
            AnsiConsole.MarkupLine($"[red]✗ Error: {Markup.Escape(ex.Message)}[/]");
        }
    }

    /// <summary>
    /// Non-interactive DAC run over every variant.
    /// Usage: --dac-variants [--device cuda|cpu] [--output dir] [input.wav ...]
    /// Without inputs it uses Audio.InputPath and Audio.SpeechSamplePath from the settings.
    /// </summary>
    private static async Task<int> RunDacVariantsAsync(string[] args)
    {
        string? device = null, output = null;
        var inputs = new List<string>();
        for (var i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--dac-variants":
                    break;
                case "--device" when i + 1 < args.Length:
                    device = args[++i];
                    break;
                case "--output" when i + 1 < args.Length:
                    output = args[++i];
                    break;
                default:
                    inputs.Add(args[i]);
                    break;
            }
        }

        if (device is not (null or "cuda" or "cpu"))
        {
            Console.Error.WriteLine($"Unknown device '{device}'. Use cuda or cpu.");
            return 2;
        }
        if (inputs.Count == 0)
            inputs = [ExampleSettings.Current.Audio.InputPath, ExampleSettings.Current.Audio.SpeechSamplePath];
        var missing = inputs.Where(path => !File.Exists(path)).ToArray();
        if (missing.Length > 0)
        {
            Console.Error.WriteLine($"Input not found: {string.Join(", ", missing)}");
            return 2;
        }

        await DacExample.RunAllVariantsAsync(inputs, Path.GetFullPath(output ?? Path.Combine("output", "dac")), device != "cpu");
        return 0;
    }

    private static async Task RunAllTests()
    {
        AnsiConsole.Clear();
        AnsiConsole.Write(new FigletText("Running All Tests").Centered().Color(Spectre.Console.Color.Yellow));
        AnsiConsole.WriteLine();

        var tests = new List<(string name, string modelPath, Func<string, Task> action)>
        {
            ("Chatterbox", ExampleSettings.Current.Chatterbox.ModelDirectory, p => ChatterboxExample.RunBasicInference(p)),
            ("OuteTTS", ExampleSettings.Current.OuteTts.ModelDirectory, p => OuteTtsExample.RunBasicGenerationAsync(p)),
            ("Maya1", ExampleSettings.Current.Maya1.ModelDirectory, p => Maya1Example.RunBasicGenerationAsync(p)),
            ("NeuTTS", ExampleSettings.Current.NeuTts.ModelDirectory, p => NeuTtsExample.RunExamplesAsync(p)),
            ("Parakeet", ExampleSettings.Current.Parakeet.ModelPath, p => ParakeetExample.BasicTranscriptionExampleAsync(p)),
            ("Supertonic", ExampleSettings.Current.Supertonic.ModelDirectory, p => SupertonicExample.RunBasicGenerationAsync(p)),
            ("DAC", ExampleSettings.Current.Dac.ModelDirectory, p => DacExample.RunDacExampleAsync(p)),
            ("Mimi", ExampleSettings.Current.Mimi.ModelDirectory, p => MimiExample.RunBasicExampleAsync(p)),
            ("NeMo Nano", ExampleSettings.Current.NeMoNano.ModelDirectory, p => NeMoNanoExample.RunFullPipelineAsync(p)),
        };

        int passed = 0;
        int failed = 0;

        var table = new Table()
            .AddColumn("Model")
            .AddColumn("Status")
            .AddColumn("Result");

        foreach (var (name, modelPath, action) in tests)
        {
            try
            {
                await action(modelPath);
                table.AddRow(name, "[green]✓ Passed[/]", "Completed successfully");
                passed++;
            }
            catch (Exception ex)
            {
                table.AddRow(name, "[red]✗ Failed[/]", $"[red]{Markup.Escape(ex.Message)}[/]");
                failed++;
            }
        }

        AnsiConsole.Write(table);
        AnsiConsole.WriteLine();

        var summary = new Panel($"[green]Passed:[/] {passed}  [red]Failed:[/] {failed}  [yellow]Total:[/] {tests.Count}")
            .Header("[bold blue]Test Summary[/]")
            .Expand();

        AnsiConsole.Write(summary);
        AnsiConsole.WriteLine();

        AnsiConsole.Confirm("Continue to main menu?");
    }
}