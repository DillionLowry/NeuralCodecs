using NAudio.Wave;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using System.Diagnostics;
using System.Text.Json;
using QwenTts = NeuralCodecs.Onnx.Models.Qwen3Tts;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Non-interactive smoke runner. Loads each model once, runs inference one or more times, validates
/// the output, and reports failures through the process exit code.
///
/// Usage: --smoke [--model name[,name]] [--device cuda|cpu] [--runs n] [--output dir] [--text prompt] | --list
/// </summary>
/// <remarks>
/// Model load time is reported separately and excluded from RTF. The first inference includes
/// one-time warm-up (CUDA kernel selection, allocator growth), so with --runs above 1 the reported
/// RTF is the median of the later runs and the first run is reported as ColdRtf.
/// </remarks>
public static class SmokeRunner
{
    private const string DefaultSpeechText = "Hello, this is a short test of neural text to speech.";
    private static string SpeechText = DefaultSpeechText;
    private const double MinRms = 1e-3;
    private const double MinSeconds = 0.25;

    /// <summary>One inference result. <paramref name="InputSeconds"/> is the input audio length for ASR.</summary>
    private sealed record SmokeOutput(float[]? Audio, int SampleRate, string? Text = null, double? InputSeconds = null);

    /// <summary>A loaded model and the inference to run on it.</summary>
    private sealed record SmokeCase(IDisposable Model, Func<Task<SmokeOutput>> Infer);

    private sealed record SmokeResult(
        string Model, bool Passed, string Device, int Runs, double Seconds, double? LoadSeconds,
        double[]? RunSeconds, double[]? RunAudioSeconds, double? AudioSeconds, double? Rtf, double? ColdRtf,
        double? Rms, double? Peak, string? Text, string? OutputPath, string? Error);

    private static readonly IReadOnlyDictionary<string, Func<bool, string, SmokeCase>> Cases =
        new Dictionary<string, Func<bool, string, SmokeCase>>(StringComparer.OrdinalIgnoreCase)
        {
            ["dac"] = (gpu, output) => LoadDac("16kHz", "dac", gpu, output),
            ["dac-24khz"] = (gpu, output) => LoadDac("24kHz", "dac-24khz", gpu, output),
            ["dac-44khz"] = (gpu, output) => LoadDac("44.1kHz", "dac-44khz", gpu, output),
            ["dac-speech"] = (gpu, output) => LoadDac("Speech", "dac-speech", gpu, output),
            ["snac"] = LoadSnac,
            ["mimi"] = LoadMimi,
            ["nemo-nano"] = LoadNeMoNano,
            ["neucodec"] = LoadNeuCodec,
            ["parakeet"] = LoadParakeet,
            ["supertonic"] = LoadSupertonic,
            ["chatterbox"] = (gpu, _) => LoadChatterbox(ExampleSettings.Current.Chatterbox.StandardModelDirectory, gpu),
            ["chatterbox-turbo"] = (gpu, _) => LoadChatterbox(ExampleSettings.Current.Chatterbox.TurboModelDirectory, gpu),
            ["outetts"] = LoadOuteTts,
            ["orpheus"] = LoadOrpheus,
            ["maya1"] = LoadMaya1,
            ["neutts"] = LoadNeuTts,
            ["qwen3"] = LoadQwen3,
            ["kokoro"] = LoadKokoro,
            ["nemotron"] = LoadNemotron,
            ["piper"] = LoadPiper,
            ["kitten"] = LoadKitten,
            ["pockettts"] = LoadPocketTts,
            ["omnivoice"] = LoadOmniVoice,
        };

    /// <summary>Names of the models the smoke runner can load, in menu order.</summary>
    public static IReadOnlyCollection<string> ModelNames => [.. Cases.Keys];

    /// <summary>
    /// Runs one model once, writes its audio to <paramref name="outputDir"/>, and returns a one-line summary.
    /// Used by the interactive menu.
    /// </summary>
    /// <param name="name">A name from <see cref="ModelNames"/>.</param>
    /// <param name="gpu">Whether to run on CUDA.</param>
    /// <param name="outputDir">Directory for the output WAV.</param>
    /// <exception cref="InvalidOperationException">The model failed to load or produced invalid output.</exception>
    public static async Task<string> RunSingleAsync(string name, bool gpu, string outputDir = "smoke_output")
    {
        if (!Cases.ContainsKey(name))
            throw new ArgumentException($"Unknown model '{name}'. Known models: {string.Join(", ", Cases.Keys)}.", nameof(name));

        var directory = Path.GetFullPath(outputDir);
        Directory.CreateDirectory(directory);
        var result = await RunCaseAsync(name, gpu ? "cuda" : "cpu", 1, directory);
        if (!result.Passed)
            throw new InvalidOperationException(result.Error);

        return result.Text is null
            ? $"{name}: {result.AudioSeconds:F2}s of audio in {result.RunSeconds![0]:F2}s (RTF {result.Rtf:F3}), saved to {result.OutputPath}"
            : $"{name}: \"{result.Text}\" ({result.AudioSeconds:F2}s of input in {result.RunSeconds![0]:F2}s)";
    }

    public static bool IsSmokeCommand(string[] args) => args.Contains("--smoke") || args.Contains("--list");

    public static async Task<int> RunAsync(string[] args)
    {
        if (args.Contains("--list"))
        {
            foreach (var name in Cases.Keys)
                Console.WriteLine(name);
            return 0;
        }

        var device = GetOption(args, "--device") ?? "cuda";
        if (device is not ("cuda" or "cpu"))
        {
            Console.Error.WriteLine($"Unknown device '{device}'. Use cuda or cpu.");
            return 2;
        }

        var runsText = GetOption(args, "--runs") ?? "1";
        if (!int.TryParse(runsText, out var runs) || runs < 1)
        {
            Console.Error.WriteLine($"Invalid --runs '{runsText}'. Use a positive integer.");
            return 2;
        }

        SpeechText = GetOption(args, "--text") ?? DefaultSpeechText;
        var outputDir = Path.GetFullPath(GetOption(args, "--output") ?? "smoke_output");
        Directory.CreateDirectory(outputDir);

        var requested = GetOption(args, "--model")?.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            ?? Cases.Keys.ToArray();
        var unknown = requested.Where(name => !Cases.ContainsKey(name)).ToArray();
        if (unknown.Length > 0)
        {
            Console.Error.WriteLine($"Unknown model(s): {string.Join(", ", unknown)}. Use --list.");
            return 2;
        }

        var results = new List<SmokeResult>();
        foreach (var name in requested)
        {
            var result = await RunCaseAsync(name, device, runs, outputDir);
            results.Add(result);
            Console.WriteLine(result.Passed
                ? $"PASS {name} load={result.LoadSeconds:F1}s infer={result.RunSeconds![^1]:F2}s audio={result.AudioSeconds:F2}s rtf={result.Rtf:F3} cold_rtf={result.ColdRtf:F3}" +
                  (result.Text is null ? $" rms={result.Rms:F4} peak={result.Peak:F3}" : $" text=\"{result.Text}\"")
                : $"FAIL {name} time={result.Seconds:F1}s error={result.Error}");
        }

        var reportPath = Path.Combine(outputDir, $"smoke_results_{device}_{string.Join("_", requested)}.json");
        await File.WriteAllTextAsync(reportPath, JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true }));
        return results.All(r => r.Passed) ? 0 : 1;
    }

    private static async Task<SmokeResult> RunCaseAsync(string name, string device, int runs, string outputDir)
    {
        var total = Stopwatch.StartNew();
        double? loadSeconds = null;
        SmokeCase? smokeCase = null;
        try
        {
            var load = Stopwatch.StartNew();
            smokeCase = Cases[name](device == "cuda", outputDir);
            loadSeconds = load.Elapsed.TotalSeconds;

            var runSeconds = new double[runs];
            var runAudioSeconds = new double[runs];
            SmokeOutput output = null!;
            for (var run = 0; run < runs; run++)
            {
                var timer = Stopwatch.StartNew();
                output = await smokeCase.Infer();
                runSeconds[run] = timer.Elapsed.TotalSeconds;
                runAudioSeconds[run] = Validate(output, out _, out _);
            }

            var warm = runs > 1 ? Enumerable.Range(1, runs - 1) : Enumerable.Range(0, 1);
            var rtf = Median(warm.Select(i => runSeconds[i] / runAudioSeconds[i]));
            var coldRtf = runSeconds[0] / runAudioSeconds[0];
            var audioSeconds = Validate(output, out var rms, out var peak);

            string? path = null;
            if (output.Audio is { } audio)
            {
                path = Path.Combine(outputDir, $"{name}.wav");
                using var writer = new WaveFileWriter(path, WaveFormat.CreateIeeeFloatWaveFormat(output.SampleRate, 1));
                writer.WriteSamples(audio, 0, audio.Length);
            }

            return new SmokeResult(name, true, device, runs, total.Elapsed.TotalSeconds, loadSeconds, runSeconds, runAudioSeconds,
                audioSeconds, rtf, coldRtf, rms, peak, output.Text, path, null);
        }
        catch (Exception ex)
        {
            return new SmokeResult(name, false, device, runs, total.Elapsed.TotalSeconds, loadSeconds, null, null,
                null, null, null, null, null, null, null, ex.GetBaseException().Message);
        }
        finally
        {
            smokeCase?.Model.Dispose();
        }
    }

    /// <summary>Validates one output and returns the audio duration the RTF is measured against.</summary>
    private static double Validate(SmokeOutput output, out double? rms, out double? peak)
    {
        rms = null;
        peak = null;
        if (output.Text is not null)
        {
            if (string.IsNullOrWhiteSpace(output.Text))
                throw new InvalidOperationException("Transcription is empty.");
            return output.InputSeconds ?? throw new InvalidOperationException("ASR case did not report its input duration.");
        }

        var audio = output.Audio ?? throw new InvalidOperationException("Model returned no audio.");
        var (audioRms, audioPeak) = ValidateAudio(audio, output.SampleRate);
        rms = audioRms;
        peak = audioPeak;
        return audio.Length / (double)output.SampleRate;
    }

    private static double Median(IEnumerable<double> values)
    {
        var sorted = values.Order().ToArray();
        return sorted.Length % 2 == 1
            ? sorted[sorted.Length / 2]
            : (sorted[sorted.Length / 2 - 1] + sorted[sorted.Length / 2]) / 2;
    }

    private static (double Rms, double Peak) ValidateAudio(float[] audio, int sampleRate)
    {
        if (audio.Length == 0)
            throw new InvalidOperationException("Audio is empty.");

        double sum = 0, peak = 0;
        foreach (var sample in audio)
        {
            if (!float.IsFinite(sample))
                throw new InvalidOperationException("Audio contains NaN or Infinity.");
            sum += sample * sample;
            peak = Math.Max(peak, Math.Abs(sample));
        }

        var rms = Math.Sqrt(sum / audio.Length);
        var seconds = audio.Length / (double)sampleRate;
        if (seconds < MinSeconds)
            throw new InvalidOperationException($"Audio is too short: {seconds:F3}s.");
        if (rms < MinRms)
            throw new InvalidOperationException($"Audio is effectively silent: RMS {rms:E2}.");
        return (rms, peak);
    }

    private static string? GetOption(string[] args, string name)
    {
        var index = Array.IndexOf(args, name);
        return index >= 0 && index + 1 < args.Length ? args[index + 1] : null;
    }

    private static OnnxRuntimeOptions Runtime(bool gpu) => gpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu;

    private static string TempWav(string outputDir, string name) => Path.Combine(outputDir, $"{name}_roundtrip.wav");

    private static double AudioFileSeconds(string path)
    {
        using var reader = new AudioFileReader(path);
        return reader.TotalTime.TotalSeconds;
    }

    private static SmokeCase LoadDac(string variant, string name, bool gpu, string outputDir)
    {
        var dir = DacExample.VariantDirectory(variant);
        var model = new Dac(Path.Combine(dir, "encoder_model.onnx"), Path.Combine(dir, "decoder_model.onnx"), runtimeOptions: Runtime(gpu));
        return new SmokeCase(model, async () =>
            new SmokeOutput((await model.ProcessAudioFileAsync(ExampleSettings.Current.Audio.InputPath, TempWav(outputDir, name))).ToArray(), model.OutputSampleRate));
    }

    private static SmokeCase LoadSnac(bool gpu, string outputDir)
    {
        var settings = ExampleSettings.Current.Snac;
        var model = new Snac(settings.EncoderPath, settings.DecoderPath, SnacConfig.Snac24kHz, Runtime(gpu));
        return new SmokeCase(model, async () =>
            new SmokeOutput((await model.ProcessAudioFileAsync(ExampleSettings.Current.Audio.InputPath, TempWav(outputDir, "snac"))).ToArray(), model.OutputSampleRate));
    }

    private static SmokeCase LoadMimi(bool gpu, string outputDir)
    {
        var settings = ExampleSettings.Current.Mimi;
        var model = new Mimi(settings.EncoderPath, settings.DecoderPath, runtimeOptions: Runtime(gpu));
        return new SmokeCase(model, async () =>
            new SmokeOutput((await model.ProcessAudioFileAsync(ExampleSettings.Current.Audio.InputPath, TempWav(outputDir, "mimi"))).ToArray(), model.OutputSampleRate));
    }

    private static SmokeCase LoadNeMoNano(bool gpu, string outputDir)
    {
        var settings = ExampleSettings.Current.NeMoNano;
        var model = new NeMoNano(settings.EncoderPath, settings.DecoderPath, runtimeOptions: Runtime(gpu));
        return new SmokeCase(model, async () =>
            new SmokeOutput((await model.ProcessAudioFileAsync(ExampleSettings.Current.Audio.SpeechSamplePath, TempWav(outputDir, "nemo-nano"))).ToArray(), model.OutputSampleRate));
    }

    private static SmokeCase LoadNeuCodec(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.NeuTts;
        var codes = NeuTts.LoadReferenceCodes(settings.ReferenceCodesPath);
        var model = new NeuCodec(settings.CodecModelPath, runtimeOptions: Runtime(gpu));
        return new SmokeCase(model, () => Task.FromResult(new SmokeOutput(model.Decode(new global::NeuralCodecs.Core.AudioCodes(codes, 1, codes.Length)).ToArray(), NeuCodec.SampleRate)));
    }

    private static SmokeCase LoadParakeet(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Parakeet;
        var model = new ParakeetCtc(settings.ModelPath, ParakeetConfig.Parakeet06B, runtimeOptions: Runtime(gpu));
        var inputSeconds = AudioFileSeconds(settings.SampleAudioPath);
        return new SmokeCase(model, () =>
            Task.FromResult(new SmokeOutput(null, 16000, model.TranscribeFile(settings.SampleAudioPath).Text, inputSeconds)));
    }

    private static SmokeCase LoadSupertonic(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Supertonic;
        var model = new Supertonic(settings.ModelDirectory, Runtime(gpu));
        var voice = Supertonic.LoadVoiceStyle(settings.MaleVoiceStylePath);
        return new SmokeCase(model, () => Task.FromResult(new SmokeOutput(model.Generate(SpeechText, new SupertonicGenerationOptions { VoiceStyle = voice }).Samples.ToArray(), model.SampleRate)));
    }

    private static SmokeCase LoadChatterbox(string modelDirectory, bool gpu)
    {
        var model = new Chatterbox(modelDirectory, Runtime(gpu));
        return new SmokeCase(model, () =>
            Task.FromResult(new SmokeOutput(model.Generate(SpeechText, new ChatterboxGenerationOptions
            {
                TargetVoicePath = ExampleSettings.Current.Chatterbox.DefaultVoicePath
            }).Samples.ToArray(), 24000)));
    }

    private static SmokeCase LoadOuteTts(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.OuteTts;
        var model = new OuteTts(settings.ModelDirectory, settings.DacDecoderPath, Runtime(gpu));
        return new SmokeCase(model, () => Task.FromResult(new SmokeOutput(model.Generate(SpeechText).Samples.ToArray(), 24000)));
    }

    private static SmokeCase LoadOrpheus(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Orpheus;
        var model = new Orpheus(settings.ModelDirectory, settings.SnacDecoderPath, Runtime(gpu));
        var options = new OrpheusGenerationOptions
        {
            Voice = OrpheusVoices.Tara,
            TopP = 0.95f,
            Temperature = 0.8f,
            RepetitionPenalty = 1.2f,
            MaxNewTokens = 4000
        };
        return new SmokeCase(model, () => Task.FromResult(new SmokeOutput(model.Generate(SpeechText, options).Samples.ToArray(), 24000)));
    }

    private static SmokeCase LoadMaya1(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Maya1;
        var model = new Maya1(settings.ModelDirectory, settings.SnacDecoderPath, Runtime(gpu));
        return new SmokeCase(model, () => Task.FromResult(new SmokeOutput(model.Generate(SpeechText).Samples.ToArray(), 24000)));
    }

    private static SmokeCase LoadNeuTts(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.NeuTts;
        var voice = NeuTtsVoice.Load(settings.ReferenceCodesPath, File.ReadAllText(settings.ReferenceTextPath));
        var model = new NeuTts(settings.ModelDirectory, settings.CodecModelPath, Runtime(gpu));
        return new SmokeCase(model, () => Task.FromResult(new SmokeOutput(
            model.Generate(SpeechText, new NeuTtsGenerationOptions { Voice = voice }).Samples.ToArray(), NeuCodec.SampleRate)));
    }

    private static SmokeCase LoadPiper(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Piper;
        var model = new global::NeuralCodecs.Onnx.Models.PiperSynthesizer(settings.ModelPath, null, settings.EspeakDataPath, Runtime(gpu));
        return new SmokeCase(model, () => Task.FromResult(new SmokeOutput(model.Generate(SpeechText).ToArray(), model.SampleRate)));
    }

    private static SmokeCase LoadKitten(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Kitten;
        var model = new global::NeuralCodecs.Onnx.Models.KittenTts(settings.ModelDirectory, settings.EspeakDataPath, Runtime(gpu));
        return new SmokeCase(model, () => Task.FromResult(new SmokeOutput(model.Generate(SpeechText, new global::NeuralCodecs.Onnx.Models.KittenTtsGenerationOptions { Voice = settings.Voice }).ToArray(), model.SampleRate)));
    }

    private static SmokeCase LoadNemotron(bool gpu, string _)
    {
        var settings = ExampleSettings.Current;
        var audioPath = settings.Parakeet.SampleAudioPath;
        var model = new global::NeuralCodecs.Onnx.Models.NemotronStreamingAsr(settings.Nemotron.ModelDirectory, Runtime(gpu));
        var inputSeconds = AudioFileSeconds(audioPath);
        return new SmokeCase(model, () => Task.FromResult(new SmokeOutput(null, 16000, model.TranscribeFile(audioPath).Text, inputSeconds)));
    }

    private static SmokeCase LoadKokoro(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Kokoro;
        var model = new global::NeuralCodecs.Onnx.Models.KokoroTts(settings.ModelPath, settings.VoicesPath, runtimeOptions: Runtime(gpu));
        return new SmokeCase(model, () =>
        {
            var result = model.Generate(SpeechText, new global::NeuralCodecs.Onnx.Models.KokoroGenerationOptions { Voice = settings.Voice });
            return Task.FromResult(new SmokeOutput(result.ToArray(), result.SampleRate));
        });
    }

    private static SmokeCase LoadPocketTts(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.PocketTts;
        var model = new global::NeuralCodecs.Onnx.Models.PocketTts(settings.ModelsDirectory, runtimeOptions: Runtime(gpu));
        // The predefined voices are gated downloads, so clone the reference clip.
        var options = new global::NeuralCodecs.Onnx.Models.PocketTtsGenerationOptions { Voice = settings.ReferenceAudioPath };
        return new SmokeCase(model, () =>
        {
            var result = model.Generate(SpeechText, options);
            return Task.FromResult(new SmokeOutput(result.ToArray(), result.SampleRate));
        });
    }

    private static SmokeCase LoadOmniVoice(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.OmniVoice;
        var model = new global::NeuralCodecs.Onnx.Models.OmniVoiceTts(settings.ModelDirectory, runtimeOptions: Runtime(gpu));
        return new SmokeCase(model, () =>
        {
            var result = model.Generate(SpeechText);
            return Task.FromResult(new SmokeOutput(result.ToArray(), result.SampleRate));
        });
    }

    private static SmokeCase LoadQwen3(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Qwen3;
        var model = new QwenTts(settings.ModelDirectory, settings.ResolveOnnxDirectory(gpu), Runtime(gpu));
        return new SmokeCase(model, () =>
        {
            var result = model.Generate(SpeechText, new Qwen3GenerationOptions { MaxNewTokens = 400, Seed = 42 });
            return Task.FromResult(new SmokeOutput(result.Samples.ToArray(), result.SampleRate));
        });
    }
}
