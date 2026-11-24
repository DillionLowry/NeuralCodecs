using NAudio.Wave;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using System.Diagnostics;
using System.Text.Json;
using QwenTts = NeuralCodecs.Onnx.Models.Qwen3.Qwen3TTS;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Non-interactive smoke runner. Runs one real inference per model, validates the output, and
/// reports failures through the process exit code.
///
/// Usage: --smoke [--model name[,name]] [--device cuda|cpu] [--output dir] [--text prompt] | --list
/// </summary>
public static class SmokeRunner
{
    private const string DefaultSpeechText = "Hello, this is a short test of neural text to speech.";
    private static string SpeechText = DefaultSpeechText;
    private const double MinRms = 1e-3;
    private const double MinSeconds = 0.25;

    private sealed record SmokeOutput(float[]? Audio, int SampleRate, string? Text = null);

    private sealed record SmokeResult(
        string Model, bool Passed, double Seconds, double? AudioSeconds, double? Rtf,
        double? Rms, double? Peak, string? Text, string? OutputPath, string? Error);

    private static readonly IReadOnlyDictionary<string, Func<bool, string, Task<SmokeOutput>>> Cases =
        new Dictionary<string, Func<bool, string, Task<SmokeOutput>>>(StringComparer.OrdinalIgnoreCase)
        {
            ["dac"] = RunDac,
            ["snac"] = RunSnac,
            ["mimi"] = RunMimi,
            ["nemo-nano"] = RunNeMoNano,
            ["neucodec"] = RunNeuCodec,
            ["parakeet"] = RunParakeet,
            ["supertonic"] = RunSupertonic,
            ["chatterbox"] = (gpu, _) => RunChatterbox(ExampleSettings.Current.Chatterbox.StandardModelDirectory, gpu),
            ["chatterbox-turbo"] = (gpu, _) => RunChatterbox(ExampleSettings.Current.Chatterbox.TurboModelDirectory, gpu),
            ["outetts"] = RunOuteTts,
            ["orpheus"] = RunOrpheus,
            ["maya1"] = RunMaya1,
            ["neutts"] = RunNeuTts,
            ["qwen3"] = RunQwen3,
            ["kokoro"] = RunKokoro,
            ["nemotron"] = RunNemotron,
            ["piper"] = RunPiper,
            ["kitten"] = RunKitten,
        };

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
            var result = await RunCaseAsync(name, device == "cuda", outputDir);
            results.Add(result);
            Console.WriteLine(result.Passed
                ? $"PASS {name} time={result.Seconds:F1}s audio={result.AudioSeconds:F2}s rtf={result.Rtf:F2} rms={result.Rms:F4} peak={result.Peak:F3}{(result.Text is null ? "" : $" text=\"{result.Text}\"")}"
                : $"FAIL {name} time={result.Seconds:F1}s error={result.Error}");
        }

        var reportPath = Path.Combine(outputDir, $"smoke_results_{string.Join("_", requested)}.json");
        await File.WriteAllTextAsync(reportPath, JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true }));
        return results.All(r => r.Passed) ? 0 : 1;
    }

    private static async Task<SmokeResult> RunCaseAsync(string name, bool useGpu, string outputDir)
    {
        var timer = Stopwatch.StartNew();
        try
        {
            var output = await Cases[name](useGpu, outputDir);
            timer.Stop();

            if (output.Text is not null)
            {
                if (string.IsNullOrWhiteSpace(output.Text))
                    throw new InvalidOperationException("Transcription is empty.");
                return new SmokeResult(name, true, timer.Elapsed.TotalSeconds, null, null, null, null, output.Text, null, null);
            }

            var audio = output.Audio ?? throw new InvalidOperationException("Model returned no audio.");
            var (rms, peak) = ValidateAudio(audio, output.SampleRate);
            var path = Path.Combine(outputDir, $"{name}.wav");
            using (var writer = new WaveFileWriter(path, WaveFormat.CreateIeeeFloatWaveFormat(output.SampleRate, 1)))
                writer.WriteSamples(audio, 0, audio.Length);

            var duration = audio.Length / (double)output.SampleRate;
            return new SmokeResult(name, true, timer.Elapsed.TotalSeconds, duration, timer.Elapsed.TotalSeconds / duration, rms, peak, null, path, null);
        }
        catch (Exception ex)
        {
            timer.Stop();
            return new SmokeResult(name, false, timer.Elapsed.TotalSeconds, null, null, null, null, null, null, ex.GetBaseException().Message);
        }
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

    private static async Task<SmokeOutput> RunDac(bool gpu, string outputDir)
    {
        var dir = ExampleSettings.Current.DAC.ModelDirectory;
        using var model = new DAC(Path.Combine(dir, "encoder_model.onnx"), Path.Combine(dir, "decoder_model.onnx"), DACConfig.DAC16kHz, Runtime(gpu));
        var audio = await model.ProcessAudioFileAsync(ExampleSettings.Current.Audio.InputPath, TempWav(outputDir, "dac"), 16000);
        return new SmokeOutput(audio, 16000);
    }

    private static async Task<SmokeOutput> RunSnac(bool gpu, string outputDir)
    {
        var settings = ExampleSettings.Current.SNAC;
        using var model = new SNAC(settings.EncoderPath, settings.DecoderPath, SNACConfig.SNAC24kHz, Runtime(gpu));
        var audio = await model.ProcessAudioFileAsync(ExampleSettings.Current.Audio.InputPath, TempWav(outputDir, "snac"), 24000);
        return new SmokeOutput(audio, 24000);
    }

    private static async Task<SmokeOutput> RunMimi(bool gpu, string outputDir)
    {
        var settings = ExampleSettings.Current.Mimi;
        using var model = new Mimi(settings.EncoderPath, settings.DecoderPath, runtimeOptions: gpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);
        var audio = await model.ProcessAudioFileAsync(ExampleSettings.Current.Audio.InputPath, TempWav(outputDir, "mimi"));
        return new SmokeOutput(audio, 24000);
    }

    private static async Task<SmokeOutput> RunNeMoNano(bool gpu, string outputDir)
    {
        var settings = ExampleSettings.Current.NeMoNano;
        using var model = new NeMoNano(settings.EncoderPath, settings.DecoderPath, runtimeOptions: gpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);
        var audio = await model.ProcessAudioFileAsync(ExampleSettings.Current.Audio.SpeechSamplePath, TempWav(outputDir, "nemo-nano"), 22050);
        return new SmokeOutput(audio, 22050);
    }

    private static Task<SmokeOutput> RunNeuCodec(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.NeuTTS;
        var codes = NeuTTS.LoadReferenceCodes(settings.ReferenceCodesPath);
        using var model = new NeuCodecDecoder(settings.CodecModelPath, runtimeOptions: gpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);
        return Task.FromResult(new SmokeOutput(model.DecodeToMonoAudio(codes), NeuCodecDecoder.SampleRate));
    }

    private static Task<SmokeOutput> RunParakeet(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Parakeet;
        using var model = new ParakeetCTC(settings.ModelPath, ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B_ONNX, ParakeetConfig.InferenceOptions.Default, Runtime(gpu));
        return Task.FromResult(new SmokeOutput(null, 16000, model.TranscribeFile(settings.SampleAudioPath)));
    }

    private static Task<SmokeOutput> RunSupertonic(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Supertonic;
        using var model = new Supertonic(settings.ModelDirectory, Runtime(gpu));
        var audio = model.GenerateSpeech(SpeechText, Supertonic.LoadVoiceStyle(settings.MaleVoiceStylePath));
        return Task.FromResult(new SmokeOutput(audio, model.SampleRate));
    }

    private static Task<SmokeOutput> RunChatterbox(string modelDirectory, bool gpu)
    {
        using var model = new Chatterbox(modelDirectory, Runtime(gpu));
        var audio = model.GenerateSpeech(SpeechText, ExampleSettings.Current.Chatterbox.DefaultVoicePath);
        return Task.FromResult(new SmokeOutput(audio, 24000));
    }

    private static Task<SmokeOutput> RunOuteTts(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.OuteTTS;
        using var model = new OuteTTS(settings.ModelDirectory, settings.DacDecoderPath, Runtime(gpu));
        return Task.FromResult(new SmokeOutput(model.GenerateSpeech(SpeechText), 24000));
    }

    private static Task<SmokeOutput> RunOrpheus(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Orpheus;
        using var model = new Orpheus(settings.ModelDirectory, settings.SnacDecoderPath, Runtime(gpu));
        var options = new OrpheusConfig.GenerationOptions
        {
            Voice = OrpheusConfig.Voices.Tara,
            TopP = 0.95f,
            Temperature = 0.8f,
            RepetitionPenalty = 1.2f,
            MaxLength = 4000
        };
        return Task.FromResult(new SmokeOutput(model.GenerateSpeech(SpeechText, options), 24000));
    }

    private static Task<SmokeOutput> RunMaya1(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Maya1;
        using var model = new Maya1(settings.ModelDirectory, settings.SnacDecoderPath, Runtime(gpu));
        return Task.FromResult(new SmokeOutput(model.GenerateSpeech(SpeechText), 24000));
    }

    private static Task<SmokeOutput> RunNeuTts(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.NeuTTS;
        var codes = NeuTTS.LoadReferenceCodes(settings.ReferenceCodesPath);
        var referenceText = File.ReadAllText(settings.ReferenceTextPath);
        using var model = new NeuTTS(settings.ModelDirectory, settings.CodecModelPath, Runtime(gpu));
        return Task.FromResult(new SmokeOutput(model.Synthesize(SpeechText, codes, referenceText), NeuCodecDecoder.SampleRate));
    }

    private static Task<SmokeOutput> RunPiper(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Piper;
        using var model = global::Piper.PiperSynthesizer.Create(settings.ModelPath, null, settings.EspeakDataPath, Runtime(gpu));
        return Task.FromResult(new SmokeOutput(model.Synthesize(SpeechText), model.SampleRate));
    }

    private static Task<SmokeOutput> RunKitten(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Kitten;
        using var model = new global::NeuralCodecs.Onnx.Models.KittenTTS.KittenTts(settings.ModelDirectory, settings.EspeakDataPath, Runtime(gpu));
        return Task.FromResult(new SmokeOutput(model.Generate(SpeechText, settings.Voice), model.SampleRate));
    }

    private static Task<SmokeOutput> RunNemotron(bool gpu, string _)
    {
        var settings = ExampleSettings.Current;
        using var model = new global::NeuralCodecs.Onnx.Models.Nemotron.NemotronStreamingAsr(settings.Nemotron.ModelDirectory, Runtime(gpu));
        return Task.FromResult(new SmokeOutput(null, 16000, model.TranscribeFile(settings.Parakeet.SampleAudioPath)));
    }

    private static Task<SmokeOutput> RunKokoro(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Kokoro;
        using var model = new global::NeuralCodecs.Onnx.Models.Kokoro.KokoroTts(
            settings.ModelPath, settings.VoicesPath, runtimeOptions: gpu ? OnnxRuntimeOptions.Cuda() : OnnxRuntimeOptions.Cpu);
        var (audio, sampleRate) = model.Create(SpeechText, settings.Voice);
        return Task.FromResult(new SmokeOutput(audio, sampleRate));
    }

    private static Task<SmokeOutput> RunQwen3(bool gpu, string _)
    {
        var settings = ExampleSettings.Current.Qwen3;
        var model = new QwenTts(settings.ModelDirectory, settings.ResolveOnnxDirectory(gpu), Runtime(gpu));
        try
        {
            var result = model.Generate(SpeechText, 400, 42);
            return Task.FromResult(new SmokeOutput(result.Audio, result.SampleRate));
        }
        finally
        {
            (model as IDisposable)?.Dispose();
        }
    }
}
