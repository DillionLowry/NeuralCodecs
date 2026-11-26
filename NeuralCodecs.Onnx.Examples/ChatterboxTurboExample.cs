using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models.Chatterbox;
using NeuralCodecs.Onnx.Models.Chatterbox;
using System.Diagnostics;
using static NeuralCodecs.Onnx.Config.ChatterboxConfig;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Comprehensive test suite for Chatterbox TTS models (Standard and Turbo).
/// </summary>
public class ChatterboxTurboExample
{
    private static readonly string STANDARD_MODEL_PATH = ExampleSettings.Current.Chatterbox.StandardModelDirectory;
    private static readonly string TURBO_MODEL_PATH = ExampleSettings.Current.Chatterbox.TurboModelDirectory;
    private static readonly string REFERENCE_AUDIO_PATH = ExampleSettings.Current.Chatterbox.DefaultVoicePath;
    private const string OUTPUT_DIR = "output";

    public static async Task RunAllAsync(string[] args)
    {
        Console.WriteLine("=== Chatterbox TTS Test Suite ===\n");

        try
        {
            // Create output directory
            Directory.CreateDirectory(OUTPUT_DIR);

            // Run all tests
            await RunBasicTests();
            await RunStandardModelTests();
            await RunTurboModelTests();
            await RunComparisonTests();
            await RunStressTests();
            await RunTokenizerTests();
            await RunConfigTests();

            Console.WriteLine("\n=== All Tests Completed Successfully ===");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"\n!!! Test Failed: {ex.Message}");
            Console.WriteLine($"Stack trace:\n{ex.StackTrace}");
            Environment.Exit(1);
        }
    }

    #region Basic Tests

    private static async Task RunBasicTests()
    {
        Console.WriteLine("\n--- Basic Tests ---");

        await TestModelLoading();
        await TestAutoDetection();
        await TestDefaultOptions();
    }

    private static async Task TestModelLoading()
    {
        Console.Write("Test: Load Standard Model... ");
        using var standardModel = new Chatterbox(STANDARD_MODEL_PATH, runtimeOptions: OnnxRuntimeOptions.Cuda());
        Assert(standardModel.Version == ModelVersion.Standard, "Should detect Standard model");
        Assert(!standardModel.IsTurbo, "Standard model should not be Turbo");
        Console.WriteLine("✓ PASSED");

        Console.Write("Test: Load Turbo Model... ");
        using var turboModel = new Chatterbox(TURBO_MODEL_PATH, runtimeOptions: OnnxRuntimeOptions.Cuda());
        Assert(turboModel.Version == ModelVersion.Turbo, "Should detect Turbo model");
        Assert(turboModel.IsTurbo, "Turbo model should be Turbo");
        Console.WriteLine("✓ PASSED");
    }

    private static void Assert(object value, string v)
    {
        throw new NotImplementedException();
    }

    private static async Task TestAutoDetection()
    {
        Console.Write("Test: Auto-detect model version from config... ");

        var standardConfig = ChatterboxConfig.LoadFromDirectory(STANDARD_MODEL_PATH);
        Assert(standardConfig.MVersion == ModelVersion.Standard, "Should detect Standard");
        Assert(standardConfig.VocabSize == 8194, "Standard language-model vocab should be 8194");
        Assert(!standardConfig.UseMeanflow, "Standard should not use meanflow");

        var turboConfig = ChatterboxConfig.LoadFromDirectory(TURBO_MODEL_PATH);
        Assert(turboConfig.MVersion == ModelVersion.Turbo, "Should detect Turbo");
        Assert(turboConfig.VocabSize == 6563, "Turbo language-model vocab should be 6563");
        Assert(turboConfig.UseMeanflow, "Turbo should use meanflow");

        Console.WriteLine("✓ PASSED");
    }

    private static async Task TestDefaultOptions()
    {
        Console.Write("Test: Default generation options... ");

        var defaultOpts = GenerationOptions.Default;
        Assert(defaultOpts.NumCfmTimesteps == 10, "Default CFM steps should be 10");
        Assert(defaultOpts.RepetitionPenalty == 1.2f, "Default repetition penalty");

        var turboOpts = GenerationOptions.TurboDefault;
        Assert(turboOpts.NumCfmTimesteps == 2, "Turbo CFM steps should be 2");
        Assert(turboOpts.Temperature == 0.8f, "Turbo temperature should be 0.8");
        Assert(turboOpts.TopK == 1000, "Turbo top-k should be 1000");

        Console.WriteLine("✓ PASSED");
    }

    #endregion Basic Tests

    #region Standard Model Tests

    private static async Task RunStandardModelTests()
    {
        Console.WriteLine("\n--- Standard Model Tests ---");

        using var model = new Chatterbox(STANDARD_MODEL_PATH, runtimeOptions: OnnxRuntimeOptions.Cuda());

        await TestStandardBasicGeneration(model);
        await TestStandardWithExaggeration(model);
        await TestStandardLongText(model);
        await TestStandardMultipleLanguages(model);
    }

    private static async Task TestStandardBasicGeneration(Chatterbox model)
    {
        Console.Write("Test: Standard model basic generation... ");

        var options = GenerationOptions.Default;
        var text = "Hello, this is a test of the standard Chatterbox model.";

        var sw = Stopwatch.StartNew();
        var audio = await Task.Run(() => model.GenerateSpeech(text, REFERENCE_AUDIO_PATH, options));
        sw.Stop();

        Assert(audio != null && audio.Length > 0, "Should generate audio");
        Console.WriteLine($"✓ PASSED (Generated {audio.Length} samples in {sw.ElapsedMilliseconds}ms)");

        SaveAudio(audio, "standard_basic.wav");
    }

    private static async Task TestStandardWithExaggeration(Chatterbox model)
    {
        Console.Write("Test: Standard model with exaggeration... ");

        var text = "This is so exciting!";

        // Test different exaggeration levels
        var exaggerationLevels = new[] { 0.0f, 0.5f, 1.0f };
        var audioOutputs = new List<float[]>();

        foreach (var exag in exaggerationLevels)
        {
            var options = new GenerationOptions { Exaggeration = exag };
            var audio = await Task.Run(() => model.GenerateSpeech(text, REFERENCE_AUDIO_PATH, options));
            audioOutputs.Add(audio);
            SaveAudio(audio, $"standard_exag_{exag:F1}.wav");
        }

        Assert(audioOutputs.All(a => a.Length > 0), "All exaggeration levels should generate audio");
        Console.WriteLine("✓ PASSED");
    }

    private static async Task TestStandardLongText(Chatterbox model)
    {
        Console.Write("Test: Standard model long text... ");

        var text = @"This is a longer piece of text to test the model's ability to handle
                     extended input. The quick brown fox jumps over the lazy dog.
                     She sells seashells by the seashore. How much wood would a woodchuck
                     chuck if a woodchuck could chuck wood?";

        var options = GenerationOptions.Default;
        options.MaxNewTokens = 2048;

        var audio = await Task.Run(() => model.GenerateSpeech(text, REFERENCE_AUDIO_PATH, options));

        Assert(audio.Length > 24000 * 5, "Should generate at least 5 seconds of audio");
        Console.WriteLine($"✓ PASSED (Generated {audio.Length / 24000.0:F2}s of audio)");

        SaveAudio(audio, "standard_long.wav");
    }

    private static async Task TestStandardMultipleLanguages(Chatterbox model)
    {
        Console.Write("Test: Standard model multiple languages... ");

        var texts = new Dictionary<string, string>
        {
            ["english"] = "Hello, how are you today?",
            ["spanish"] = "Hola, ¿cómo estás hoy?",
            ["french"] = "Bonjour, comment allez-vous aujourd'hui?",
        };

        foreach (var (lang, text) in texts)
        {
            var audio = await Task.Run(() => model.GenerateSpeech(text, REFERENCE_AUDIO_PATH));
            Assert(audio.Length > 0, $"Should generate audio for {lang}");
            SaveAudio(audio, $"standard_{lang}.wav");
        }

        Console.WriteLine("✓ PASSED");
    }

    #endregion Standard Model Tests

    #region Turbo Model Tests

    private static async Task RunTurboModelTests()
    {
        Console.WriteLine("\n--- Turbo Model Tests ---");

        using var model = new Chatterbox(TURBO_MODEL_PATH, runtimeOptions: OnnxRuntimeOptions.Cuda());

        await TestTurboBasicGeneration(model);
        await TestTurboParalinguisticTags(model);
        await TestTurboSamplingParameters(model);
        await TestTurboSpeed(model);
    }

    private static async Task TestTurboBasicGeneration(Chatterbox model)
    {
        Console.Write("Test: Turbo model basic generation... ");

        var options = GenerationOptions.TurboDefault;
        var text = "Hello, this is a test of the Chatterbox Turbo model.";

        var sw = Stopwatch.StartNew();
        var audio = await Task.Run(() => model.GenerateSpeech(text, REFERENCE_AUDIO_PATH, options));
        sw.Stop();

        Assert(audio != null && audio.Length > 0, "Should generate audio");
        Console.WriteLine($"✓ PASSED (Generated {audio.Length} samples in {sw.ElapsedMilliseconds}ms)");

        SaveAudio(audio, "turbo_basic.wav");
    }

    private static async Task TestTurboParalinguisticTags(Chatterbox model)
    {
        Console.Write("Test: Turbo model paralinguistic tags... ");

        var texts = new[]
        {
            "Oh, that's hilarious! [chuckle] Um anyway, how are you doing today?",
            "Wait, really? [gasp] That's incredible!",
            "[cough] Excuse me. [clear throat] As I was saying...",
            "That joke was terrible. [laugh] But I love it!",
        };

        foreach (var (text, idx) in texts.Select((t, i) => (t, i)))
        {
            var audio = await Task.Run(() => model.GenerateSpeech(text, REFERENCE_AUDIO_PATH));
            Assert(audio.Length > 0, $"Should generate audio with paralinguistic tags");
            SaveAudio(audio, $"turbo_tag_{idx}.wav");
        }

        Console.WriteLine("✓ PASSED");
    }

    private static async Task TestTurboSamplingParameters(Chatterbox model)
    {
        Console.Write("Test: Turbo model sampling parameters... ");

        var text = "This is a test of different sampling parameters.";

        var configs = new[]
        {
            new { Temp = 0.5f, TopK = 50, TopP = 0.9f, Name = "conservative" },
            new { Temp = 0.8f, TopK = 1000, TopP = 0.95f, Name = "balanced" },
            new { Temp = 1.2f, TopK = 5000, TopP = 0.98f, Name = "creative" },
        };

        foreach (var config in configs)
        {
            var options = new GenerationOptions
            {
                Temperature = config.Temp,
                TopK = config.TopK,
                TopP = config.TopP,
                NumCfmTimesteps = 2
            };

            var audio = await Task.Run(() => model.GenerateSpeech(text, REFERENCE_AUDIO_PATH, options));
            Assert(audio.Length > 0, $"Should generate audio with {config.Name} settings");
            SaveAudio(audio, $"turbo_sampling_{config.Name}.wav");
        }

        Console.WriteLine("✓ PASSED");
    }

    private static async Task TestTurboSpeed(Chatterbox model)
    {
        Console.Write("Test: Turbo model speed comparison... ");

        var text = "The quick brown fox jumps over the lazy dog.";
        var iterations = 5;

        var times = new List<long>();

        for (int i = 0; i < iterations; i++)
        {
            var sw = Stopwatch.StartNew();
            var audio = await Task.Run(() => model.GenerateSpeech(text, REFERENCE_AUDIO_PATH));
            sw.Stop();
            times.Add(sw.ElapsedMilliseconds);
        }

        var avgTime = times.Average();
        var minTime = times.Min();
        var maxTime = times.Max();

        Console.WriteLine($"✓ PASSED (Avg: {avgTime:F0}ms, Min: {minTime}ms, Max: {maxTime}ms)");
    }

    #endregion Turbo Model Tests

    #region Comparison Tests

    private static async Task RunComparisonTests()
    {
        Console.WriteLine("\n--- Comparison Tests ---");

        using var standardModel = new Chatterbox(STANDARD_MODEL_PATH, runtimeOptions: OnnxRuntimeOptions.Cuda());
        using var turboModel = new Chatterbox(TURBO_MODEL_PATH, runtimeOptions: OnnxRuntimeOptions.Cuda());

        await TestSpeedComparison(standardModel, turboModel);
        await TestQualityComparison(standardModel, turboModel);
    }

    private static async Task TestSpeedComparison(Chatterbox standardModel, Chatterbox turboModel)
    {
        Console.Write("Test: Speed comparison (Standard vs Turbo)... ");

        var text = "Testing speed comparison between models.";

        var swStandard = Stopwatch.StartNew();
        await Task.Run(() => standardModel.GenerateSpeech(text, REFERENCE_AUDIO_PATH));
        swStandard.Stop();

        var swTurbo = Stopwatch.StartNew();
        await Task.Run(() => turboModel.GenerateSpeech(text, REFERENCE_AUDIO_PATH));
        swTurbo.Stop();

        var speedup = (double)swStandard.ElapsedMilliseconds / swTurbo.ElapsedMilliseconds;

        Console.WriteLine($"✓ PASSED (Standard: {swStandard.ElapsedMilliseconds}ms, " +
                         $"Turbo: {swTurbo.ElapsedMilliseconds}ms, " +
                         $"Speedup: {speedup:F2}x)");
    }

    private static async Task TestQualityComparison(Chatterbox standardModel, Chatterbox turboModel)
    {
        Console.Write("Test: Quality comparison (audio length similarity)... ");

        var text = "The quick brown fox jumps over the lazy dog.";

        var standardAudio = await Task.Run(() => standardModel.GenerateSpeech(text, REFERENCE_AUDIO_PATH));
        var turboAudio = await Task.Run(() => turboModel.GenerateSpeech(text, REFERENCE_AUDIO_PATH));

        SaveAudio(standardAudio, "compare_standard.wav");
        SaveAudio(turboAudio, "compare_turbo.wav");

        var lengthRatio = (double)turboAudio.Length / standardAudio.Length;

        Assert(lengthRatio > 0.5 && lengthRatio < 2.0,
               "Audio lengths should be reasonably similar");

        Console.WriteLine($"✓ PASSED (Length ratio: {lengthRatio:F2})");
    }

    #endregion Comparison Tests

    #region Stress Tests

    private static async Task RunStressTests()
    {
        Console.WriteLine("\n--- Stress Tests ---");

        using var model = new Chatterbox(TURBO_MODEL_PATH, runtimeOptions: OnnxRuntimeOptions.Cuda());

        await TestMemoryLeaks(model);
        await TestConcurrentRequests(model);
        await TestEdgeCases(model);
    }

    private static async Task TestMemoryLeaks(Chatterbox model)
    {
        Console.Write("Test: Memory leak detection... ");

        var initialMemory = GC.GetTotalMemory(true);

        for (int i = 0; i < 10; i++)
        {
            var audio = await Task.Run(() => model.GenerateSpeech(
                $"Test iteration {i}",
                REFERENCE_AUDIO_PATH
            ));
        }

        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();

        var finalMemory = GC.GetTotalMemory(true);
        var memoryIncrease = (finalMemory - initialMemory) / 1024.0 / 1024.0;

        Assert(memoryIncrease < 100, "Memory increase should be < 100 MB");

        Console.WriteLine($"✓ PASSED (Memory increase: {memoryIncrease:F2} MB)");
    }

    private static async Task TestConcurrentRequests(Chatterbox model)
    {
        Console.Write("Test: Concurrent requests handling... ");

        var tasks = new List<Task<float[]>>();

        for (int i = 0; i < 3; i++)
        {
            var text = $"Concurrent request number {i}";
            tasks.Add(Task.Run(() => model.GenerateSpeech(text, REFERENCE_AUDIO_PATH)));
        }

        var results = await Task.WhenAll(tasks);

        Assert(results.All(r => r != null && r.Length > 0),
               "All concurrent requests should complete");

        Console.WriteLine("✓ PASSED");
    }

    private static async Task TestEdgeCases(Chatterbox model)
    {
        Console.Write("Test: Edge cases... ");

        // Very short text
        var shortAudio = await Task.Run(() => model.GenerateSpeech("Hi.", REFERENCE_AUDIO_PATH));
        Assert(shortAudio.Length > 0, "Should handle very short text");

        // Empty text is rejected before inference starts
        var emptyRejected = false;
        try
        {
            await Task.Run(() => model.GenerateSpeech("", REFERENCE_AUDIO_PATH));
        }
        catch (ArgumentException)
        {
            emptyRejected = true;
        }
        Assert(emptyRejected, "Empty text should throw ArgumentException");

        // Special characters
        var specialAudio = await Task.Run(() => model.GenerateSpeech(
            "Testing: semicolons; dashes—and quotes \"like this\"!",
            REFERENCE_AUDIO_PATH
        ));
        Assert(specialAudio.Length > 0, "Should handle special characters");

        // Numbers
        var numbersAudio = await Task.Run(() => model.GenerateSpeech(
            "The year is 2024 and the temperature is 72 degrees.",
            REFERENCE_AUDIO_PATH
        ));
        Assert(numbersAudio.Length > 0, "Should handle numbers");

        Console.WriteLine("✓ PASSED");
    }

    #endregion Stress Tests

    #region Tokenizer Tests

    private static async Task RunTokenizerTests()
    {
        Console.WriteLine("\n--- Tokenizer Tests ---");

        await TestStandardTokenizer();
        await TestTurboTokenizer();
        await TestTokenizerNormalization();
    }

    private static async Task TestStandardTokenizer()
    {
        Console.Write("Test: Standard tokenizer... ");

        var tokenizerPath = Path.Combine(STANDARD_MODEL_PATH, "tokenizer.json");
        var tokenizer = new ChatterboxTokenizer(tokenizerPath);

        Assert(tokenizer.Type == ChatterboxTokenizer.TokenizerType.Standard,
               "Should detect Standard tokenizer");
        Assert(tokenizer.VocabSize <= 7000, "Standard vocab should be ~6561");

        var text = "Hello world";
        var tokens = tokenizer.Encode(text);
        var decoded = tokenizer.Decode(tokens);

        Assert(tokens.Length > 0, "Should tokenize text");
        Assert(decoded.ToLower().Contains("hello"), "Should decode back to text");

        Console.WriteLine($"✓ PASSED (Vocab: {tokenizer.VocabSize})");
    }

    private static async Task TestTurboTokenizer()
    {
        Console.Write("Test: Turbo tokenizer... ");

        var tokenizerPath = Path.Combine(TURBO_MODEL_PATH, "tokenizer.json");
        var tokenizer = new ChatterboxTokenizer(tokenizerPath);

        Assert(tokenizer.Type == ChatterboxTokenizer.TokenizerType.Turbo,
               "Should detect Turbo tokenizer");
        Assert(tokenizer.VocabSize > 40000, "Turbo vocab should be ~50276");

        var text = "Hello world [chuckle]";
        var tokens = tokenizer.Encode(text);
        var decoded = tokenizer.Decode(tokens);

        Assert(tokens.Length > 0, "Should tokenize text");
        Assert(decoded.Contains("Hello"), "Should preserve case");

        Console.WriteLine($"✓ PASSED (Vocab: {tokenizer.VocabSize})");
    }

    private static async Task TestTokenizerNormalization()
    {
        Console.Write("Test: Tokenizer text normalization... ");

        var tokenizerPath = Path.Combine(TURBO_MODEL_PATH, "tokenizer.json");
        var tokenizer = new ChatterboxTokenizer(tokenizerPath);

        var inputs = new[]
        {
            ("hello world", true),
            ("HELLO WORLD", true),
            ("hello  world", true), // Multiple spaces
            ("hello…world", true), // Ellipsis
            ("hello—world", true), // Em dash
            ("hello \"world\"", true), // Smart quotes
        };

        foreach (var (input, shouldSucceed) in inputs)
        {
            var normalized = ChatterboxTokenizer.NormalizeText(input);
            Assert(normalized.Length > 0, $"Should normalize: {input}");
        }

        Console.WriteLine("✓ PASSED");
    }

    #endregion Tokenizer Tests

    #region Config Tests

    private static async Task RunConfigTests()
    {
        Console.WriteLine("\n--- Config Tests ---");

        await TestConfigDetection();
        await TestGenerationOptions();
    }

    private static async Task TestConfigDetection()
    {
        Console.Write("Test: Config file detection... ");

        var standardConfig = ChatterboxConfig.LoadFromDirectory(STANDARD_MODEL_PATH);
        Assert(standardConfig.VocabSize == 8194, "Standard vocab size");
        Assert(standardConfig.StartSpeechToken == 6561, "Start token");
        Assert(standardConfig.StopSpeechToken == 6562, "Stop token");
        Assert(standardConfig.SilenceToken == 4299, "Silence token");

        var turboConfig = ChatterboxConfig.LoadFromDirectory(TURBO_MODEL_PATH);
        Assert(turboConfig.VocabSize == 6563, "Turbo vocab size");
        Assert(turboConfig.UseMeanflow, "Should use meanflow");

        Console.WriteLine("✓ PASSED");
    }

    private static async Task TestGenerationOptions()
    {
        Console.Write("Test: Generation options configuration... ");

        var options = new GenerationOptions
        {
            MaxNewTokens = 2048,
            RepetitionPenalty = 1.5f,
            Temperature = 0.9f,
            TopK = 500,
            TopP = 0.92f,
            NumCfmTimesteps = 5
        };

        Assert(options.MaxNewTokens == 2048, "MaxNewTokens");
        Assert(Math.Abs(options.RepetitionPenalty - 1.5f) < 1e-6, "RepetitionPenalty");
        Assert(Math.Abs(options.Temperature - 0.9f) < 1e-6, "Temperature");
        Assert(options.TopK == 500, "TopK");
        Assert(Math.Abs(options.TopP - 0.92f) < 1e-6, "TopP");
        Assert(options.NumCfmTimesteps == 5, "NumCfmTimesteps");

        Console.WriteLine("✓ PASSED");
    }

    #endregion Config Tests

    #region Utility Methods

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new Exception($"Assertion failed: {message}");
        }
    }

    private static void SaveAudio(float[] audio, string filename)
    {
        var outputPath = Path.Combine(OUTPUT_DIR, filename);

        // Simple WAV file writer (16-bit PCM, 24kHz)
        using var fs = new FileStream(outputPath, FileMode.Create);
        using var writer = new BinaryWriter(fs);

        // WAV header
        writer.Write(new char[] { 'R', 'I', 'F', 'F' });
        writer.Write(36 + audio.Length * 2); // File size - 8
        writer.Write(new char[] { 'W', 'A', 'V', 'E' });

        // fmt chunk
        writer.Write(new char[] { 'f', 'm', 't', ' ' });
        writer.Write(16); // Chunk size
        writer.Write((short)1); // PCM
        writer.Write((short)1); // Mono
        writer.Write(24000); // Sample rate
        writer.Write(24000 * 2); // Byte rate
        writer.Write((short)2); // Block align
        writer.Write((short)16); // Bits per sample

        // data chunk
        writer.Write(new char[] { 'd', 'a', 't', 'a' });
        writer.Write(audio.Length * 2); // Data size

        // Audio data
        foreach (var sample in audio)
        {
            var intSample = (short)(Math.Clamp(sample, -1.0f, 1.0f) * 32767);
            writer.Write(intSample);
        }
    }

    #endregion Utility Methods
}