using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Tts;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Models.Kokoro;

/// <remarks>Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch buffers and I/O bindings between calls, so call it from one thread at a time, or create one instance per thread.</remarks>
public sealed class KokoroTts : ITextToSpeech<KokoroOptions>
{
    private static readonly Regex PunctuationSplit = new("([.,!?;])", RegexOptions.Compiled);

    private readonly InferenceSession _session;
    private readonly VoiceBank _voices;
    private readonly Tokenizer _tokenizer;
    private readonly bool _usesInputIds;
    private readonly bool _ownsSession;
    private readonly RunOptions _runOptions = new();

    /// <param name="modelPath">Path to the Kokoro ONNX model.</param>
    /// <param name="voicesPath">A voices archive, or a directory of raw .bin voices.</param>
    /// <param name="espeakConfig">Optional espeak-ng library and data paths.</param>
    /// <param name="vocabConfigPath">Config or tokenizer JSON with the vocabulary. Found near the model if null.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public KokoroTts(string modelPath, string voicesPath, EspeakConfig? espeakConfig = null, string? vocabConfigPath = null, OnnxRuntimeOptions? runtimeOptions = null)
        : this(BuildSession(modelPath, runtimeOptions), voicesPath, espeakConfig, vocabConfigPath ?? FindVocabPath(modelPath), ownsSession: true)
    {
    }

    public static KokoroTts FromSession(InferenceSession session, string voicesPath, EspeakConfig? espeakConfig = null, string? vocabConfigPath = null) =>
        new(session, voicesPath, espeakConfig, vocabConfigPath, ownsSession: false);

    private KokoroTts(InferenceSession session, string voicesPath, EspeakConfig? espeakConfig, string? vocabConfigPath, bool ownsSession)
    {
        _session = session;
        _ownsSession = ownsSession;

        try
        {
            if (!File.Exists(voicesPath) && !Directory.Exists(voicesPath))
                throw new FileNotFoundException(
                    $"Voices not found at {voicesPath}\n" +
                    "wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin");

            _voices = VoiceBank.Load(voicesPath);

            var vocab = vocabConfigPath is not null
                ? VocabLoader.LoadFromFile(vocabConfigPath)
                : VocabLoader.LoadFromFile(Path.Combine(AppContext.BaseDirectory, "config.json"));

            _tokenizer = new Tokenizer(espeakConfig, vocab);
            _usesInputIds = _session.InputMetadata.ContainsKey("input_ids");
        }
        catch
        {
            _runOptions.Dispose();
            if (ownsSession) session.Dispose();
            throw;
        }
    }

    private static string? FindVocabPath(string modelPath)
    {
        var directory = Path.GetDirectoryName(Path.GetFullPath(modelPath));
        for (var depth = 0; depth < 2 && directory is not null; depth++, directory = Path.GetDirectoryName(directory))
        {
            foreach (var name in new[] { "tokenizer.json", "config.json" })
            {
                var candidate = Path.Combine(directory, name);
                if (File.Exists(candidate) && HasVocabulary(candidate))
                    return candidate;
            }
        }

        return null;
    }

    private static bool HasVocabulary(string path)
    {
        using var stream = File.OpenRead(path);
        using var document = System.Text.Json.JsonDocument.Parse(stream);
        var root = document.RootElement;
        return root.TryGetProperty("vocab", out _) ||
               (root.TryGetProperty("model", out var model) && model.ValueKind == System.Text.Json.JsonValueKind.Object &&
                model.TryGetProperty("vocab", out _));
    }

    private static OrtValue CreateSpeedValue(InferenceSession session, float speed)
    {
        var type = session.InputMetadata["speed"].ElementType;
        if (type == typeof(float))
            return OrtValue.CreateTensorValueFromMemory(new[] { speed }, new long[] { 1 });

        if (speed != MathF.Round(speed))
            throw new ArgumentException($"This export takes an integer speed, so {speed} is not supported.", nameof(speed));

        if (type == typeof(int))
            return OrtValue.CreateTensorValueFromMemory(new[] { (int)speed }, new long[] { 1 });
        if (type == typeof(long))
            return OrtValue.CreateTensorValueFromMemory(new[] { (long)speed }, new long[] { 1 });

        throw new NotSupportedException($"Unsupported speed input type: {type}");
    }

    private static InferenceSession BuildSession(string modelPath, OnnxRuntimeOptions? runtimeOptions)
    {
        if (!File.Exists(modelPath))
            throw new FileNotFoundException(
                $"Model file not found at {modelPath}\n" +
                "Download it from https://github.com/thewh1teagle/kokoro-onnx/releases");

        var options = OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
        {
            Device = DeviceConfiguration.CUDA(),
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_PARALLEL,
            InterOpNumThreads = Environment.ProcessorCount,
            IntraOpNumThreads = Environment.ProcessorCount,
            EnableMemoryPattern = true,
            EnableCpuMemArena = true,
        });

        var session = OnnxSessionFactory.Create(modelPath, options);

        // Warm up: first Run() pays JIT/kernel-selection cost, do it off the hot path
        WarmUp(session);
        return session;
    }

    private static void WarmUp(InferenceSession session)
    {
        try
        {
            // Create minimal dummy inputs for warmup
            var dummyTokens = new long[] { 0, 1, 0 };
            var dummyStyle = new float[256]; // Typical style dimension

            using var tokensValue = OrtValue.CreateTensorValueFromMemory(dummyTokens, new long[] { 1, dummyTokens.Length });
            using var styleValue = OrtValue.CreateTensorValueFromMemory(dummyStyle, new long[] { 1, dummyStyle.Length });
            using var speedValue = CreateSpeedValue(session, 1.0f);

            var tokensName = session.InputMetadata.ContainsKey("input_ids") ? "input_ids" : "tokens";
            var inputNames = new[] { tokensName, "style", "speed" };
            var inputs = new[] { tokensValue, styleValue, speedValue };

            using var runOptions = new RunOptions();
            using var results = session.Run(runOptions, inputNames, inputs, session.OutputNames);
            _ = results[0].GetTensorDataAsSpan<float>();
        }
        catch
        {
            // Warmup is best-effort; don't fail construction if it doesn't work
        }
    }

    public IReadOnlyList<string> GetVoices()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _voices.Names;
    }

    /// <summary>Sample rate of the generated audio.</summary>
    public int SampleRate => KokoroConfig.SampleRate;

    /// <summary>
    /// Voice used when <see cref="KokoroOptions.Voice"/> is not set: af_heart when the voice bank has it,
    /// otherwise the first voice by name.
    /// </summary>
    public string DefaultVoice => _voices.Names.Contains(PreferredDefaultVoice) ? PreferredDefaultVoice : _voices.Names[0];

    private const string PreferredDefaultVoice = "af_heart";

    /// <summary>Synthesizes the whole text.</summary>
    public AudioResult Synthesize(string text, KokoroOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var parts = new List<float[]>();
        foreach (var part in SynthesizeBatches(text, options, cancellationToken))
            parts.Add(part);
        return new AudioResult(Concat(parts), SampleRate);
    }

    /// <summary>Streams one result per phoneme batch (up to 510 phonemes, split at punctuation).</summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, KokoroOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        // Validate before the first MoveNext so argument errors surface at the call.
        options ??= new KokoroOptions();
        ValidateSpeed(options.Speed);
        var styleBank = _voices.GetStyleBank(options.Voice ?? DefaultVoice);
        return TtsStreaming.FromSynchronous(() => SynthesizeBatches(text, options, styleBank, cancellationToken), SampleRate, cancellationToken);
    }

    private IEnumerable<float[]> SynthesizeBatches(string text, KokoroOptions? options, CancellationToken cancellationToken)
    {
        options ??= new KokoroOptions();
        ValidateSpeed(options.Speed);
        return SynthesizeBatches(text, options, _voices.GetStyleBank(options.Voice ?? DefaultVoice), cancellationToken);
    }

    private IEnumerable<float[]> SynthesizeBatches(string text, KokoroOptions options, NpyArray styleBank, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(text);
        var phonemes = options.IsPhonemes ? text : _tokenizer.Phonemize(text, options.Language);
        foreach (var batch in SplitPhonemes(phonemes))
        {
            cancellationToken.ThrowIfCancellationRequested();
            var audio = CreateAudio(batch, styleBank, options.Speed);
            yield return options.Trim ? AudioTrim.Trim(audio).Trimmed : audio;
        }
    }

    private static void ValidateSpeed(float speed)
    {
        if (speed is < 0.5f or > 2.0f)
            throw new ArgumentOutOfRangeException(nameof(speed), speed, "KokoroOptions.Speed must be between 0.5 and 2.0.");
    }

    private float[] CreateAudio(string phonemes, NpyArray styleBank, float speed)
    {
        var tokenIds = _tokenizer.Tokenize(phonemes);
        if (tokenIds.Length == 0)
            return [];

        // Use Memory<float> slice instead of copying array
        var styleMemory = styleBank.StyleMemory(tokenIds.Length);

        var paddedTokens = new long[tokenIds.Length + 2];
        for (var i = 0; i < tokenIds.Length; i++)
            paddedTokens[i + 1] = tokenIds[i];

        var tokenShape = new long[] { 1, paddedTokens.Length };
        var styleShape = new long[] { 1, styleMemory.Length };

        using var tokensValue = OrtValue.CreateTensorValueFromMemory(paddedTokens, tokenShape);
        using var styleValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, styleMemory, styleShape);

        var tokensName = _usesInputIds ? "input_ids" : "tokens";
        using var speedValue = CreateSpeedValue(_session, speed);

        var inputNames = new[] { tokensName, "style", "speed" };
        var inputs = new[] { tokensValue, styleValue, speedValue };

        using var results = _session.Run(_runOptions, inputNames, inputs, _session.OutputNames);
        return results[0].GetTensorDataAsSpan<float>().ToArray();
    }

    private static List<string> SplitPhonemes(string phonemes)
    {
        var batches = new List<string>();
        var current = new System.Text.StringBuilder();

        foreach (var raw in PunctuationSplit.Split(phonemes))
        {
            var part = raw.Trim();
            if (part.Length == 0) continue;

            if (part.Length == 1 && ".,!?;".Contains(part[0]))
            {
                if (current.Length + 1 > KokoroConfig.MaxPhonemeLength)
                    Flush(batches, current);
                current.Append(part);
                continue;
            }

            foreach (var token in part.Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                var word = token;
                while (word.Length > KokoroConfig.MaxPhonemeLength)
                {
                    Flush(batches, current);
                    batches.Add(word[..KokoroConfig.MaxPhonemeLength]);
                    word = word[KokoroConfig.MaxPhonemeLength..];
                }

                var separator = current.Length > 0 ? 1 : 0;
                if (current.Length + separator + word.Length > KokoroConfig.MaxPhonemeLength)
                    Flush(batches, current);

                if (current.Length > 0) current.Append(' ');
                current.Append(word);
            }
        }

        Flush(batches, current);
        return batches;
    }

    private static void Flush(List<string> batches, System.Text.StringBuilder current)
    {
        if (current.Length == 0)
            return;

        batches.Add(current.ToString());
        current.Clear();
    }

    private static float[] Concat(List<float[]> parts)
    {
        var result = new float[parts.Sum(p => p.Length)];
        var offset = 0;
        foreach (var part in parts)
        {
            Array.Copy(part, 0, result, offset, part.Length);
            offset += part.Length;
        }
        return result;
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _runOptions.Dispose();
        if (_ownsSession) _session.Dispose();
    }

    private bool _disposed;
}
