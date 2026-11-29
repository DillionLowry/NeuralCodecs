using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using NeuralCodecs.Onnx.Utils;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Runs the KittenTTS 0.8 Nano, Micro, and Mini ONNX exports.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed class KittenTts : ITextToSpeech<KittenTtsOptions>
{
    /// <summary>
    /// Sample rate of the generated audio, in Hz.
    /// </summary>
    public const int OutputSampleRate = 24000;

    private const int TrailingSamplesToTrim = 5000;
    private const long PadToken = 0;
    private const long EndToken = 10;
    private const string EspeakLanguage = "en-us";

    private static readonly Regex PunctuationSplit = new("([;:,.!?¡¿—…\"«»“”]+)", RegexOptions.Compiled);

    private readonly InferenceSession _session;
    private readonly RunOptions _runOptions;
    private readonly Dictionary<string, NpyArray> _voices;
    private readonly Dictionary<string, string> _aliases;
    private readonly Dictionary<string, double> _speedPriors;
    private readonly TextCleaner _cleaner = new();
    private readonly EspeakPhonemizer _phonemizer;
    private readonly TextPreprocessor _preprocessor = new(new TextPreprocessorOptions { RemovePunctuation = false });
    private bool _disposed;

    /// <param name="modelDirectory">
    /// Directory containing kitten_config.json, voices.npz, and the ONNX model.
    /// </param>
    /// <param name="espeakDataPath">Directory containing the espeak-ng library and data.</param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.
    /// </param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">
    /// kitten_config.json, the voices file or the model is missing or cannot be loaded. The inner
    /// exception is <see cref="InvalidDataException"/> when kitten_config.json is not valid (a value of
    /// the wrong type, a speed prior that is not a positive number, or an alias for a voice the voices
    /// file lacks) or a voice is not a [rows, style] table.
    /// </exception>
    public KittenTts(string modelDirectory, string espeakDataPath, OnnxRuntimeOptions? runtimeOptions = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelDirectory);
        ArgumentException.ThrowIfNullOrEmpty(espeakDataPath);

        try
        {
            var configPath = Path.Combine(modelDirectory, "kitten_config.json");
            using var config = ParseConfig(configPath);
            var root = config.RootElement;
            _aliases = ReadMap(root, "voice_aliases", configPath,
                (key, element) => element.ValueKind == JsonValueKind.String && element.GetString() is { Length: > 0 } voice
                    ? voice
                    : throw InvalidConfig(configPath, $"voice_aliases.{key} must be a voice name."));
            _speedPriors = ReadMap(root, "speed_priors", configPath,
                (key, element) => element.ValueKind == JsonValueKind.Number && element.GetDouble() is var prior && double.IsFinite(prior) && prior > 0
                    ? prior
                    : throw InvalidConfig(configPath, $"speed_priors.{key} must be a number greater than 0."));

            var voicesFile = ReadOptionalString(root, "voices", configPath) ?? "voices.npz";
            _voices = NpyReader.ReadNpz(Path.Combine(modelDirectory, voicesFile));
            foreach (var (name, voice) in _voices)
            {
                // Each voice is a [rows, style] table indexed by the chunk's character count.
                if (voice.Shape is not [> 0, > 0])
                    throw new InvalidDataException($"Voice '{name}' in {voicesFile} has shape [{string.Join(", ", voice.Shape)}], expected [rows, style] with both above 0.");
            }
            foreach (var (alias, voice) in _aliases)
            {
                if (!_voices.ContainsKey(voice))
                    throw InvalidConfig(configPath, $"voice_aliases.{alias} names '{voice}', which {voicesFile} does not contain.");
            }
            _phonemizer = new EspeakPhonemizer(new EspeakConfig { DataPath = espeakDataPath }, _cleaner.ToVocabulary());

            var modelPath = ResolveModelPath(modelDirectory, root);
            _session = OnnxSessionFactory.Create(modelPath, OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
            {
                Device = DeviceConfiguration.CPU,
                OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
            }));

            // Native handles are created last so a failure above leaves nothing to dispose.
            try
            {
                _runOptions = new RunOptions();
            }
            catch
            {
                _session.Dispose();
                throw;
            }
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("KittenTTS", modelDirectory, ex);
        }
    }

    /// <inheritdoc/>
    public int SampleRate => OutputSampleRate;

    /// <summary>
    /// Friendly voice names followed by the underlying voice identifiers.
    /// </summary>
    public IReadOnlyList<string> Voices => [.. _aliases.Keys, .. _voices.Keys];

    /// <summary>
    /// Synthesizes the full text and returns the concatenated audio.
    /// </summary>
    public AudioResult Synthesize(string text, KittenTtsOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var audio = new List<float>();
        foreach (var chunk in PrepareChunks(text, options, cancellationToken))
            audio.AddRange(chunk);
        return new AudioResult(audio.ToArray(), SampleRate);
    }

    /// <summary>
    /// Streams one result per sentence chunk.
    /// </summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, KittenTtsOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var chunks = PrepareChunks(text, options, cancellationToken);
        return TtsStreaming.FromSynchronous(() => chunks, SampleRate, cancellationToken);
    }

    /// <summary>
    /// Validates the request and returns a lazy sequence that synthesizes one chunk per step.
    /// </summary>
    private IEnumerable<float[]> PrepareChunks(string text, KittenTtsOptions? options, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        options ??= new KittenTtsOptions();
        // ThrowIfNegativeOrZero lets NaN through
        OptionChecks.Positive(options.Speed, nameof(KittenTtsOptions.Speed));
        var voiceId = ResolveVoice(options.Voice);
        return GenerateChunks(SplitText(text, options.CleanText), voiceId, options.Speed, cancellationToken);
    }

    /// <summary>
    /// Applies the reference text cleanup and sentence chunking.
    /// </summary>
    public IReadOnlyList<string> SplitText(string text, bool cleanText = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return ChunkTextUtil.ChunkText(cleanText ? _preprocessor.Process(text) : text);
    }

    /// <summary>
    /// Converts one chunk to model token IDs, including start and end tokens.
    /// </summary>
    public long[] Tokenize(string chunk)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var phonemes = new StringBuilder();
        foreach (var part in PunctuationSplit.Split(chunk))
        {
            if (string.IsNullOrWhiteSpace(part))
                continue;
            phonemes.Append(PunctuationSplit.IsMatch(part) ? part : _phonemizer.Phonemize(part, EspeakLanguage));
            phonemes.Append(' ');
        }

        var tokens = string.Join(' ', BasicEnglishTokenizer.Tokenize(phonemes.ToString()));
        return [PadToken, .. _cleaner.Encode(tokens), EndToken, PadToken];
    }

    private IEnumerable<float[]> GenerateChunks(IReadOnlyList<string> chunks, string voiceId, float speed, CancellationToken cancellationToken)
    {
        foreach (var chunk in chunks)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            cancellationToken.ThrowIfCancellationRequested();
            yield return SynthesizeChunk(chunk, voiceId, speed);
        }
    }

    private float[] SynthesizeChunk(string chunk, string voiceId, float speed)
    {
        var ids = Tokenize(chunk);
        var voice = _voices[voiceId];
        var styleIndex = Math.Min(chunk.EnumerateRunes().Count(), voice.Shape[0] - 1);
        var style = voice.Row(styleIndex).ToArray();
        var effectiveSpeed = (float)(speed * _speedPriors.GetValueOrDefault(voiceId, 1d));

        using var inputIds = OrtValue.CreateTensorValueFromMemory(ids, [1, ids.Length]);
        using var styleValue = OrtValue.CreateTensorValueFromMemory(style, [1, style.Length]);
        using var speedValue = OrtValue.CreateTensorValueFromMemory([effectiveSpeed], [1]);
        var inputs = new Dictionary<string, OrtValue>
        {
            ["input_ids"] = inputIds,
            ["style"] = styleValue,
            ["speed"] = speedValue,
        };

        using var outputs = _session.Run(_runOptions, inputs, ["waveform"]);
        var waveform = outputs[0].GetTensorDataAsSpan<float>();
        return waveform[..Math.Max(0, waveform.Length - TrailingSamplesToTrim)].ToArray();
    }

    private string ResolveVoice(string voice)
    {
        if (string.IsNullOrEmpty(voice))
            throw new ArgumentException($"A voice is required. Choose from: {string.Join(", ", Voices)}.", nameof(KittenTtsOptions.Voice));
        var voiceId = _aliases.GetValueOrDefault(voice, voice);
        if (!_voices.ContainsKey(voiceId))
            throw new ArgumentException($"Voice '{voice}' is not available. Choose from: {string.Join(", ", Voices)}.", nameof(KittenTtsOptions.Voice));
        return voiceId;
    }

    private static string ResolveModelPath(string modelDirectory, JsonElement config)
    {
        var exported = Path.Combine(modelDirectory, "onnx", "model.onnx");
        if (File.Exists(exported))
            return exported;

        if (ReadOptionalString(config, "model_file", Path.Combine(modelDirectory, "kitten_config.json")) is { } modelFile)
        {
            var configured = Path.Combine(modelDirectory, modelFile);
            if (File.Exists(configured))
                return configured;
        }

        throw new FileNotFoundException($"No KittenTTS ONNX model was found in '{modelDirectory}'.", exported);
    }

    private static JsonDocument ParseConfig(string path)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(File.ReadAllText(path));
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"{path} is not valid JSON: {ex.Message}", ex);
        }

        if (document.RootElement.ValueKind != JsonValueKind.Object)
        {
            document.Dispose();
            throw InvalidConfig(path, "the root must be an object.");
        }
        return document;
    }

    private static InvalidDataException InvalidConfig(string path, string problem) => new($"Invalid {path}: {problem}");

    // A missing or null entry gives an empty map.
    private static Dictionary<string, T> ReadMap<T>(JsonElement root, string name, string path, Func<string, JsonElement, T> read)
    {
        if (!root.TryGetProperty(name, out var element) || element.ValueKind == JsonValueKind.Null)
            return [];
        if (element.ValueKind != JsonValueKind.Object)
            throw InvalidConfig(path, $"{name} must be an object.");
        return element.EnumerateObject().ToDictionary(property => property.Name, property => read(property.Name, property.Value));
    }

    // A missing or null entry gives null.
    private static string? ReadOptionalString(JsonElement root, string name, string path)
    {
        if (!root.TryGetProperty(name, out var element) || element.ValueKind == JsonValueKind.Null)
            return null;
        return element.ValueKind == JsonValueKind.String && element.GetString() is { Length: > 0 } value
            ? value
            : throw InvalidConfig(path, $"{name} must be a file name.");
    }

    /// <summary>
    /// Releases the inference session and run options.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;
        _runOptions.Dispose();
        _session.Dispose();
    }
}

/// <summary>
/// Per-call KittenTTS settings.
/// </summary>
public sealed class KittenTtsOptions
{
    /// <summary>
    /// Friendly voice name or underlying voice identifier. Default: expr-voice-5-m.
    /// </summary>
    public string Voice { get; set; } = "expr-voice-5-m";

    /// <summary>
    /// Speech rate multiplier, applied on top of the voice's speed prior. Default: 1.0.
    /// </summary>
    public float Speed { get; set; } = 1f;

    /// <summary>
    /// Applies the reference text cleanup (numbers, abbreviations) before chunking. Default: true.
    /// </summary>
    public bool CleanText { get; set; } = true;
}