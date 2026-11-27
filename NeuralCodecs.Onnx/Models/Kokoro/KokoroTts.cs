using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.Kokoro;

/// <remarks>
/// An instance is not safe for concurrent use. It reuses inference sessions, scratch buffers
/// and I/O bindings between calls. Call it from one thread at a time or create one instance per thread.
/// </remarks>
public sealed partial class KokoroTts : ITextToSpeech<KokoroOptions>
{
    private readonly InferenceSession _session;
    private readonly VoiceBank _voices;
    private readonly Tokenizer _tokenizer;
    private readonly bool _usesInputIds;
    private readonly bool _ownsSession;
    private readonly RunOptions _runOptions = new();
    private const string InputIdsKey = "input_ids";

    /// <param name="modelPath">Path to the Kokoro ONNX model.</param>
    /// <param name="voicesPath">A voices archive, or a directory of raw .bin voices.</param>
    /// <param name="espeakConfig">Optional espeak-ng library and data paths.</param>
    /// <param name="vocabConfigPath">
    /// Config or tokenizer JSON with the vocabulary. Found near the model if null.
    /// </param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public KokoroTts(string modelPath, string voicesPath, EspeakConfig? espeakConfig = null, string? vocabConfigPath = null, OnnxRuntimeOptions? runtimeOptions = null)
        // Arguments are evaluated left to right: the vocabulary is located before the session is built,
        // so a malformed JSON file near the model cannot leak a session.
        : this(vocabConfigPath ?? FindVocabPath(modelPath), BuildSession(modelPath, runtimeOptions), voicesPath, espeakConfig, ownsSession: true)
    {
    }

    /// <summary>
    /// Creates a model that runs an existing session. The caller keeps ownership of <paramref
    /// name="session"/>, and disposing the model does not dispose it. A null <paramref
    /// name="vocabConfigPath"/> reads config.json from the application directory.
    /// </summary>
    public static KokoroTts FromSession(InferenceSession session, string voicesPath, EspeakConfig? espeakConfig = null, string? vocabConfigPath = null) =>
        new(vocabConfigPath, session, voicesPath, espeakConfig, ownsSession: false);

    private KokoroTts(string? vocabConfigPath, InferenceSession session, string voicesPath, EspeakConfig? espeakConfig, bool ownsSession)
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
            _usesInputIds = _session.InputMetadata.ContainsKey(InputIdsKey);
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
            return OrtValue.CreateTensorValueFromMemory([speed], [1]);

        if (speed != MathF.Round(speed))
            throw new ArgumentException($"This export takes an integer speed, so {speed} is not supported.", nameof(speed));

        if (type == typeof(int))
            return OrtValue.CreateTensorValueFromMemory([(int)speed], [1]);
        if (type == typeof(long))
            return OrtValue.CreateTensorValueFromMemory([(long)speed], [1]);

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

        WarmUp(session);
        return session;
    }

    private static void WarmUp(InferenceSession session)
    {
        try
        {
            var dummyTokens = new long[] { 0, 1, 0 };
            var dummyStyle = new float[256];

            using var tokensValue = OrtValue.CreateTensorValueFromMemory(dummyTokens, [1, dummyTokens.Length]);
            using var styleValue = OrtValue.CreateTensorValueFromMemory(dummyStyle, [1, dummyStyle.Length]);
            using var speedValue = CreateSpeedValue(session, 1.0f);

            var tokensName = session.InputMetadata.ContainsKey(InputIdsKey) ? InputIdsKey : "tokens";
            var inputNames = new[] { tokensName, "style", "speed" };
            var inputs = new[] { tokensValue, styleValue, speedValue };

            using var runOptions = new RunOptions();
            using var results = session.Run(runOptions, inputNames, inputs, session.OutputNames);
            _ = results[0].GetTensorDataAsSpan<float>();
        }
        catch
        {
            // warmup failure
        }
    }

    /// <summary>
    /// Names of the voices in the voice bank, sorted.
    /// </summary>
    public IReadOnlyList<string> GetVoices()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _voices.Names;
    }

    /// <inheritdoc/>
    public int SampleRate => KokoroConfig.SampleRate;

    /// <summary>
    /// Voice used when <see cref="KokoroOptions.Voice"/> is not set: af_heart when the voice bank
    /// has it, otherwise the first voice by name.
    /// </summary>
    public string DefaultVoice => _voices.Names.Contains(PreferredDefaultVoice) ? PreferredDefaultVoice : _voices.Names[0];

    private const string PreferredDefaultVoice = "af_heart";

    /// <summary>
    /// Synthesizes the whole text, one phoneme batch at a time, and returns the concatenated audio.
    /// The voice is <see cref="KokoroOptions.Voice"/>, or <see cref="DefaultVoice"/> when it is not
    /// set.
    /// </summary>
    public AudioResult Synthesize(string text, KokoroOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var parts = new List<float[]>();
        foreach (var part in PrepareBatches(text, options, cancellationToken))
            parts.Add(part);
        return new AudioResult(Concat(parts), SampleRate);
    }

    /// <summary>
    /// Streams one result per phoneme batch (up to 510 phonemes, split at punctuation).
    /// </summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, KokoroOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var batches = PrepareBatches(text, options, cancellationToken);
        return TtsStreaming.FromSynchronous(() => batches, SampleRate, cancellationToken);
    }

    /// <summary>
    /// Validates the request and returns a lazy sequence that synthesizes one phoneme batch per
    /// step, so argument errors surface at the call rather than at the first MoveNext.
    /// </summary>
    private IEnumerable<float[]> PrepareBatches(string text, KokoroOptions? options, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        options ??= new KokoroOptions();
        ValidateSpeed(options.Speed);
        return SynthesizeBatches(text, options, _voices.GetStyleBank(options.Voice ?? DefaultVoice), cancellationToken);
    }

    private IEnumerable<float[]> SynthesizeBatches(string text, KokoroOptions options, StyleBank styleBank, CancellationToken cancellationToken)
    {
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
        // Written as a negated range so NaN is rejected too.
        if (!(speed >= 0.5f && speed <= 2.0f))
            throw new ArgumentOutOfRangeException(nameof(speed), speed, "KokoroOptions.Speed must be between 0.5 and 2.0.");
    }

    private float[] CreateAudio(string phonemes, StyleBank styleBank, float speed)
    {
        var tokenIds = _tokenizer.Tokenize(phonemes);
        if (tokenIds.Length == 0)
            return [];

        var styleMemory = styleBank.StyleMemory(tokenIds.Length);

        var paddedTokens = new long[tokenIds.Length + 2];
        for (var i = 0; i < tokenIds.Length; i++)
            paddedTokens[i + 1] = tokenIds[i];

        var tokenShape = new long[] { 1, paddedTokens.Length };
        var styleShape = new long[] { 1, styleMemory.Length };

        using var tokensValue = OrtValue.CreateTensorValueFromMemory(paddedTokens, tokenShape);
        using var styleValue = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, styleMemory, styleShape);

        var tokensName = _usesInputIds ? InputIdsKey : "tokens";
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

        foreach (var raw in Punctuation().Split(phonemes))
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

    /// <summary>
    /// Releases the run options, and the session when this instance created it.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _runOptions.Dispose();
        if (_ownsSession) _session.Dispose();
    }

    private bool _disposed;

    [GeneratedRegex("([.,!?;])", RegexOptions.Compiled)]
    private static partial Regex Punctuation();
}