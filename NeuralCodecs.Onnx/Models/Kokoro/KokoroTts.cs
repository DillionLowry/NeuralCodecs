using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>Kokoro text-to-speech.</summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use. Calls share the inference session and
/// keep their own inputs and outputs. <see cref="Dispose"/> waits for running calls, and calls
/// that start afterwards throw <see cref="ObjectDisposedException"/>. An open stream keeps the
/// session alive until it is disposed, and its next batch throws <see cref="ObjectDisposedException"/>.
/// </remarks>
public sealed partial class KokoroTts : ITextToSpeech<KokoroGenerationOptions>
{
    private readonly InferenceSession _session;
    private readonly VoiceBank _voices;
    private readonly KokoroTokenizer _tokenizer;
    private readonly bool _usesInputIds;
    private readonly bool _ownsSession;
    private readonly RunOptions _runOptions = new();
    private const string InputIdsKey = "input_ids";

    /// <summary>Loads the Kokoro model, voices and phonemizer.</summary>
    /// <param name="modelPath">Path to the Kokoro ONNX model.</param>
    /// <param name="voicesPath">A voices archive, or a directory of raw .bin voices.</param>
    /// <param name="espeakConfig">Optional espeak-ng library and data paths.</param>
    /// <param name="vocabConfigPath">
    /// Config or tokenizer JSON with the vocabulary. If null, the first tokenizer.json or
    /// config.json with a vocabulary in the model's directory or its parent is used.
    /// </param>
    /// <param name="runtimeOptions">
    /// ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.
    /// </param>
    /// <exception cref="LoadException">
    /// The model, the voices, or a vocabulary (when <paramref name="vocabConfigPath"/> is null) was not
    /// found or cannot be loaded, or the warm-up run on the loaded model failed.
    /// </exception>
    public KokoroTts(string modelPath, string voicesPath, EspeakConfig? espeakConfig = null, string? vocabConfigPath = null, OnnxRuntimeOptions? runtimeOptions = null)
        // Arguments are evaluated left to right: the vocabulary is loaded before the session is built,
        // so a missing or malformed vocabulary cannot leak a session.
        : this(LoadVocabulary(modelPath, vocabConfigPath), BuildSession(modelPath, runtimeOptions), voicesPath, espeakConfig, ownsSession: true)
    {
    }

    /// <summary>
    /// Creates a model that runs an existing session. The caller keeps ownership of <paramref
    /// name="session"/>, and disposing the model does not dispose it. A null <paramref
    /// name="vocabConfigPath"/> reads config.json from the application directory
    /// (<see cref="AppContext.BaseDirectory"/>), since there is no model path to search.
    /// </summary>
    /// <exception cref="LoadException">The voices or the vocabulary file cannot be loaded.</exception>
    public static KokoroTts FromSession(InferenceSession session, string voicesPath, EspeakConfig? espeakConfig = null, string? vocabConfigPath = null)
    {
        var vocabPath = vocabConfigPath ?? Path.Combine(AppContext.BaseDirectory, "config.json");
        Dictionary<string, int> vocab;
        try
        {
            vocab = VocabLoader.LoadFromFile(vocabPath);
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("Kokoro", vocabPath, ex);
        }
        return new(vocab, session, voicesPath, espeakConfig, ownsSession: false);
    }

    private KokoroTts(Dictionary<string, int> vocab, InferenceSession session, string voicesPath, EspeakConfig? espeakConfig, bool ownsSession)
    {
        _session = session;
        _ownsSession = ownsSession;

        try
        {
            if (!File.Exists(voicesPath) && !Directory.Exists(voicesPath))
            {
                throw new FileNotFoundException(
                    $"Voices not found at {voicesPath}\n" +
                    "wget https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin");
            }

            _voices = VoiceBank.Load(voicesPath);
            _defaultOptions = new KokoroGenerationOptions
            {
                Voice = DefaultVoice,
                Speed = 1.0f,
                IsPhonemes = false,
                Trim = true
            };
            _tokenizer = new KokoroTokenizer(espeakConfig, vocab);
            _usesInputIds = _session.InputMetadata.ContainsKey(InputIdsKey);
        }
        catch (Exception ex)
        {
            _runOptions.Dispose();
            if (ownsSession) session.Dispose();
            if (ModelLoad.IsLoadFailure(ex))
                throw ModelLoad.Wrap("Kokoro", voicesPath, ex);
            throw;
        }
    }

    /// <summary>
    /// Loads the vocabulary for the public constructor. A missing model is reported first, so the
    /// error names the model rather than the vocabulary that was looked for beside it.
    /// </summary>
    private static Dictionary<string, int> LoadVocabulary(string modelPath, string? vocabConfigPath)
    {
        try
        {
            ThrowIfModelMissing(modelPath);
            return vocabConfigPath is not null ? VocabLoader.LoadFromFile(vocabConfigPath) : FindVocabulary(modelPath);
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("Kokoro", modelPath, ex);
        }
    }

    private static void ThrowIfModelMissing(string modelPath)
    {
        if (!File.Exists(modelPath))
        {
            throw new FileNotFoundException(
                $"Model file not found at {modelPath}\n" +
                "Download it from https://github.com/thewh1teagle/kokoro-onnx/releases", modelPath);
        }
    }

    /// <summary>
    /// Loads the first tokenizer.json or config.json with a vocabulary from the model's directory
    /// or its parent. Each candidate is parsed once.
    /// </summary>
    /// <exception cref="FileNotFoundException">No candidate has a vocabulary.</exception>
    private static Dictionary<string, int> FindVocabulary(string modelPath)
    {
        var searched = new List<string>();
        var directory = Path.GetDirectoryName(Path.GetFullPath(modelPath));
        for (var depth = 0; depth < 2 && directory is not null; depth++, directory = Path.GetDirectoryName(directory))
        {
            foreach (var name in new[] { "tokenizer.json", "config.json" })
            {
                var candidate = Path.Combine(directory, name);
                searched.Add(candidate);
                if (File.Exists(candidate) && VocabLoader.TryLoad(candidate, out var vocab))
                    return vocab;
            }
        }

        throw new FileNotFoundException(
            $"No Kokoro vocabulary was found near {modelPath}. Looked for a \"vocab\" entry in: {string.Join(", ", searched)}. " +
            "Pass vocabConfigPath.");
    }

    /// <summary>Rejects a speed that the export's speed input cannot hold.</summary>
    /// <exception cref="ArgumentOutOfRangeException">The export takes an integer speed and <paramref name="speed"/> is fractional.</exception>
    private static void CheckSpeed(InferenceSession session, float speed)
    {
        if (session.InputMetadata["speed"].ElementType != typeof(float) && speed != MathF.Round(speed))
        {
            throw new ArgumentOutOfRangeException(
                nameof(KokoroGenerationOptions.Speed), speed, $"This export takes an integer speed, so {speed} is not supported.");
        }
    }

    private static OrtValue CreateSpeedValue(InferenceSession session, float speed)
    {
        var type = session.InputMetadata["speed"].ElementType;
        if (type == typeof(float))
            return OrtValue.CreateTensorValueFromMemory([speed], [1]);

        CheckSpeed(session, speed);

        if (type == typeof(int))
            return OrtValue.CreateTensorValueFromMemory([(int)speed], [1]);
        if (type == typeof(long))
            return OrtValue.CreateTensorValueFromMemory([(long)speed], [1]);

        throw new NotSupportedException($"Unsupported speed input type: {type}");
    }

    private static InferenceSession BuildSession(string modelPath, OnnxRuntimeOptions? runtimeOptions)
    {
        ThrowIfModelMissing(modelPath);

        var options = OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
        {
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_PARALLEL,
            InterOpNumThreads = Environment.ProcessorCount,
            IntraOpNumThreads = Environment.ProcessorCount,
            EnableMemoryPattern = true,
            EnableCpuMemArena = true,
        });

        InferenceSession session;
        try
        {
            session = OnnxSessionFactory.Create(modelPath, options);
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("Kokoro", modelPath, ex);
        }

        try
        {
            WarmUp(session);
        }
        catch (Exception ex)
        {
            session.Dispose();
            throw new LoadException($"The Kokoro warm-up run failed, so the model cannot synthesize: {ex.Message}", ex, "Kokoro", modelPath);
        }
        return session;
    }

    /// <summary>
    /// Runs one three-token step so the first real call does not pay for allocation and kernel
    /// selection. It takes the same inputs as synthesis, so a failure means the model is unusable.
    /// </summary>
    private static void WarmUp(InferenceSession session)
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

    /// <summary>
    /// Names of the voices in the voice bank, sorted.
    /// </summary>
    public IReadOnlyList<string> GetVoices()
    {
        using var lifetime = _lifetime.Enter();
        return _voices.Names;
    }

    /// <inheritdoc/>
    public int SampleRate => KokoroConfig.SampleRate;

    /// <summary>
    /// Voice used when <see cref="KokoroGenerationOptions.Voice"/> is not set: af_heart when the voice bank
    /// has it, otherwise the first voice by name.
    /// </summary>
    public string DefaultVoice => _voices.Names.Contains(PreferredDefaultVoice) ? PreferredDefaultVoice : _voices.Names[0];

    private const string PreferredDefaultVoice = "af_heart";

    /// <summary>
    /// Default generation settings of this model: <see cref="DefaultVoice"/>, speed 1.0, text
    /// input and trimmed silence. <see cref="KokoroGenerationOptions.Language"/> is left unset, so
    /// it follows the voice (see <see cref="KokoroLanguages.FromVoice"/>). Unset values in the
    /// options passed to a generation method are taken from here.
    /// </summary>
    public KokoroGenerationOptions DefaultOptions => _defaultOptions;

    private readonly KokoroGenerationOptions _defaultOptions;

    /// <summary>
    /// Generates the whole text, one phoneme batch at a time, and returns the concatenated audio.
    /// The voice is <see cref="KokoroGenerationOptions.Voice"/>, or <see cref="DefaultVoice"/> when
    /// it is not set.
    /// </summary>
    public AudioResult Generate(string text, KokoroGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var parts = new List<float[]>();
        foreach (var part in PrepareBatches(text, options, cancellationToken))
            parts.Add(part);
        return new AudioResult(Concat(parts), SampleRate);
    }

    /// <summary>
    /// Streams one result per phoneme batch (up to 510 phonemes, split at punctuation).
    /// </summary>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(string text, KokoroGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        var batches = PrepareBatches(text, options, cancellationToken);
        return TtsStreaming.FromSynchronous(() => batches, SampleRate, cancellationToken);
    }

    /// <summary>
    /// Validates the request and returns a lazy sequence that generates one phoneme batch per
    /// step, so argument errors surface at the call rather than at the first MoveNext.
    /// </summary>
    private IEnumerable<float[]> PrepareBatches(string text, KokoroGenerationOptions? options, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var merged = (options ?? new()).WithDefaults(DefaultOptions);
        merged.Validate();
        var voice = OptionChecks.Required(merged.Voice);
        CheckSpeed(_session, OptionChecks.Required(merged.Speed));
        merged = merged with { Language = merged.Language ?? KokoroLanguages.FromVoice(voice) };
        return GenerateBatches(text, merged, _voices.GetStyleBank(voice), cancellationToken);
    }

    private IEnumerable<float[]> GenerateBatches(string text, KokoroGenerationOptions options, StyleBank styleBank, CancellationToken cancellationToken)
    {
        // The lease keeps the session alive while the stream is suspended between batches.
        using var lease = _lifetime.AcquireLease();
        var phonemes = OptionChecks.Required(options.IsPhonemes) ? text : _tokenizer.Phonemize(text, OptionChecks.Required(options.Language));
        foreach (var batch in SplitPhonemes(phonemes))
        {
            _lifetime.ThrowIfDisposed();
            cancellationToken.ThrowIfCancellationRequested();
            var audio = CreateAudio(batch, styleBank, OptionChecks.Required(options.Speed));
            yield return OptionChecks.Required(options.Trim) ? AudioTrim.Trim(audio).Trimmed : audio;
        }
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
    /// Waits for running calls, then releases the run options, and the session when this instance
    /// created it. An open stream delays the release until the stream is disposed.
    /// </summary>
    public void Dispose()
    {
        _lifetime.TryDispose(() =>
        {
            _runOptions.Dispose();
            if (_ownsSession) _session.Dispose();
        });
    }

    private readonly LifetimeGuard _lifetime = new(typeof(KokoroTts));

    [GeneratedRegex("([.,!?;])", RegexOptions.Compiled)]
    private static partial Regex Punctuation();
}