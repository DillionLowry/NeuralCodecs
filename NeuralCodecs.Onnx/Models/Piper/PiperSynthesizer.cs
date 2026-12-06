using NeuralCodecs.Core.Exceptions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Diagnostics;
using System.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <summary>Piper text-to-speech.</summary>
/// <remarks>
/// Thread safety: <see cref="Generate"/> and <see cref="GenerateStreamAsync"/> are safe for
/// concurrent use. Each call keeps its own sentence queue and buffers, and the inference session is
/// shared. <see cref="StartGeneration"/> and <see cref="TryGenerateNext"/> work on one sentence
/// queue per instance, so call them from one thread at a time. <see cref="Dispose"/> waits for
/// running calls, and calls that start afterwards throw <see cref="ObjectDisposedException"/>. An
/// open stream keeps the session alive until it is disposed, and its next sentence throws
/// <see cref="ObjectDisposedException"/>.
/// </remarks>
public sealed class PiperSynthesizer : ITextToSpeech<PiperGenerationOptions>
{
    private const long PadId = 0;
    private const long BosId = 1;
    private const long EosId = 2;

    private const int PhonemeBos = '^';
    private const int PhonemeEos = '$';
    private const int PhonemeSeparator = 0;

    private const string IdsInput = "input";
    private const string LengthsInput = "input_lengths";
    private const string ScalesInput = "scales";
    private const string SpeakerInput = "sid";

    // Stock espeak-ng has no terminator API, so sentences are split from punctuated phoneme text.
    private static readonly Regex SentenceBoundary = new(@"(?<=[.?!])\s+", RegexOptions.Compiled);

    private readonly InferenceSession _session;
    private readonly RunOptions _runOptions = new();
    private readonly OrtMemoryInfo _cpuMemoryInfo = OrtMemoryInfo.DefaultInstance;
    private readonly string[] _outputNames;
    private readonly string _espeakVoice;
    private readonly EspeakPhonemizer _phonemizer;
    private readonly bool _hasSpeakerInput;
    private readonly int _numSpeakers;
    private readonly IReadOnlyDictionary<int, long[]> _phonemeIdMap;
    private readonly int _hopLength;

    private readonly LifetimeGuard _lifetime = new(typeof(PiperSynthesizer));

    // The queue of StartGeneration and TryGenerateNext.
    private readonly PiperSequence _incremental = new();

    // Sequences for Generate and GenerateStreamAsync, one per running call.
    private readonly ScratchPool<PiperSequence> _sequences = new(() => new PiperSequence());

    /// <summary>
    /// The queued sentences, model inputs and output buffers of one generation.
    /// </summary>
    private sealed class PiperSequence
    {
        public readonly Queue<(int[] Phonemes, long[] Ids)> Queue = new();
        public readonly long[] Lengths = new long[1];

        // Noise, length and noise width scales, in the order of the scales input.
        public readonly float[] Scales = new float[3];
        public readonly long[] Speaker = new long[1];
        public long[] Ids = new long[256];
        public float[] Samples = [];
        public int[] PhonemeIds = [];
        public int[] Alignments = [];
    }

    /// <inheritdoc/>
    public int SampleRate { get; }

    /// <summary>Settings read from the voice JSON file.</summary>
    public PiperConfig Config { get; }

    private PiperSynthesizer((InferenceSession Session, PiperConfig Config, EspeakPhonemizer Phonemizer) voice)
    {
        var (session, config, phonemizer) = voice;
        _session = session;
        _phonemizer = phonemizer;
        Config = config;
        _outputNames = [.. session.OutputNames];
        _espeakVoice = config.EspeakVoice.ToLowerInvariant();
        // Whether a speaker id is fed depends on the graph. The config says how many there are.
        _hasSpeakerInput = session.InputMetadata.ContainsKey(SpeakerInput);
        _numSpeakers = _hasSpeakerInput ? config.NumSpeakers : 1;
        if (!_hasSpeakerInput && config.NumSpeakers > 1)
        {
            Trace.TraceWarning(
                $"Piper: the voice config lists {config.NumSpeakers} speakers, but the model has no '{SpeakerInput}' input. Only speaker 0 is available.");
        }

        _hopLength = config.HopLength;
        SampleRate = config.SampleRate;

        DefaultOptions = new PiperGenerationOptions
        {
            SpeakerId = 0,
            LengthScale = config.LengthScale,
            NoiseScale = config.NoiseScale,
            NoiseWScale = config.NoiseWScale
        };

        SetScales(_incremental, DefaultOptions);

        var phonemeIdMap = new Dictionary<int, long[]>();
        foreach ((string fromPhoneme, long[] toIds) in config.PhonemeIdMap)
        {
            int? codepoint = GetCodepoint(fromPhoneme);
            if (codepoint is not null)
            {
                phonemeIdMap[codepoint.Value] = toIds;
            }
        }

        _phonemeIdMap = phonemeIdMap;
    }

    /// <summary>
    /// Loads a Piper voice.
    /// </summary>
    /// <param name="modelPath">Piper voice ONNX file.</param>
    /// <param name="configPath">Voice JSON. Null uses the model path plus .json.</param>
    /// <param name="espeakDataPath">Directory containing espeak-ng-data.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.</param>
    /// <exception cref="LoadException">
    /// A file is missing or cannot be loaded, the voice config is unusable, or the model is not a
    /// Piper voice.
    /// </exception>
    public PiperSynthesizer(string modelPath, string? configPath, string espeakDataPath, OnnxRuntimeOptions? runtimeOptions = null)
        : this(Load(modelPath, configPath, espeakDataPath, runtimeOptions))
    {
    }

    private static (InferenceSession Session, PiperConfig Config, EspeakPhonemizer Phonemizer) Load(
        string modelPath, string? configPath, string espeakDataPath, OnnxRuntimeOptions? runtimeOptions)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        ArgumentException.ThrowIfNullOrEmpty(espeakDataPath);

        try
        {
            return LoadFiles(modelPath, configPath ?? modelPath + ".json", espeakDataPath, runtimeOptions);
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("Piper", modelPath, ex);
        }
    }

    private static (InferenceSession Session, PiperConfig Config, EspeakPhonemizer Phonemizer) LoadFiles(
        string modelPath, string configPath, string espeakDataPath, OnnxRuntimeOptions? runtimeOptions)
    {
        var config = ReadConfig(configPath);

        var symbols = config.PhonemeIdMap
            .Where(pair => pair.Value.Length > 0)
            .ToDictionary(pair => pair.Key, pair => (int)pair.Value[0]);
        var phonemizer = new EspeakPhonemizer(new EspeakConfig { DataPath = espeakDataPath }, symbols);

        var sessionOptions = OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
        {
            Device = DeviceConfiguration.CPU,
            // Sentence lengths differ, so memory patterns recorded for one shape are not reused.
            EnableMemoryPattern = false,
            EnableCpuMemArena = true,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = Environment.ProcessorCount,
            InterOpNumThreads = 1,
            // Spinning reduces wake-up latency for this CPU session without starving other sessions.
            AllowSpinning = true,
        });

        var session = OnnxSessionFactory.Create(modelPath, sessionOptions);
        try
        {
            CheckModel(session, modelPath);
            return (session, config, phonemizer);
        }
        catch
        {
            session.Dispose();
            throw;
        }
    }

    private static PiperConfig ReadConfig(string configPath)
    {
        try
        {
            return PiperConfig.FromFile(configPath);
        }
        catch (ConfigurationException ex)
        {
            throw new LoadException($"Voice config '{configPath}' is not usable: {ex.Message}", ex, "Piper", configPath);
        }
    }

    private static void CheckModel(InferenceSession session, string modelPath)
    {
        foreach (var name in new[] { IdsInput, LengthsInput, ScalesInput })
        {
            if (!session.InputMetadata.ContainsKey(name))
                throw new LoadException($"'{modelPath}' is not a Piper voice: it has no '{name}' input.", "Piper", modelPath);
        }

        var audio = session.OutputMetadata[session.OutputNames[0]];
        if (!audio.IsTensor || audio.ElementDataType != TensorElementType.Float)
            throw new LoadException($"'{modelPath}' is not a Piper voice: its audio output is not a float tensor.", "Piper", modelPath);
    }

    /// <summary>
    /// Default generation settings of this voice: speaker 0 and the length and noise scales from
    /// the voice config. Unset values in the options passed to a generation method are taken from here.
    /// </summary>
    public PiperGenerationOptions DefaultOptions { get; }

    /// <summary>
    /// Phonemizes <paramref name="text"/> and queues its sentences for <see cref="TryGenerateNext"/>,
    /// replacing any queued sentences.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The speaker ID or a scale is out of range.</exception>
    public void StartGeneration(string text, PiperGenerationOptions? options = null)
    {
        using var lifetime = _lifetime.Enter();
        Start(_incremental, text, options);
    }

    private void Start(PiperSequence sequence, string text, PiperGenerationOptions? options)
    {
        sequence.Queue.Clear();
        var merged = Resolve(options);
        SetScales(sequence, merged);
        BuildPhonemeIdQueue(sequence.Queue, PhonemizeSentences(text));
    }

    private static void SetScales(PiperSequence sequence, PiperGenerationOptions options)
    {
        sequence.Scales[0] = OptionChecks.Required(options.NoiseScale);
        sequence.Scales[1] = OptionChecks.Required(options.LengthScale);
        sequence.Scales[2] = OptionChecks.Required(options.NoiseWScale);
        sequence.Speaker[0] = OptionChecks.Required(options.SpeakerId);
    }

    /// <summary>
    /// Merges <paramref name="options"/> with <see cref="DefaultOptions"/> and checks the speaker
    /// and scale settings.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    private PiperGenerationOptions Resolve(PiperGenerationOptions? options)
    {
        var merged = (options ?? new()).WithDefaults(DefaultOptions);
        merged.Validate();

        int speakers = Math.Max(_numSpeakers, 1);
        if (merged.SpeakerId >= speakers)
        {
            throw new ArgumentOutOfRangeException(nameof(options),
                $"Speaker ID {merged.SpeakerId} is out of range for this voice, which has {speakers} speaker(s).");
        }
        return merged;
    }

    /// <summary>
    /// Generates all sentences and returns the concatenated audio. A generation started with
    /// <see cref="StartGeneration"/> is not affected.
    /// </summary>
    public AudioResult Generate(string text, PiperGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var audio = new List<float>();
        foreach (var sentence in GenerateSentences(text, options, cancellationToken))
            audio.AddRange(sentence);
        return new AudioResult(audio.ToArray(), SampleRate);
    }

    /// <summary>
    /// Streams one result per sentence. Each stream has its own sentence queue.
    /// </summary>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(string text, PiperGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        // GenerateSentences is an iterator, so phonemization runs only when it is enumerated.
        Resolve(options);
        return TtsStreaming.FromSynchronous(() => GenerateSentences(text, options, cancellationToken), SampleRate, cancellationToken);
    }

    private IEnumerable<float[]> GenerateSentences(string text, PiperGenerationOptions? options, CancellationToken cancellationToken)
    {
        // The lease keeps the session alive while the stream is suspended between sentences.
        using var lease = _lifetime.AcquireLease();
        using var rented = _sequences.RentLease();
        var sequence = rented.Item;
        try
        {
            Start(sequence, text, options);
            while (true)
            {
                _lifetime.ThrowIfDisposed();
                cancellationToken.ThrowIfCancellationRequested();
                if (!GenerateNext(sequence, out PiperAudioChunk chunk))
                    yield break;
                yield return chunk.Samples.ToArray();
            }
        }
        finally
        {
            // A stream stopped early leaves sentences that the next renter must not see.
            sequence.Queue.Clear();
        }
    }

    /// <summary>
    /// Generates the next queued sentence. The chunk is valid until the next call. Returns false
    /// with an empty chunk when no sentences remain.
    /// </summary>
    /// <exception cref="CodecException">ONNX Runtime failed, or the audio output has an unexpected shape.</exception>
    public bool TryGenerateNext(out PiperAudioChunk chunk)
    {
        using var lifetime = _lifetime.Enter();
        return GenerateNext(_incremental, out chunk);
    }

    private bool GenerateNext(PiperSequence sequence, out PiperAudioChunk chunk)
    {
        if (sequence.Queue.Count == 0)
        {
            chunk = new PiperAudioChunk
            {
                Samples = [],
                SampleRate = SampleRate,
                IsLast = true,
                Phonemes = [],
                PhonemeIds = [],
                Alignments = [],
            };
            return false;
        }

        (int[] nextPhonemes, long[] nextIds) = sequence.Queue.Dequeue();

        if (sequence.Ids.Length < nextIds.Length)
        {
            sequence.Ids = new long[nextIds.Length];
        }
        nextIds.CopyTo(sequence.Ids, 0);
        sequence.Lengths[0] = nextIds.Length;

        using OrtValue inputIds = OrtValue.CreateTensorValueFromMemory(
            _cpuMemoryInfo, sequence.Ids.AsMemory(0, nextIds.Length), [1, nextIds.Length]);
        using OrtValue inputLengths = OrtValue.CreateTensorValueFromMemory(
            _cpuMemoryInfo, sequence.Lengths.AsMemory(), [1]);
        using OrtValue scales = OrtValue.CreateTensorValueFromMemory(
            _cpuMemoryInfo, sequence.Scales.AsMemory(), [3]);

        using OrtIoBinding binding = _session.CreateIoBinding();
        using OrtValue? speakerValue = _hasSpeakerInput
            ? OrtValue.CreateTensorValueFromMemory(_cpuMemoryInfo, sequence.Speaker.AsMemory(), [1])
            : null;

        IDisposableReadOnlyCollection<OrtValue> results;
        try
        {
            binding.BindInput(IdsInput, inputIds);
            binding.BindInput(LengthsInput, inputLengths);
            binding.BindInput(ScalesInput, scales);
            if (speakerValue is not null)
                binding.BindInput(SpeakerInput, speakerValue);

            foreach (string outputName in _outputNames)
            {
                binding.BindOutputToDevice(outputName, _cpuMemoryInfo);
            }

            _session.RunWithBinding(_runOptions, binding);
            results = binding.GetOutputValues();
        }
        catch (OnnxRuntimeException ex)
        {
            throw new CodecException($"Piper generation failed: {ex.Message}", "Piper", CodecOperation.Decoding, innerException: ex);
        }

        using IDisposableReadOnlyCollection<OrtValue> outputs = results;

        ReadOnlySpan<float> audioSpan = ReadAudio(outputs[0]);
        if (sequence.Samples.Length < audioSpan.Length)
        {
            sequence.Samples = new float[audioSpan.Length];
        }
        audioSpan.CopyTo(sequence.Samples);
        int numSamples = audioSpan.Length;

        if (sequence.PhonemeIds.Length < nextIds.Length)
        {
            sequence.PhonemeIds = new int[nextIds.Length];
        }
        int phonemeIdCount = 0;
        foreach (long id in nextIds)
        {
            if (id is >= int.MinValue and <= int.MaxValue)
            {
                sequence.PhonemeIds[phonemeIdCount++] = (int)id;
            }
        }

        int numAlignments = outputs.Count > 1 ? ReadAlignments(sequence, outputs[1], nextIds.Length) : 0;

        chunk = new PiperAudioChunk
        {
            Samples = sequence.Samples.AsSpan(0, numSamples),
            SampleRate = SampleRate,
            IsLast = sequence.Queue.Count == 0,
            Phonemes = nextPhonemes,
            PhonemeIds = sequence.PhonemeIds.AsSpan(0, phonemeIdCount),
            Alignments = sequence.Alignments.AsSpan(0, numAlignments),
        };

        return true;
    }

    /// <summary>
    /// The audio output, which must be float with every axis before the samples of size 1.
    /// </summary>
    private static ReadOnlySpan<float> ReadAudio(OrtValue output)
    {
        var info = output.GetTensorTypeAndShape();
        var shape = info.Shape;
        if (info.ElementDataType != TensorElementType.Float || shape.Length == 0 || shape.Take(shape.Length - 1).Any(d => d != 1))
        {
            throw new CodecException(
                $"Piper audio output has type {info.ElementDataType} and shape [{string.Join(", ", shape)}]. Expected float [1, ..., samples].",
                "Piper", CodecOperation.Decoding);
        }

        return output.GetTensorDataAsSpan<float>();
    }

    /// <summary>
    /// Converts a second output holding the frames of each phoneme id (the VITS duration
    /// <c>Ceil</c> tensor that upstream's alignment patch exposes) into sample counts. An output of
    /// another type or size is not an alignment and gives none.
    /// </summary>
    private int ReadAlignments(PiperSequence sequence, OrtValue output, int idCount)
    {
        var info = output.GetTensorTypeAndShape();
        if (info.ElementDataType != TensorElementType.Float || info.ElementCount != idCount)
            return 0;

        var frames = output.GetTensorDataAsSpan<float>();
        if (sequence.Alignments.Length < idCount)
        {
            sequence.Alignments = new int[idCount];
        }
        for (int i = 0; i < idCount; i++)
        {
            sequence.Alignments[i] = (int)(frames[i] * _hopLength);
        }
        return idCount;
    }

    private void BuildPhonemeIdQueue(Queue<(int[] Phonemes, long[] Ids)> queue, IReadOnlyList<string> sentencePhonemes)
    {
        foreach (string phonemesStr in sentencePhonemes)
        {
            if (phonemesStr.Length == 0)
            {
                continue;
            }

            string normalized = phonemesStr.Normalize(NormalizationForm.FormD);
            int estimatedCapacity = (normalized.Length * 3) + 6;

            List<int> codepoints = new(estimatedCapacity) { PhonemeBos, PhonemeBos, PhonemeSeparator };
            List<long> ids = new(estimatedCapacity) { BosId, PadId };

            bool inLangFlag = false;

            foreach (Rune rune in normalized.EnumerateRunes())
            {
                if (inLangFlag)
                {
                    if (rune.Value == ')')
                    {
                        inLangFlag = false;
                    }
                    continue;
                }

                if (rune.Value == '(')
                {
                    inLangFlag = true;
                    continue;
                }

                if (_phonemeIdMap.TryGetValue(rune.Value, out long[]? idsForPhoneme))
                {
                    foreach (long id in idsForPhoneme)
                    {
                        codepoints.Add(rune.Value);
                        ids.Add(id);

                        codepoints.Add(rune.Value);
                        ids.Add(PadId);

                        codepoints.Add(PhonemeSeparator);
                    }
                }
            }

            codepoints.Add(PhonemeEos);
            ids.Add(EosId);
            codepoints.Add(PhonemeSeparator);

            queue.Enqueue(([.. codepoints], [.. ids]));
        }
    }

    private List<string> PhonemizeSentences(string text) =>
        [.. SentenceBoundary.Split(_phonemizer.Phonemize(text, _espeakVoice)).Where(sentence => sentence.Length > 0)];

    private static int? GetCodepoint(string s) =>
        string.IsNullOrEmpty(s) ? null : Rune.GetRuneAt(s, 0).Value;

    /// <summary>
    /// Waits for running calls, then releases the session and run options. An open stream delays
    /// the release until the stream is disposed.
    /// </summary>
    public void Dispose()
    {
        _lifetime.TryDispose(() =>
        {
            _sequences.Dispose();
            _runOptions.Dispose();
            _session.Dispose();
        });
    }
}