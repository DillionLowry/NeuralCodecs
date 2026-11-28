using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Text;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.Piper;

/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed class PiperSynthesizer : ITextToSpeech<PiperSynthesizeOptions?>
{
    private const long PadId = 0;
    private const long BosId = 1;
    private const long EosId = 2;

    private const int PhonemeBos = '^';
    private const int PhonemeEos = '$';
    private const int PhonemeSeparator = 0;

    private const float DefaultLengthScale = 1.0f;
    private const float DefaultNoiseScale = 0.667f;
    private const float DefaultNoiseWScale = 0.8f;
    private const int DefaultHopLength = 256;

    // Stock espeak-ng has no terminator API, so sentences are split from punctuated phoneme text.
    private static readonly Regex SentenceBoundary = new(@"(?<=[.?!])\s+", RegexOptions.Compiled);

    private readonly InferenceSession _session;
    private readonly RunOptions _runOptions = new();
    private readonly OrtMemoryInfo _cpuMemoryInfo = OrtMemoryInfo.DefaultInstance;
    private readonly string[] _outputNames;
    private readonly string _espeakVoice;
    private readonly EspeakPhonemizer _phonemizer;
    private readonly int _numSpeakers;
    private readonly IReadOnlyDictionary<int, long[]> _phonemeIdMap;
    private readonly int _hopLength = DefaultHopLength;

    private readonly float _defaultLengthScale;
    private readonly float _defaultNoiseScale;
    private readonly float _defaultNoiseWScale;

    private readonly Queue<(int[] Phonemes, long[] Ids)> _phonemeQueue = new();

    private long[] _idsBuffer = new long[256];
    private readonly long[] _lengthsBuffer = new long[1];
    private readonly float[] _scalesBuffer = new float[3];
    private readonly long[] _speakerBuffer = new long[1];

    private float[] _chunkSamples = [];
    private int[] _chunkPhonemes = [];
    private int[] _chunkPhonemeIds = [];
    private int[] _chunkAlignments = [];

    private float _lengthScale;
    private float _noiseScale;
    private float _noiseWScale;
    private long _speakerId;
    private bool _disposed;

    /// <inheritdoc/>
    public int SampleRate { get; }

    private PiperSynthesizer(InferenceSession session, PiperVoiceConfigDto config, int sampleRate, EspeakPhonemizer phonemizer)
    {
        _session = session;
        _phonemizer = phonemizer;
        _outputNames = [.. session.OutputNames];
        _espeakVoice = (config.Espeak?.Voice ?? "en-us").ToLowerInvariant();
        _numSpeakers = config.NumSpeakers;
        SampleRate = sampleRate;

        _defaultLengthScale = config.Inference?.LengthScale ?? DefaultLengthScale;
        _defaultNoiseScale = config.Inference?.NoiseScale ?? DefaultNoiseScale;
        _defaultNoiseWScale = config.Inference?.NoiseW ?? DefaultNoiseWScale;

        _lengthScale = _defaultLengthScale;
        _noiseScale = _defaultNoiseScale;
        _noiseWScale = _defaultNoiseWScale;

        var phonemeIdMap = new Dictionary<int, long[]>();
        if (config.PhonemeIdMap is not null)
        {
            foreach ((string fromPhoneme, long[] toIds) in config.PhonemeIdMap)
            {
                int? codepoint = GetCodepoint(fromPhoneme);
                if (codepoint is not null)
                {
                    phonemeIdMap[codepoint.Value] = toIds;
                }
            }
        }

        _phonemeIdMap = phonemeIdMap;
    }

    /// <param name="modelPath">Piper voice ONNX file.</param>
    /// <param name="configPath">Voice JSON. Defaults to the model path plus .json.</param>
    /// <param name="espeakDataPath">Directory containing espeak-ng-data.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public static PiperSynthesizer Create(string modelPath, string? configPath, string espeakDataPath, OnnxRuntimeOptions? runtimeOptions = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        ArgumentException.ThrowIfNullOrEmpty(espeakDataPath);

        configPath ??= modelPath + ".json";

        PiperVoiceConfigDto config;
        using (FileStream configStream = File.OpenRead(configPath))
        {
            config = JsonSerializer.Deserialize(configStream, PiperJsonContext.Default.PiperVoiceConfigDto)
                ?? throw new InvalidDataException($"Failed to parse voice config '{configPath}'.");
        }

        var symbols = (config.PhonemeIdMap ?? [])
            .Where(pair => pair.Value is { Length: > 0 })
            .ToDictionary(pair => pair.Key, pair => (int)pair.Value[0]);
        var phonemizer = new EspeakPhonemizer(new EspeakConfig { DataPath = espeakDataPath }, symbols);

        var sessionOptions = OnnxRuntimeOptions.Resolve(runtimeOptions, new OnnxRuntimeOptions
        {
            Device = DeviceConfiguration.CPU,
            EnableMemoryPattern = true,
            EnableCpuMemArena = true,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = Environment.ProcessorCount,
            InterOpNumThreads = 1,
            // Spinning reduces wake-up latency for this CPU session without starving other sessions.
            AllowSpinning = true,
        });

        var session = OnnxSessionFactory.Create(modelPath, sessionOptions);
        return new PiperSynthesizer(session, config, config.Audio?.SampleRate ?? 22050, phonemizer);
    }

    /// <summary>
    /// Returns speaker 0 and the length and noise scales from the voice config.
    /// </summary>
    public PiperSynthesizeOptions GetDefaultOptions()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new(
        SpeakerId: 0,
        LengthScale: _defaultLengthScale,
        NoiseScale: _defaultNoiseScale,
        NoiseWScale: _defaultNoiseWScale);
    }

    /// <summary>
    /// Phonemizes <paramref name="text"/> and queues its sentences for <see cref="SynthesizeNext"/>,
    /// replacing any queued sentences. Null options use <see cref="GetDefaultOptions"/>.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The speaker ID or a scale is out of range.</exception>
    public void StartSynthesis(string text, PiperSynthesizeOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        _phonemeQueue.Clear();

        PiperSynthesizeOptions resolved = CheckOptions(options);

        _lengthScale = resolved.LengthScale;
        _noiseScale = resolved.NoiseScale;
        _noiseWScale = resolved.NoiseWScale;
        _speakerId = resolved.SpeakerId;

        List<string> sentencePhonemes = PhonemizeSentences(text);
        BuildPhonemeIdQueue(sentencePhonemes);
    }

    /// <summary>
    /// Checks the speaker and scale settings and returns the options, or the defaults when null.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    private PiperSynthesizeOptions CheckOptions(PiperSynthesizeOptions? options)
    {
        PiperSynthesizeOptions resolved = options ?? GetDefaultOptions();
        int speakers = Math.Max(_numSpeakers, 1);
        if (resolved.SpeakerId < 0 || resolved.SpeakerId >= speakers)
        {
            throw new ArgumentOutOfRangeException(nameof(options),
                $"Speaker ID {resolved.SpeakerId} is out of range for this voice, which has {speakers} speaker(s).");
        }

        // A default-constructed options struct has LengthScale 0, which would produce no audio.
        OptionChecks.Positive(resolved.LengthScale, nameof(PiperSynthesizeOptions.LengthScale));
        OptionChecks.NonNegative(resolved.NoiseScale, nameof(PiperSynthesizeOptions.NoiseScale));
        OptionChecks.NonNegative(resolved.NoiseWScale, nameof(PiperSynthesizeOptions.NoiseWScale));
        return resolved;
    }

    /// <summary>
    /// Synthesizes all sentences and returns the concatenated audio. Null options use <see
    /// cref="GetDefaultOptions"/>. This resets any synthesis started with <see cref="StartSynthesis"/>.
    /// </summary>
    public AudioResult Synthesize(string text, PiperSynthesizeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var audio = new List<float>();
        foreach (var sentence in SynthesizeSentences(text, options, cancellationToken))
            audio.AddRange(sentence);
        return new AudioResult(audio.ToArray(), SampleRate);
    }

    /// <summary>
    /// Streams one result per sentence. The synthesizer holds one sentence queue, so do not
    /// interleave this with <see cref="StartSynthesis"/> or another stream on the same instance.
    /// </summary>
    public IAsyncEnumerable<AudioResult> SynthesizeStreamAsync(string text, PiperSynthesizeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        // SynthesizeSentences is an iterator, so StartSynthesis runs only when it is enumerated.
        CheckOptions(options);
        return TtsStreaming.FromSynchronous(() => SynthesizeSentences(text, options, cancellationToken), SampleRate, cancellationToken);
    }

    private IEnumerable<float[]> SynthesizeSentences(string text, PiperSynthesizeOptions? options, CancellationToken cancellationToken)
    {
        StartSynthesis(text, options);
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var samples = NextSentence();
            if (samples is null)
                yield break;
            yield return samples;
        }
    }

    private float[]? NextSentence() =>
        SynthesizeNext(out PiperAudioChunk chunk) == PiperSynthesisStatus.Ok ? chunk.Samples.ToArray() : null;

    /// <summary>
    /// Synthesizes the next queued sentence. The chunk is valid until the next call. Returns <see
    /// cref="PiperSynthesisStatus.Done"/> with an empty chunk when no sentences remain.
    /// </summary>
    public PiperSynthesisStatus SynthesizeNext(out PiperAudioChunk chunk)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_phonemeQueue.Count == 0)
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
            return PiperSynthesisStatus.Done;
        }

        (int[] nextPhonemes, long[] nextIds) = _phonemeQueue.Dequeue();

        if (_idsBuffer.Length < nextIds.Length)
        {
            _idsBuffer = new long[nextIds.Length];
        }
        nextIds.CopyTo(_idsBuffer, 0);
        _lengthsBuffer[0] = nextIds.Length;
        _scalesBuffer[0] = _noiseScale;
        _scalesBuffer[1] = _lengthScale;
        _scalesBuffer[2] = _noiseWScale;

        using OrtValue inputIds = OrtValue.CreateTensorValueFromMemory(
            _cpuMemoryInfo, _idsBuffer.AsMemory(0, nextIds.Length), [1, nextIds.Length]);
        using OrtValue inputLengths = OrtValue.CreateTensorValueFromMemory(
            _cpuMemoryInfo, _lengthsBuffer.AsMemory(), [1]);
        using OrtValue scales = OrtValue.CreateTensorValueFromMemory(
            _cpuMemoryInfo, _scalesBuffer.AsMemory(), [3]);

        using OrtIoBinding binding = _session.CreateIoBinding();
        binding.BindInput("input", inputIds);
        binding.BindInput("input_lengths", inputLengths);
        binding.BindInput("scales", scales);

        OrtValue? speakerValue = null;
        if (_numSpeakers > 1)
        {
            _speakerBuffer[0] = _speakerId;
            speakerValue = OrtValue.CreateTensorValueFromMemory(_cpuMemoryInfo, _speakerBuffer.AsMemory(), [1]);
            binding.BindInput("sid", speakerValue);
        }

        foreach (string outputName in _outputNames)
        {
            binding.BindOutputToDevice(outputName, _cpuMemoryInfo);
        }

        try
        {
            _session.RunWithBinding(_runOptions, binding);
        }
        finally
        {
            speakerValue?.Dispose();
        }

        using IDisposableReadOnlyCollection<OrtValue> outputs = binding.GetOutputValues();

        ReadOnlySpan<float> audioSpan = outputs[0].GetTensorDataAsSpan<float>();
        if (_chunkSamples.Length < audioSpan.Length)
        {
            _chunkSamples = new float[audioSpan.Length];
        }
        audioSpan.CopyTo(_chunkSamples);
        int numSamples = audioSpan.Length;

        _chunkPhonemes = nextPhonemes;

        if (_chunkPhonemeIds.Length < nextIds.Length)
        {
            _chunkPhonemeIds = new int[nextIds.Length];
        }
        int phonemeIdCount = 0;
        foreach (long id in nextIds)
        {
            if (id is >= int.MinValue and <= int.MaxValue)
            {
                _chunkPhonemeIds[phonemeIdCount++] = (int)id;
            }
        }

        int numAlignments = 0;
        if (outputs.Count > 1)
        {
            ReadOnlySpan<float> alignmentsSpan = outputs[1].GetTensorDataAsSpan<float>();
            numAlignments = alignmentsSpan.Length;
            if (_chunkAlignments.Length < numAlignments)
            {
                _chunkAlignments = new int[numAlignments];
            }
            for (int i = 0; i < numAlignments; i++)
            {
                _chunkAlignments[i] = (int)(alignmentsSpan[i] * _hopLength);
            }
        }

        chunk = new PiperAudioChunk
        {
            Samples = _chunkSamples.AsSpan(0, numSamples),
            SampleRate = SampleRate,
            IsLast = _phonemeQueue.Count == 0,
            Phonemes = _chunkPhonemes,
            PhonemeIds = _chunkPhonemeIds.AsSpan(0, phonemeIdCount),
            Alignments = _chunkAlignments.AsSpan(0, numAlignments),
        };

        return PiperSynthesisStatus.Ok;
    }

    private void BuildPhonemeIdQueue(IReadOnlyList<string> sentencePhonemes)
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

            _phonemeQueue.Enqueue(([.. codepoints], [.. ids]));
        }
    }

    private List<string> PhonemizeSentences(string text) =>
        [.. SentenceBoundary.Split(_phonemizer.Phonemize(text, _espeakVoice)).Where(sentence => sentence.Length > 0)];

    private static int? GetCodepoint(string s) =>
        string.IsNullOrEmpty(s) ? null : Rune.GetRuneAt(s, 0).Value;

    /// <summary>
    /// Releases the session and run options.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _runOptions.Dispose();
        _session.Dispose();
    }
}