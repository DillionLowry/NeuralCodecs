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
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models;

/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed class PiperSynthesizer : ITextToSpeech<PiperGenerationOptions>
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
    private const int DefaultSampleRate = 22050;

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

    private PiperSynthesizer((InferenceSession Session, PiperVoiceConfigDto Config, EspeakPhonemizer Phonemizer) voice)
    {
        var (session, config, phonemizer) = voice;
        _session = session;
        _phonemizer = phonemizer;
        _outputNames = [.. session.OutputNames];
        _espeakVoice = (config.Espeak?.Voice ?? "en-us").ToLowerInvariant();
        // Whether a speaker id is fed depends on the graph. The config says how many there are.
        _hasSpeakerInput = session.InputMetadata.ContainsKey(SpeakerInput);
        _numSpeakers = _hasSpeakerInput ? Math.Max(config.NumSpeakers, 1) : 1;
        if (!_hasSpeakerInput && config.NumSpeakers > 1)
            Trace.TraceWarning(
                $"Piper: the voice config lists {config.NumSpeakers} speakers, but the model has no '{SpeakerInput}' input. Only speaker 0 is available.");
        _hopLength = config.HopLength ?? DefaultHopLength;
        SampleRate = config.Audio?.SampleRate ?? DefaultSampleRate;

        DefaultOptions = new PiperGenerationOptions
        {
            SpeakerId = 0,
            LengthScale = config.Inference?.LengthScale ?? DefaultLengthScale,
            NoiseScale = config.Inference?.NoiseScale ?? DefaultNoiseScale,
            NoiseWScale = config.Inference?.NoiseW ?? DefaultNoiseWScale
        };

        _lengthScale = OptionChecks.Required(DefaultOptions.LengthScale);
        _noiseScale = OptionChecks.Required(DefaultOptions.NoiseScale);
        _noiseWScale = OptionChecks.Required(DefaultOptions.NoiseWScale);

        var phonemeIdMap = new Dictionary<int, long[]>();
        foreach ((string fromPhoneme, long[] toIds) in config.PhonemeIdMap!)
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

    private static (InferenceSession Session, PiperVoiceConfigDto Config, EspeakPhonemizer Phonemizer) Load(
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

    private static (InferenceSession Session, PiperVoiceConfigDto Config, EspeakPhonemizer Phonemizer) LoadFiles(
        string modelPath, string configPath, string espeakDataPath, OnnxRuntimeOptions? runtimeOptions)
    {
        var config = ReadConfig(configPath);

        var symbols = config.PhonemeIdMap!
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

    private static PiperVoiceConfigDto ReadConfig(string configPath)
    {
        PiperVoiceConfigDto? config;
        try
        {
            using FileStream configStream = File.OpenRead(configPath);
            config = JsonSerializer.Deserialize(configStream, PiperJsonContext.Default.PiperVoiceConfigDto);
        }
        catch (JsonException ex)
        {
            throw new LoadException($"Failed to parse voice config '{configPath}': {ex.Message}", ex, "Piper", configPath);
        }

        var problem = config switch
        {
            null => "it is null.",
            { PhonemeIdMap: null or { Count: 0 } } => "it has no phoneme_id_map.",
            _ when config.PhonemeIdMap.Values.Any(ids => ids is null) => "phoneme_id_map has a null entry.",
            { Audio.SampleRate: <= 0 } => "audio.sample_rate must be positive.",
            { HopLength: <= 0 } => "hop_length must be positive.",
            _ => null
        };
        return problem is null
            ? config!
            : throw new LoadException($"Voice config '{configPath}' is not usable: {problem}", "Piper", configPath);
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
        ObjectDisposedException.ThrowIf(_disposed, this);

        _phonemeQueue.Clear();

        var merged = Resolve(options);

        _lengthScale = OptionChecks.Required(merged.LengthScale);
        _noiseScale = OptionChecks.Required(merged.NoiseScale);
        _noiseWScale = OptionChecks.Required(merged.NoiseWScale);
        _speakerId = OptionChecks.Required(merged.SpeakerId);

        List<string> sentencePhonemes = PhonemizeSentences(text);
        BuildPhonemeIdQueue(sentencePhonemes);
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
    /// Generates all sentences and returns the concatenated audio. This resets any generation
    /// started with <see cref="StartGeneration"/>.
    /// </summary>
    public AudioResult Generate(string text, PiperGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        var audio = new List<float>();
        foreach (var sentence in GenerateSentences(text, options, cancellationToken))
            audio.AddRange(sentence);
        return new AudioResult(audio.ToArray(), SampleRate);
    }

    /// <summary>
    /// Streams one result per sentence. The voice holds one sentence queue, so do not interleave
    /// this with <see cref="StartGeneration"/> or another stream on the same instance.
    /// </summary>
    public IAsyncEnumerable<AudioResult> GenerateStreamAsync(string text, PiperGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        // GenerateSentences is an iterator, so StartGeneration runs only when it is enumerated.
        Resolve(options);
        return TtsStreaming.FromSynchronous(() => GenerateSentences(text, options, cancellationToken), SampleRate, cancellationToken);
    }

    private IEnumerable<float[]> GenerateSentences(string text, PiperGenerationOptions? options, CancellationToken cancellationToken)
    {
        StartGeneration(text, options);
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
        TryGenerateNext(out PiperAudioChunk chunk) ? chunk.Samples.ToArray() : null;

    /// <summary>
    /// Generates the next queued sentence. The chunk is valid until the next call. Returns false
    /// with an empty chunk when no sentences remain.
    /// </summary>
    /// <exception cref="CodecException">ONNX Runtime failed, or the audio output has an unexpected shape.</exception>
    public bool TryGenerateNext(out PiperAudioChunk chunk)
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
            return false;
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
        _speakerBuffer[0] = _speakerId;
        using OrtValue? speakerValue = _hasSpeakerInput
            ? OrtValue.CreateTensorValueFromMemory(_cpuMemoryInfo, _speakerBuffer.AsMemory(), [1])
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

        int numAlignments = outputs.Count > 1 ? ReadAlignments(outputs[1], nextIds.Length) : 0;

        chunk = new PiperAudioChunk
        {
            Samples = _chunkSamples.AsSpan(0, numSamples),
            SampleRate = SampleRate,
            IsLast = _phonemeQueue.Count == 0,
            Phonemes = _chunkPhonemes,
            PhonemeIds = _chunkPhonemeIds.AsSpan(0, phonemeIdCount),
            Alignments = _chunkAlignments.AsSpan(0, numAlignments),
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
            throw new CodecException(
                $"Piper audio output has type {info.ElementDataType} and shape [{string.Join(", ", shape)}]. Expected float [1, ..., samples].",
                "Piper", CodecOperation.Decoding);
        return output.GetTensorDataAsSpan<float>();
    }

    /// <summary>
    /// Converts a second output holding the frames of each phoneme id (the VITS duration
    /// <c>Ceil</c> tensor that upstream's alignment patch exposes) into sample counts. An output of
    /// another type or size is not an alignment and gives none.
    /// </summary>
    private int ReadAlignments(OrtValue output, int idCount)
    {
        var info = output.GetTensorTypeAndShape();
        if (info.ElementDataType != TensorElementType.Float || info.ElementCount != idCount)
            return 0;

        var frames = output.GetTensorDataAsSpan<float>();
        if (_chunkAlignments.Length < idCount)
        {
            _chunkAlignments = new int[idCount];
        }
        for (int i = 0; i < idCount; i++)
        {
            _chunkAlignments[i] = (int)(frames[i] * _hopLength);
        }
        return idCount;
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