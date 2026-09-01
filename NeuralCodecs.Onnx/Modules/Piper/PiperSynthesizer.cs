using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;

namespace Piper;

public sealed class PiperSynthesizer : IDisposable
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

    private static int s_espeakRefCount;
    private static readonly Lock s_espeakLock = new();

    private readonly InferenceSession _session;
    private readonly RunOptions _runOptions = new();
    private readonly OrtMemoryInfo _cpuMemoryInfo = OrtMemoryInfo.DefaultInstance;
    private readonly string[] _outputNames;
    private readonly string _espeakVoice;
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

    public int SampleRate { get; }

    private PiperSynthesizer(InferenceSession session, PiperVoiceConfigDto config, int sampleRate)
    {
        _session = session;
        _outputNames = [.. session.OutputNames];
        _espeakVoice = config.Espeak?.Voice ?? "en-us";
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

    public static PiperSynthesizer Create(string modelPath, string? configPath, string espeakDataPath)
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

        InitializeEspeak(espeakDataPath);

        int physicalThreads = Environment.ProcessorCount;
        SessionOptions sessionOptions = new()
        {
            EnableMemoryPattern = true,
            EnableCpuMemArena = true,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            IntraOpNumThreads = physicalThreads,
            InterOpNumThreads = 1,
        };
        //sessionOptions.DisableProfiling();
        sessionOptions.AddSessionConfigEntry("session.intra_op.allow_spinning", "1");

        InferenceSession session;
        try
        {
            session = new InferenceSession(modelPath, sessionOptions);
        }
        catch
        {
            ReleaseEspeak();
            throw;
        }

        return new PiperSynthesizer(session, config, config.Audio?.SampleRate ?? 22050);
    }

    public PiperSynthesizeOptions GetDefaultOptions() => new(
        SpeakerId: 0,
        LengthScale: _defaultLengthScale,
        NoiseScale: _defaultNoiseScale,
        NoiseWScale: _defaultNoiseWScale);

    public void StartSynthesis(string text, PiperSynthesizeOptions? options = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (EspeakNative.SetVoiceByName(_espeakVoice) != EspeakNative.Ok)
        {
            throw new PiperException("Failed to set espeak-ng voice.");
        }

        _phonemeQueue.Clear();

        PiperSynthesizeOptions resolved = options ?? GetDefaultOptions();
        _lengthScale = resolved.LengthScale;
        _noiseScale = resolved.NoiseScale;
        _noiseWScale = resolved.NoiseWScale;
        _speakerId = resolved.SpeakerId;

        List<string> sentencePhonemes = PhonemizeSentences(text);
        BuildPhonemeIdQueue(sentencePhonemes);
    }

    public PiperSynthesisStatus SynthesizeNext(out PiperAudioChunk chunk)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_phonemeQueue.Count == 0)
        {
            chunk = new PiperAudioChunk
            {
                Samples = ReadOnlySpan<float>.Empty,
                SampleRate = SampleRate,
                IsLast = true,
                Phonemes = ReadOnlySpan<int>.Empty,
                PhonemeIds = ReadOnlySpan<int>.Empty,
                Alignments = ReadOnlySpan<int>.Empty,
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

    private static unsafe List<string> PhonemizeSentences(string text)
    {
        byte[] utf8 = Encoding.UTF8.GetBytes(text + "\0");
        List<StringBuilder> sentences = [new StringBuilder()];
        int currentIndex = 0;

        fixed (byte* textBytes = utf8)
        {
            nint textPtr = (nint)textBytes;

            while (textPtr != 0)
            {
                int terminator;
                nint phonemesPtr = EspeakNative.TextToPhonemesWithTerminator(
                    &textPtr, EspeakNative.CharsAuto, EspeakNative.PhonemesIpa, &terminator);

                if (phonemesPtr != 0)
                {
                    string? phonemes = Marshal.PtrToStringUTF8(phonemesPtr);
                    if (phonemes is not null)
                    {
                        sentences[currentIndex].Append(phonemes);
                    }
                }

                terminator &= 0x000FFFFF;

                string terminatorStr = terminator switch
                {
                    EspeakNative.ClausePeriod => ".",
                    EspeakNative.ClauseQuestion => "?",
                    EspeakNative.ClauseExclamation => "!",
                    EspeakNative.ClauseComma => ", ",
                    EspeakNative.ClauseColon => ": ",
                    EspeakNative.ClauseSemicolon => "; ",
                    _ => string.Empty,
                };

                sentences[currentIndex].Append(terminatorStr);

                if ((terminator & EspeakNative.ClauseTypeSentence) == EspeakNative.ClauseTypeSentence)
                {
                    sentences.Add(new StringBuilder());
                    currentIndex = sentences.Count - 1;
                }
            }
        }

        return sentences.ConvertAll(sb => sb.ToString());
    }

    private static int? GetCodepoint(string s) =>
        string.IsNullOrEmpty(s) ? null : Rune.GetRuneAt(s, 0).Value;

    private static void InitializeEspeak(string espeakDataPath)
    {
        lock (s_espeakLock)
        {
            if (s_espeakRefCount == 0 &&
                EspeakNative.Initialize(EspeakNative.AudioOutputSynchronous, 0, espeakDataPath, 0) < 0)
            {
                throw new PiperException("Failed to initialize espeak-ng.");
            }

            s_espeakRefCount++;
        }
    }

    private static void ReleaseEspeak()
    {
        lock (s_espeakLock)
        {
            s_espeakRefCount--;
            if (s_espeakRefCount == 0)
            {
                EspeakNative.Terminate();
            }
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _runOptions.Dispose();
        _cpuMemoryInfo.Dispose();
        _session.Dispose();
        ReleaseEspeak();
    }
}
