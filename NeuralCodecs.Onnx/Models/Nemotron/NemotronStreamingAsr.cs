using NeuralCodecs.Core.Exceptions;
using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Asr;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Audio;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Text;
using System.Text.RegularExpressions;
using GenAiModel = Microsoft.ML.OnnxRuntimeGenAI.Model;
using GenAiTokenizer = Microsoft.ML.OnnxRuntimeGenAI.Tokenizer;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Nemotron 3.5 multilingual streaming ASR on the ONNX Runtime GenAI streaming processor.
/// Input is mono float PCM at 16 kHz. <see cref="Transcribe(ReadOnlySpan{float}, int, CancellationToken)"/>
/// resamples other rates.
/// </summary>
/// <remarks>
/// Thread safety: the instance is safe for concurrent use. Each stream has its own encoder and
/// decoder state. Streams may run on different threads, but one stream must not be used from
/// more than one thread at a time. Disposing the instance waits for running calls on its streams,
/// then disposes the open streams, which hold native references to the model. Calls that start
/// afterwards throw <see cref="ObjectDisposedException"/>.
/// </remarks>
public sealed partial class NemotronStreamingAsr : IAutomaticSpeechRecognition
{
    /// <summary>
    /// Sample rate the model expects, in Hz.
    /// </summary>
    public const int SampleRate = 16000;

    private readonly GenAiModel _model;
    private readonly GenAiTokenizer _tokenizer;
    private readonly int? _languageIndex;
    private readonly HashSet<NemotronAsrStream> _streams = [];
    private readonly Lock _streamsLock = new();
    private readonly LifetimeGuard _lifetime = new(typeof(NemotronStreamingAsr));

    /// <summary>Loads the Nemotron streaming recognizer from a GenAI model directory.</summary>
    /// <param name="modelDirectory">Directory containing genai_config.json.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.</param>
    /// <param name="languageIndex">Raw lang_id passed to the encoder. Null uses the runtime default.</param>
    /// <exception cref="global::NeuralCodecs.Core.Exceptions.LoadException">The model files are missing or cannot be loaded.</exception>
    public NemotronStreamingAsr(string modelDirectory, OnnxRuntimeOptions? runtimeOptions = null, int? languageIndex = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelDirectory);
        if (!File.Exists(Path.Combine(modelDirectory, "genai_config.json")))
            throw new LoadException($"genai_config.json was not found in {modelDirectory}.", "Nemotron", modelDirectory);
        if (languageIndex is < 0 or >= 128)
            throw new ArgumentOutOfRangeException(nameof(languageIndex), "The encoder accepts language indices 0 through 127.");

        try
        {
            _languageIndex = languageIndex;
            _model = GenAiModelLoader.Load(modelDirectory, runtimeOptions);
            try
            {
                _tokenizer = new GenAiTokenizer(_model);
            }
            catch
            {
                _model.Dispose();
                throw;
            }
        }
        catch (Exception ex) when (ModelLoad.IsLoadFailure(ex))
        {
            throw ModelLoad.Wrap("Nemotron", modelDirectory, ex);
        }
    }

    /// <summary>
    /// Starts an independent stream with its own encoder and decoder state. Disposing this
    /// instance also disposes the stream.
    /// </summary>
    public NemotronAsrStream CreateStream()
    {
        using var lifetime = _lifetime.Enter();
        var stream = new NemotronAsrStream(this, _model, _tokenizer, _languageIndex);
        lock (_streamsLock)
            _streams.Add(stream);
        return stream;
    }

    /// <summary>Enters the lifetime guard for a call on one of this instance's streams.</summary>
    internal LifetimeGuard.Scope EnterLifetime() => _lifetime.Enter();

    internal void Release(NemotronAsrStream stream)
    {
        lock (_streamsLock)
            _streams.Remove(stream);
    }

    /// <summary>
    /// Transcribes a complete mono 16 kHz clip.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <param name="cancellationToken">Checked between audio slices and decoding steps.</param>
    public Transcription Transcribe(ReadOnlySpan<float> audio, CancellationToken cancellationToken = default) =>
        Transcribe(audio, SampleRate, cancellationToken);

    /// <summary>
    /// Transcribes a complete mono clip, resampling it to 16 kHz first when
    /// <paramref name="sampleRate"/> differs.
    /// </summary>
    /// <param name="audio">Mono samples.</param>
    /// <param name="sampleRate">Sample rate of <paramref name="audio"/> in Hz.</param>
    /// <param name="cancellationToken">Checked between audio slices and decoding steps.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="sampleRate"/> is not positive.</exception>
    public Transcription Transcribe(ReadOnlySpan<float> audio, int sampleRate, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        cancellationToken.ThrowIfCancellationRequested();

        var samples = sampleRate == SampleRate ? audio : AudioResampler.Resample(audio.ToArray(), sampleRate, SampleRate);

        using var stream = CreateStream();
        var text = new StringBuilder(stream.Push(samples, cancellationToken));
        text.Append(stream.Flush(cancellationToken));
        return new Transcription
        {
            Text = WhitespaceRegex().Replace(text.ToString(), " ").Trim(),
            Duration = samples.Length / (double)SampleRate,
        };
    }

    /// <summary>
    /// Transcribes a complete mono 16 kHz clip on the thread pool. See
    /// <see cref="Transcribe(ReadOnlySpan{float}, int, CancellationToken)"/>.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
    /// <param name="cancellationToken">Checked between audio slices and decoding steps.</param>
    public Task<Transcription> TranscribeAsync(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default) =>
        TranscribeAsync(audio, SampleRate, cancellationToken);

    /// <summary>
    /// Transcribes a complete mono clip on the thread pool, resampling it to 16 kHz first when
    /// <paramref name="sampleRate"/> differs.
    /// </summary>
    /// <param name="audio">Mono samples.</param>
    /// <param name="sampleRate">Sample rate of <paramref name="audio"/> in Hz.</param>
    /// <param name="cancellationToken">Checked between audio slices and decoding steps.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="sampleRate"/> is not positive.</exception>
    public Task<Transcription> TranscribeAsync(ReadOnlyMemory<float> audio, int sampleRate, CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        return Task.Run(() => Transcribe(audio.Span, sampleRate, cancellationToken), cancellationToken);
    }

    /// <summary>
    /// Reads, downmixes, and resamples an audio file with <see cref="AudioFile.Load"/>, then
    /// transcribes it.
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="audioFilePath"/> is null or empty.</exception>
    /// <exception cref="FileNotFoundException">The file does not exist.</exception>
    public Transcription TranscribeFile(string audioFilePath, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        ArgumentException.ThrowIfNullOrEmpty(audioFilePath);
        if (!File.Exists(audioFilePath))
            throw new FileNotFoundException($"Audio file not found: {audioFilePath}", audioFilePath);

        return Transcribe(AudioFile.Load(audioFilePath, SampleRate), cancellationToken);
    }

    /// <summary>
    /// Transcribes an audio file on the thread pool. See <see cref="TranscribeFile"/>.
    /// </summary>
    public Task<Transcription> TranscribeFileAsync(string audioFilePath, CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        ArgumentException.ThrowIfNullOrEmpty(audioFilePath);
        return Task.Run(() => TranscribeFile(audioFilePath, cancellationToken), cancellationToken);
    }

    /// <summary>
    /// Transcribes mono PCM audio. See <see cref="Transcribe(ReadOnlySpan{float}, int, CancellationToken)"/>.
    /// </summary>
    public Transcription Transcribe(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default) =>
        Transcribe(audio.Span, SampleRate, cancellationToken);

    int IAutomaticSpeechRecognition.SampleRate => SampleRate;

    /// <summary>
    /// Disposes the open streams, then releases the model and tokenizer.
    /// </summary>
    public void Dispose()
    {
        // Waits for running Push and Flush calls, so no stream is disposed under them.
        if (!_lifetime.TryDispose())
            return;

        NemotronAsrStream[] open;
        lock (_streamsLock)
            open = [.. _streams];
        foreach (var stream in open)
            stream.Dispose();

        _tokenizer.Dispose();
        _model.Dispose();
    }

    [GeneratedRegex(@"\s+")]
    private static partial Regex WhitespaceRegex();
}

/// <summary>
/// Incremental transcription state for one continuous audio stream.
/// </summary>
public sealed partial class NemotronAsrStream : IDisposable
{
    // Small writes are buffered, so bounded slices keep each completed chunk observable.
    private const int MaxPushSamples = 1600;

    // Keeps the owner alive while the stream is open. The native streaming processor holds a
    // plain reference to the model, so the model must outlive the stream.
    private readonly NemotronStreamingAsr _owner;
    private readonly TokenizerStream _tokenizerStream;
    private readonly StreamingProcessor _processor;
    private readonly GeneratorParams _generatorParams;
    private readonly Generator _generator;
    private bool _flushed;
    private bool _canceled;

    // Set atomically, because the owner's Dispose may dispose the stream on another thread.
    private int _disposed;

    internal NemotronAsrStream(NemotronStreamingAsr owner, Microsoft.ML.OnnxRuntimeGenAI.Model model, Microsoft.ML.OnnxRuntimeGenAI.Tokenizer tokenizer, int? languageIndex)
    {
        _owner = owner;
        _tokenizerStream = tokenizer.CreateStream();
        try
        {
            _processor = new StreamingProcessor(model);
            // The export's genai_config enables Silero VAD by default. On CUDA, GenAI (confirmed through
            // 0.20.0) crashes the process on the first chunk. SileroVadState wraps host buffers with the
            // model's device memory info and reads outputs as host memory. VAD works on CPU, but it stays
            // off on every device so transcripts do not depend on the execution provider.
            _processor.SetOption("use_vad", "false");
            _generatorParams = new GeneratorParams(model);
            _generator = new Generator(model, _generatorParams);
            if (languageIndex is int index)
                _generator.SetRuntimeOption("lang_id", index.ToString(System.Globalization.CultureInfo.InvariantCulture));
        }
        catch
        {
            _generator?.Dispose();
            _generatorParams?.Dispose();
            _processor?.Dispose();
            _tokenizerStream.Dispose();
            throw;
        }
    }

    /// <summary>
    /// The most recent locale tag emitted by the model, such as en-US.
    /// </summary>
    public string? DetectedLanguage { get; private set; }

    /// <summary>
    /// Feeds mono 16 kHz samples and returns any newly decoded text.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="NemotronStreamingAsr.SampleRate"/>.</param>
    /// <param name="cancellationToken">
    /// Checked between audio slices and decoding steps. A canceled stream has consumed part of the
    /// audio, so it rejects further calls.
    /// </param>
    /// <exception cref="InvalidOperationException">The stream was flushed or canceled.</exception>
    public string Push(ReadOnlySpan<float> audio, CancellationToken cancellationToken = default)
    {
        using var lifetime = _owner.EnterLifetime();
        ThrowIfUnusable();
        if (_flushed)
            throw new InvalidOperationException("The stream has been flushed. Create a new stream for more audio.");

        var text = new StringBuilder();
        for (var offset = 0; offset < audio.Length; offset += MaxPushSamples)
        {
            CheckCancellation(cancellationToken);
            var slice = audio.Slice(offset, Math.Min(MaxPushSamples, audio.Length - offset)).ToArray();
            Decode(_processor.Process(slice), text, cancellationToken);
        }
        return text.ToString();
    }

    /// <summary>
    /// Processes buffered audio and returns the final text. The stream cannot be reused afterward.
    /// </summary>
    /// <param name="cancellationToken">Checked between decoding steps.</param>
    /// <exception cref="InvalidOperationException">The stream was canceled.</exception>
    public string Flush(CancellationToken cancellationToken = default)
    {
        using var lifetime = _owner.EnterLifetime();
        ThrowIfUnusable();
        if (_flushed)
            return string.Empty;

        CheckCancellation(cancellationToken);
        _flushed = true;
        var text = new StringBuilder();
        Decode(_processor.Flush(), text, cancellationToken);
        return text.ToString();
    }

    private void ThrowIfUnusable()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_canceled)
            throw new InvalidOperationException("The stream was canceled part way through its audio. Create a new stream.");
    }

    private void CheckCancellation(CancellationToken cancellationToken)
    {
        if (!cancellationToken.IsCancellationRequested)
            return;
        _canceled = true;
        cancellationToken.ThrowIfCancellationRequested();
    }

    private void Decode(NamedTensors? inputs, StringBuilder text, CancellationToken cancellationToken)
    {
        if (inputs is null)
            return;

        using (inputs)
        {
            _generator.SetInputs(inputs);
            while (!_generator.IsDone())
            {
                CheckCancellation(cancellationToken);
                _generator.GenerateNextToken();
                foreach (var token in _generator.GetNextTokens())
                {
                    var piece = _tokenizerStream.Decode(token);
                    var tag = LanguageTagRegex().Match(piece);
                    if (tag.Success)
                        DetectedLanguage = tag.Groups[1].Value;
                    else
                        text.Append(piece);
                }
            }
        }
    }

    /// <summary>
    /// Releases the generator, processor and tokenizer stream of this stream.
    /// </summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _generator.Dispose();
        _generatorParams.Dispose();
        _processor.Dispose();
        _tokenizerStream.Dispose();
        _owner.Release(this);
    }

    [GeneratedRegex(@"^\s*<([a-z]{2,3}-[A-Z]{2})>\s*$")]
    private static partial Regex LanguageTagRegex();
}