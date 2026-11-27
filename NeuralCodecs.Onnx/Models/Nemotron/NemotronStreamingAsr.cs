using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Text;
using System.Text.RegularExpressions;
using GenAiModel = Microsoft.ML.OnnxRuntimeGenAI.Model;
using GenAiTokenizer = Microsoft.ML.OnnxRuntimeGenAI.Tokenizer;

namespace NeuralCodecs.Onnx.Models.Nemotron;

/// <summary>
/// Nemotron 3.5 multilingual streaming ASR, running the ONNX export through the ONNX Runtime GenAI
/// streaming processor. Audio must be mono 16 kHz float PCM.
/// </summary>
/// <remarks>
/// An instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public sealed partial class NemotronStreamingAsr : IDisposable
{
    /// <summary>
    /// Sample rate the model expects, in Hz.
    /// </summary>
    public const int SampleRate = 16000;

    private readonly GenAiModel _model;
    private readonly GenAiTokenizer _tokenizer;
    private readonly int? _languageIndex;
    private bool _disposed;

    /// <param name="modelDirectory">Directory containing genai_config.json.</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    /// <param name="languageIndex">Raw lang_id passed to the encoder. Null uses the runtime default.</param>
    public NemotronStreamingAsr(string modelDirectory, OnnxRuntimeOptions? runtimeOptions = null, int? languageIndex = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelDirectory);
        if (!File.Exists(Path.Combine(modelDirectory, "genai_config.json")))
            throw new FileNotFoundException($"genai_config.json was not found in {modelDirectory}.");
        if (languageIndex is < 0 or >= 128)
            throw new ArgumentOutOfRangeException(nameof(languageIndex), "The encoder accepts language indices 0 through 127.");

        _languageIndex = languageIndex;
        _model = GenAiModelLoader.Load(modelDirectory, runtimeOptions, DeviceConfiguration.CUDA());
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

    /// <summary>
    /// Starts an independent stream with its own encoder and decoder state.
    /// </summary>
    public NemotronAsrStream CreateStream()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new NemotronAsrStream(_model, _tokenizer, _languageIndex);
    }

    /// <summary>
    /// Transcribes a complete mono 16 kHz clip.
    /// </summary>
    public string Transcribe(ReadOnlySpan<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var stream = CreateStream();
        var text = new StringBuilder(stream.Push(audio));
        text.Append(stream.Flush());
        return WhitespaceRegex().Replace(text.ToString(), " ").Trim();
    }

    /// <summary>
    /// Reads, downmixes, and resamples an audio file with <see cref="AudioFile.Load"/>, then
    /// transcribes it.
    /// </summary>
    public string TranscribeFile(string audioFilePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!File.Exists(audioFilePath))
            throw new FileNotFoundException($"Audio file not found: {audioFilePath}");

        return Transcribe(AudioFile.Load(audioFilePath, SampleRate));
    }

    /// <summary>
    /// Releases the model and tokenizer.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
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

    private readonly TokenizerStream _tokenizerStream;
    private readonly StreamingProcessor _processor;
    private readonly GeneratorParams _generatorParams;
    private readonly Generator _generator;
    private bool _flushed;
    private bool _disposed;

    internal NemotronAsrStream(Microsoft.ML.OnnxRuntimeGenAI.Model model, Microsoft.ML.OnnxRuntimeGenAI.Tokenizer tokenizer, int? languageIndex)
    {
        _tokenizerStream = tokenizer.CreateStream();
        try
        {
            _processor = new StreamingProcessor(model);
            // The export's genai_config enables Silero VAD by default. On CUDA, GenAI (confirmed through
            // 0.20.0) crashes the process on the first chunk. SileroVadState wraps its host buffers with
            // the model's device memory info and reads the outputs as host memory. VAD works on CPU, but
            // it stays off on every device so a transcript does not depend on the execution provider.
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
    public string Push(ReadOnlySpan<float> audio)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_flushed)
            throw new InvalidOperationException("The stream has been flushed. Create a new stream for more audio.");

        var text = new StringBuilder();
        for (var offset = 0; offset < audio.Length; offset += MaxPushSamples)
        {
            var slice = audio.Slice(offset, Math.Min(MaxPushSamples, audio.Length - offset)).ToArray();
            Decode(_processor.Process(slice), text);
        }
        return text.ToString();
    }

    /// <summary>
    /// Processes buffered audio and returns the final text. The stream cannot be reused afterward.
    /// </summary>
    public string Flush()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_flushed)
            return string.Empty;

        _flushed = true;
        var text = new StringBuilder();
        Decode(_processor.Flush(), text);
        return text.ToString();
    }

    private void Decode(NamedTensors? inputs, StringBuilder text)
    {
        if (inputs is null)
            return;

        using (inputs)
        {
            _generator.SetInputs(inputs);
            while (!_generator.IsDone())
            {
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
        if (_disposed)
            return;
        _disposed = true;
        _generator.Dispose();
        _generatorParams.Dispose();
        _processor.Dispose();
        _tokenizerStream.Dispose();
    }

    [GeneratedRegex(@"^\s*<([a-z]{2,3}-[A-Z]{2})>\s*$")]
    private static partial Regex LanguageTagRegex();
}