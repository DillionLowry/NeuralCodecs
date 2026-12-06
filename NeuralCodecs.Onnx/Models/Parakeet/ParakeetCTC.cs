using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Asr;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Core.Audio;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Buffers;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Parakeet CTC automatic speech recognition model implementation. Supports FastConformer-CTC
/// architecture for speech-to-text conversion. This is an ASR model (speech-to-text), not a TTS model.
/// </summary>
/// <remarks>
/// Thread safety: an instance is safe for concurrent use. Calls share the inference session and
/// keep their own inputs, outputs and run options. <see cref="Dispose()"/> waits for running calls,
/// and calls that start afterwards throw <see cref="ObjectDisposedException"/>.
/// </remarks>
public class ParakeetCTC : IAutomaticSpeechRecognition
{
    private readonly OnnxSessionManager _sessionManager;
    private readonly InferenceSession? _session;
    private readonly ParakeetConfig _config;
    private readonly string _modelPath;
    private readonly ParakeetCTCTokenizer? _tokenizer;
    private readonly LifetimeGuard _lifetime = new(typeof(ParakeetCTC));

    // Set once the tokenizer's blank id has been checked against the model's class count. The
    // check runs at load when the export has a fixed class count, otherwise after the first run.
    private volatile bool _blankIdChecked;

    private const string AudioInputName = "input_features";
    private const string AttentionMaskInputName = "attention_mask";
    private const string LogitsOutputName = "logits";

    /// <summary>Settings of the loaded export.</summary>
    public ParakeetConfig Config => _config;

    /// <inheritdoc/>
    public int SampleRate => _config.SampleRate;

    /// <summary>
    /// Default transcription settings of this instance: the model defaults with the options given
    /// to the constructor on top. Unset values in the options passed to a transcription method are
    /// taken from here.
    /// </summary>
    public ParakeetTranscriptionOptions DefaultOptions { get; }

    /// <summary>
    /// Initializes the Parakeet CTC model.
    /// </summary>
    /// <param name="modelPath">Path to the ONNX model file</param>
    /// <param name="config">Settings of the export. Null uses <see cref="ParakeetConfig.Parakeet06B"/>.</param>
    /// <param name="defaultOptions">
    /// Transcription settings used when a call leaves them unset. Null keeps the model defaults.
    /// </param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults. Runs on CPU by default.</param>
    /// <exception cref="ConfigurationException">A setting of <paramref name="config"/> is out of range.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A setting of <paramref name="defaultOptions"/> is out of range.</exception>
    /// <exception cref="LoadException">The model or tokenizer cannot be loaded.</exception>
    public ParakeetCTC(
        string modelPath,
        ParakeetConfig? config = null,
        ParakeetTranscriptionOptions? defaultOptions = null,
        OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!File.Exists(modelPath))
            throw new LoadException($"Model file not found: {modelPath}", "ParakeetCTC", modelPath);

        _modelPath = modelPath;
        _config = config ?? ParakeetConfig.Parakeet06B;
        _config.Validate();
        DefaultOptions = (defaultOptions ?? new()).WithDefaults(ParakeetTranscriptionOptions.ModelDefaults);
        DefaultOptions.Validate();

        _sessionManager = new OnnxSessionManager(runtimeOptions);

        try
        {
            _session = _sessionManager.CreateSession(modelPath);
            _tokenizer = InitializeTokenizer(modelPath);
            if (_session.OutputMetadata.TryGetValue(LogitsOutputName, out var logitsMetadata)
                && logitsMetadata.Dimensions is [_, _, > 0 and var classes])
            {
                CheckBlankId(classes);
            }
        }
        catch (Exception ex)
        {
            _session?.Dispose();
            _sessionManager.Dispose();
            throw new LoadException($"Failed to load Parakeet model: {ex.Message}", ex, "ParakeetCTC", modelPath);
        }
    }

    /// <summary>
    /// Throws when the tokenizer's blank id is not one of the model's output classes.
    /// </summary>
    private void CheckBlankId(int classes)
    {
        if (_tokenizer!.BlankTokenId >= classes)
        {
            throw new CodecException(
                $"The tokenizer's blank id {_tokenizer.BlankTokenId} is outside the model's {classes} classes.",
                "ParakeetCTC",
                CodecOperation.Decoding);
        }
        _blankIdChecked = true;
    }

    private ParakeetTranscriptionOptions Resolve(ParakeetTranscriptionOptions? options)
    {
        if (options is null)
            return DefaultOptions;
        var merged = options.WithDefaults(DefaultOptions);
        merged.Validate();
        return merged;
    }

    private static ParakeetCTCTokenizer InitializeTokenizer(string modelPath)
    {
        // Hugging Face exports keep model.onnx in onnx/ and tokenizer.json in the parent folder.
        var modelDir = Path.GetDirectoryName(Path.GetFullPath(modelPath))!;
        var candidates = new List<string> { Path.Combine(modelDir, "tokenizer.json") };
        var parentDir = Path.GetDirectoryName(modelDir);
        if (parentDir != null)
            candidates.Add(Path.Combine(parentDir, "tokenizer.json"));

        var tokenizerPath = candidates.FirstOrDefault(File.Exists)
            ?? throw new LoadException(
                $"tokenizer.json not found. Searched: {string.Join(", ", candidates)}",
                "ParakeetCTC-Tokenizer",
                modelPath);

        return new ParakeetCTCTokenizer(tokenizerPath);
    }

    #region Transcription - Primary API

    /// <summary>
    /// Transcribes speech from audio data to text (synchronous).
    /// </summary>
    /// <param name="audioData">Mono samples. Other rates than 16 kHz are resampled.</param>
    /// <param name="sampleRate">Sample rate of <paramref name="audioData"/> in Hz.</param>
    /// <param name="options">Settings of this call. Null uses <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Cancels the model run.</param>
    /// <returns>Transcribed text</returns>
    public string Transcribe(float[] audioData, int sampleRate = 16000, ParakeetTranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        return TranscribeDetailed(audioData, sampleRate, options, cancellationToken).Text;
    }

    /// <inheritdoc/>
    public string Transcribe(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        return TranscribeDetailed(audio.ToArray(), _config.SampleRate, null, cancellationToken).Text;
    }

    /// <summary>
    /// Transcribes speech and returns the text with the details that <paramref name="options"/>
    /// requests: word and token timestamps, confidence scores, the frame alignment and beam search alternatives.
    /// </summary>
    /// <param name="audioData">
    /// Mono samples. Other rates than 16 kHz are resampled with <see cref="AudioResampler.Resample(float[], int, int)"/>.
    /// Empty audio gives an empty transcription.
    /// </param>
    /// <param name="sampleRate">Sample rate of <paramref name="audioData"/> in Hz.</param>
    /// <param name="options">Settings of this call. Null uses <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Cancels the model run.</param>
    /// <returns>The detailed transcription.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="audioData"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="sampleRate"/> or an option is out of range.</exception>
    /// <exception cref="ArgumentException">
    /// The audio is not empty and is shorter than <see cref="ParakeetTranscriptionOptions.MinDuration"/>.
    /// </exception>
    public Transcription TranscribeDetailed(float[] audioData, int sampleRate = 16000, ParakeetTranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();

        ArgumentNullException.ThrowIfNull(audioData);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        var merged = Resolve(options);
        if (audioData.Length == 0)
            return EmptyTranscription;

        ValidateDuration(audioData.Length, sampleRate, merged);
        audioData = AudioResampler.Resample(audioData, sampleRate, _config.SampleRate);

        var utterance = Prepare(audioData, merged, cancellationToken);
        var batchSize = OptionChecks.Required(merged.BatchSize);
        for (int start = 0; start < utterance.Windows.Count; start += batchSize)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var count = Math.Min(batchSize, utterance.Windows.Count - start);
            var logits = RunModel(
                [.. Enumerable.Range(start, count).Select(utterance.Input)], merged, cancellationToken);
            for (int j = 0; j < count; j++)
                utterance.Store(start + j, logits[j]);
        }
        return Decode(utterance, merged);
    }

    /// <summary>
    /// Transcribes speech from audio file to text (synchronous).
    /// </summary>
    /// <param name="audioFilePath">Path to the audio file</param>
    /// <param name="options">Settings of this call. Null uses <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Cancels the model run.</param>
    /// <returns>Transcribed text</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public string TranscribeFile(string audioFilePath, ParakeetTranscriptionOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        return TranscribeFileDetailed(audioFilePath, options, cancellationToken).Text;
    }

    /// <summary>
    /// Transcribes an audio file and returns the detailed result. See <see cref="TranscribeDetailed"/>.
    /// </summary>
    /// <param name="audioFilePath">
    /// Path to the audio file. It is downmixed and resampled to 16 kHz.
    /// </param>
    /// <param name="options">Settings of this call. Null uses <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Cancels the model run.</param>
    /// <returns>The detailed transcription.</returns>
    public Transcription TranscribeFileDetailed(string audioFilePath, ParakeetTranscriptionOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        return TranscribeDetailed(LoadAudioFile(audioFilePath), _config.SampleRate, options, cancellationToken);
    }

    /// <summary>
    /// Transcribes multiple audio files in batch (synchronous). Files are run through the model
    /// <see cref="ParakeetTranscriptionOptions.BatchSize"/> at a time, padded as <see
    /// cref="ParakeetTranscriptionOptions.PaddingSide"/> and <see
    /// cref="ParakeetTranscriptionOptions.PaddingValue"/> specify. Every file is attempted, even
    /// after one fails.
    /// </summary>
    /// <param name="audioFilePaths">Paths to audio files</param>
    /// <param name="options">Settings of this call. Null uses <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between files and model runs.</param>
    /// <returns>Transcriptions in the order of <paramref name="audioFilePaths"/>.</returns>
    /// <exception cref="TranscriptionBatchException">
    /// One or more files failed. The exception holds the transcriptions that succeeded and the
    /// error for each file that failed.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public string[] TranscribeFiles(string[] audioFilePaths, ParakeetTranscriptionOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var merged = Resolve(options);
        if (audioFilePaths == null || audioFilePaths.Length == 0)
            return [];

        var detailed = TranscribeFilesCore(audioFilePaths, merged, cancellationToken, out var failures);

        if (failures.Count > 0)
            throw new TranscriptionBatchException(detailed, failures);

        return [.. detailed.Select(d => d!.Text)];
    }

    /// <summary>
    /// Transcribes multiple audio files in batch and returns the detailed results. See <see cref="TranscribeFiles"/>.
    /// </summary>
    /// <param name="audioFilePaths">Paths to audio files</param>
    /// <param name="options">Settings of this call. Null uses <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Cancels the remaining model runs.</param>
    /// <returns>Detailed transcriptions in the order of <paramref name="audioFilePaths"/>.</returns>
    /// <exception cref="TranscriptionBatchException">One or more files failed.</exception>
    public Transcription[] TranscribeFilesDetailed(string[] audioFilePaths, ParakeetTranscriptionOptions? options = null, CancellationToken cancellationToken = default)
    {
        using var lifetime = _lifetime.Enter();
        var merged = Resolve(options);
        if (audioFilePaths == null || audioFilePaths.Length == 0)
            return [];

        var detailed = TranscribeFilesCore(audioFilePaths, merged, cancellationToken, out var failures);

        if (failures.Count > 0)
            throw new TranscriptionBatchException(detailed, failures);

        return detailed!;
    }

    private static readonly Transcription EmptyTranscription = new() { Text = string.Empty };

    private float[] LoadAudioFile(string audioFilePath)
    {
        if (string.IsNullOrEmpty(audioFilePath))
            throw new ArgumentNullException(nameof(audioFilePath));

        if (!File.Exists(audioFilePath))
            throw new FileNotFoundException($"Audio file not found: {audioFilePath}");

        return AudioFile.Load(audioFilePath, _config.SampleRate);
    }

    private static void ValidateDuration(int samples, int sampleRate, ParakeetTranscriptionOptions options)
    {
        var minDuration = OptionChecks.Required(options.MinDuration);
        var seconds = samples / (double)sampleRate;
        if (seconds < minDuration)
        {
            throw new ArgumentException(
                $"Audio is {seconds:F2}s, shorter than MinDuration ({minDuration:F2}s).");
        }
    }

    // Mel frames per encoder output frame: three stride-2 convolutions.
    private const int SubsamplingFactor = 8;

    /// <summary>
    /// A part of an utterance's mel frames that is encoded in one pass. <see cref="KeepFrom"/> and
    /// <see cref="KeepTo"/> bound the encoder output frames of the window that are decoded.
    /// </summary>
    internal readonly record struct Window(int Start, int Length, int KeepFrom, int KeepTo);

    /// <summary>
    /// Splits mel frames into windows of <paramref name="windowFrames"/> encoder output frames that
    /// share <paramref name="overlapFrames"/> of context on each side. The kept ranges follow one
    /// another without gaps. Zero <paramref name="windowFrames"/>, or audio that fits, gives one
    /// window.
    /// </summary>
    internal static List<Window> PlanWindows(int melFrames, int windowFrames, int overlapFrames)
    {
        var total = (melFrames + SubsamplingFactor - 1) / SubsamplingFactor;
        if (windowFrames <= 0 || total <= windowFrames)
            return [new Window(0, melFrames, 0, int.MaxValue)];

        overlapFrames = Math.Clamp(overlapFrames, 0, (windowFrames - 1) / 2);
        var step = windowFrames - 2 * overlapFrames;
        var windows = new List<Window>();
        for (int offset = 0; ; offset += step)
        {
            // Windows start on a whole output frame, so their outputs line up.
            var start = offset * SubsamplingFactor;
            var length = Math.Min(windowFrames * SubsamplingFactor, melFrames - start);
            var last = start + length >= melFrames;
            windows.Add(new Window(
                start,
                length,
                offset == 0 ? 0 : overlapFrames,
                last ? int.MaxValue : windowFrames - overlapFrames));
            if (last)
                return windows;
        }
    }

    private List<Window> PlanWindows(int melFrames, ParakeetTranscriptionOptions options)
    {
        if (options.MaxDuration is not { } maxDuration || maxDuration <= 0f)
            return PlanWindows(melFrames, 0, 0);

        var overlap = options.OverlapDuration ?? Math.Min(5f, maxDuration / 6f);
        var framesPerSecond = _config.SampleRate / (double)(_config.HopLength * SubsamplingFactor);
        return PlanWindows(
            melFrames,
            Math.Max(1, (int)(maxDuration * framesPerSecond)),
            (int)Math.Round(overlap * framesPerSecond));
    }

    /// <summary>
    /// The features of one audio and the encoder logits of its windows as they arrive.
    /// </summary>
    private sealed class Utterance(ReadOnlyMemory<float> features, int melFrames, double duration, List<Window> windows, int melBins)
    {
        private readonly float[][] _kept = new float[windows.Count][];

        public int MelFrames { get; } = melFrames;
        public double Duration { get; } = duration;
        public List<Window> Windows { get; } = windows;
        public int VocabSize { get; private set; }
        public int Remaining { get; private set; } = windows.Count;

        public ReadOnlyMemory<float> Input(int window) =>
            features.Slice(Windows[window].Start * melBins, Windows[window].Length * melBins);

        public void Store(int window, EncoderOutput output)
        {
            var (_, _, keepFrom, keepTo) = Windows[window];
            var vocabSize = output.VocabSize;
            var frames = output.Logits.Length / vocabSize;
            var from = Math.Min(keepFrom, frames);
            var to = Math.Min(keepTo, frames);
            _kept[window] = from == 0 && to == frames
                ? output.Logits
                : output.Logits.AsSpan(from * vocabSize, (to - from) * vocabSize).ToArray();
            VocabSize = vocabSize;
            Remaining--;
        }

        /// <summary>
        /// The kept logits of every window in order. Releases the stored windows.
        /// </summary>
        public float[] TakeLogits()
        {
            var logits = _kept.Length == 1 ? _kept[0] : [.. _kept.SelectMany(k => k)];
            Array.Clear(_kept);
            return logits;
        }
    }

    // Logits of one window's valid frames, [frames, VocabSize] row-major.
    private readonly record struct EncoderOutput(float[] Logits, int VocabSize);

    private Utterance Prepare(float[] audio, ParakeetTranscriptionOptions options, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            var mel = AudioToMelSpectrogram(audio, _config);
            var frames = mel.Dimensions[1];
            return new Utterance(
                mel.Buffer, frames, audio.Length / (double)_config.SampleRate, PlanWindows(frames, options), _config.NumMelBins);
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
        {
            throw TranscriptionFailed(ex, $"{audio.Length} samples");
        }
    }

    private Transcription Decode(Utterance utterance, ParakeetTranscriptionOptions options)
    {
        try
        {
            var vocabSize = utterance.VocabSize;
            var logits = utterance.TakeLogits();
            var frames = logits.Length / vocabSize;
            var frameDuration = _config.HopLength / (double)_config.SampleRate * utterance.MelFrames / frames;
            return ParakeetCtcDecoder.Decode(
                logits, frames, vocabSize, _tokenizer!.BlankTokenId, _tokenizer, options, frameDuration, utterance.Duration);
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
        {
            throw TranscriptionFailed(ex, $"{utterance.Duration:F1} s of audio");
        }
    }

    private static CodecException TranscriptionFailed(Exception ex, string input) => new(
        $"Failed to transcribe audio: {ex.Message}", "ParakeetCTC", CodecOperation.Decoding, input, ex);

    private Transcription?[] TranscribeFilesCore(
        string[] audioFilePaths, ParakeetTranscriptionOptions options, CancellationToken cancellationToken, out List<TranscriptionFailure> failures)
    {
        failures = [];
        var results = new Transcription?[audioFilePaths.Length];
        var errors = new Exception?[audioFilePaths.Length];
        var utterances = new Utterance?[audioFilePaths.Length];

        // Collect windows from every file so batches can combine them.
        var jobs = new List<(int File, int Window)>();
        for (int i = 0; i < audioFilePaths.Length; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            try
            {
                var audio = LoadAudioFile(audioFilePaths[i]);
                if (audio.Length == 0)
                {
                    results[i] = EmptyTranscription;
                    continue;
                }

                ValidateDuration(audio.Length, _config.SampleRate, options);
                var utterance = utterances[i] = Prepare(audio, options, cancellationToken);
                for (int w = 0; w < utterance.Windows.Count; w++)
                    jobs.Add((i, w));
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                errors[i] = ex;
            }
        }

        // Keeps a window's logits, and decodes the file once all of its windows have run.
        void Complete((int File, int Window) job, EncoderOutput output)
        {
            var utterance = utterances[job.File]!;
            utterance.Store(job.Window, output);
            if (utterance.Remaining > 0 || errors[job.File] is not null)
                return;

            try
            {
                results[job.File] = Decode(utterance, options);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                errors[job.File] = ex;
            }
        }

        // Keep similar-length windows together to reduce padding within each batch.
        var order = jobs.OrderByDescending(j => utterances[j.File]!.Windows[j.Window].Length).ToArray();
        var batchSize = OptionChecks.Required(options.BatchSize);
        for (int start = 0; start < order.Length; start += batchSize)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var members = order.AsSpan(start, Math.Min(batchSize, order.Length - start)).ToArray();
            try
            {
                var outputs = RunModel(
                    [.. members.Select(j => utterances[j.File]!.Input(j.Window))], options, cancellationToken);
                for (int j = 0; j < members.Length; j++)
                    Complete(members[j], outputs[j]);
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception) when (members.Length > 1)
            {
                // Retry windows individually so failures identify their source files.
                foreach (var job in members)
                {
                    try
                    {
                        Complete(job, RunModel([utterances[job.File]!.Input(job.Window)], options, cancellationToken)[0]);
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException)
                    {
                        errors[job.File] ??= ex;
                    }
                }
            }
            catch (Exception ex)
            {
                errors[members[0].File] ??= ex;
            }
        }

        for (int i = 0; i < audioFilePaths.Length; i++)
        {
            if (errors[i] is { } error)
                failures.Add(new TranscriptionFailure(i, audioFilePaths[i], error));
        }

        return results;
    }

    /// <summary>
    /// Runs one batch of mel features through the encoder and returns the logits of each item's
    /// valid frames. Items of different lengths are padded to the longest with <see
    /// cref="ParakeetTranscriptionOptions.PaddingValue"/>.
    /// </summary>
    /// <remarks>
    /// The attention mask is all ones. The Parakeet CTC ONNX export returns NaN logits for every
    /// frame of an item whose padded frames are masked out, so padded frames are attended to as
    /// ordinary feature frames instead.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private List<EncoderOutput> RunModel(List<ReadOnlyMemory<float>> batch, ParakeetTranscriptionOptions options, CancellationToken cancellationToken)
    {
        var padLeft = options.PaddingSide == PaddingSide.Left;
        var paddingValue = OptionChecks.Required(options.PaddingValue);

        try
        {
            var features = _config.NumMelBins;
            var lengths = batch.Select(m => m.Length / features).ToArray();
            var maxFrames = lengths.Max();
            var batchCount = batch.Count;

            var input = new float[batchCount * maxFrames * features];
            var mask = new long[batchCount * maxFrames];
            mask.AsSpan().Fill(1L);
            for (int b = 0; b < batchCount; b++)
            {
                var length = lengths[b];
                var pad = maxFrames - length;
                var first = padLeft ? pad : 0;
                var itemInput = input.AsSpan(b * maxFrames * features, maxFrames * features);
                itemInput.Fill(paddingValue);
                batch[b].Span.CopyTo(itemInput.Slice(first * features, length * features));
            }

            using var melValue = OrtValue.CreateTensorValueFromMemory(input, [batchCount, maxFrames, features]);
            using var maskValue = OrtValue.CreateTensorValueFromMemory(mask, [batchCount, maxFrames]);

            using var runOptions = new RunOptions();
            using var registration = cancellationToken.CanBeCanceled
                ? cancellationToken.Register(static state => ((RunOptions)state!).Terminate = true, runOptions)
                : default;

            if (!_session!.OutputNames.Contains(LogitsOutputName))
            {
                throw new CodecException(
                    $"Model did not produce expected output '{LogitsOutputName}'",
                    "ParakeetCTC",
                    CodecOperation.Decoding);
            }

            using var outputs = _session.Run(
                runOptions, [AudioInputName, AttentionMaskInputName], [melValue, maskValue], [LogitsOutputName]);

            var shape = outputs[0].GetTensorTypeAndShape().Shape;
            var outFrames = (int)shape[1];
            var vocabSize = (int)shape[2];
            if (!_blankIdChecked)
                CheckBlankId(vocabSize);

            var logits = outputs[0].GetTensorDataAsSpan<float>();

            var results = new List<EncoderOutput>(batchCount);
            for (int b = 0; b < batchCount; b++)
            {
                var valid = Math.Min(outFrames, SubsampledLength(lengths[b], maxFrames, outFrames));
                var first = padLeft ? outFrames - valid : 0;
                results.Add(new EncoderOutput(
                    logits.Slice((b * outFrames + first) * vocabSize, valid * vocabSize).ToArray(), vocabSize));
            }
            return results;
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex) when (cancellationToken.IsCancellationRequested)
        {
            // RunOptions.Terminate makes ORT throw an OrtException
            throw new OperationCanceledException("Transcription was cancelled.", ex, cancellationToken);
        }
        catch (Exception ex) when (ex is not CodecException and not ArgumentException)
        {
            throw TranscriptionFailed(ex, $"{batch.Sum(m => m.Length)} features in {batch.Count} item(s)");
        }
    }

    /// <summary>
    /// Number of encoder output frames for an item with <paramref name="melFrames"/> valid mel
    /// frames. The FastConformer front end halves the length three times (stride-2 convolutions
    /// with padding), which is checked against the padded batch.
    /// </summary>
    internal static int SubsampledLength(int melFrames, int maxMelFrames, int outFrames)
    {
        static int Halve3(int length)
        {
            for (int i = 0; i < 3; i++)
                length = (length + 1) / 2;
            return length;
        }

        if (Halve3(maxMelFrames) == outFrames)
            return Halve3(melFrames);

        return Math.Max(1, (int)Math.Round(melFrames * (double)outFrames / maxMelFrames));
    }

    #endregion Transcription - Primary API

    #region Transcription - Async API

    /// <summary>
    /// Transcribes speech from audio data to text (asynchronous).
    /// </summary>
    /// <param name="audioData">Mono samples. Other rates than 16 kHz are resampled.</param>
    /// <param name="sampleRate">Sample rate of <paramref name="audioData"/> in Hz.</param>
    /// <param name="options">Settings of this call. Null uses <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Transcribed text</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Task<string> TranscribeAsync(
        float[] audioData,
        int sampleRate = 16000,
        ParakeetTranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        var merged = Resolve(options);
        return Task.Run(() => TranscribeDetailed(audioData, sampleRate, merged, cancellationToken).Text, cancellationToken);
    }

    /// <inheritdoc/>
    public Task<string> TranscribeAsync(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        return Task.Run(() => TranscribeDetailed(audio.ToArray(), _config.SampleRate, null, cancellationToken).Text, cancellationToken);
    }

    /// <summary>
    /// Transcribes speech from audio file to text (asynchronous).
    /// </summary>
    /// <param name="audioFilePath">Path to the audio file</param>
    /// <param name="options">Settings of this call. Null uses <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Transcribed text</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Task<string> TranscribeFileAsync(
        string audioFilePath,
        ParakeetTranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        var merged = Resolve(options);
        return Task.Run(() => TranscribeFileDetailed(audioFilePath, merged, cancellationToken).Text, cancellationToken);
    }

    /// <summary>
    /// Transcribes multiple audio files in batch on the thread pool. The files run one after
    /// another, as in <see cref="TranscribeFiles"/>.
    /// </summary>
    /// <param name="audioFilePaths">Paths to audio files</param>
    /// <param name="options">Settings of this call. Null uses <see cref="DefaultOptions"/>.</param>
    /// <param name="cancellationToken">Checked between files and model runs.</param>
    /// <returns>Transcriptions in the order of <paramref name="audioFilePaths"/>.</returns>
    /// <exception cref="TranscriptionBatchException">One or more files failed.</exception>
    public Task<string[]> TranscribeFilesAsync(
        string[] audioFilePaths,
        ParakeetTranscriptionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        _lifetime.ThrowIfDisposed();
        var merged = Resolve(options);
        if (audioFilePaths == null || audioFilePaths.Length == 0)
            return Task.FromResult(Array.Empty<string>());

        return Task.Run(() => TranscribeFiles(audioFilePaths, merged, cancellationToken), cancellationToken);
    }

    #endregion Transcription - Async API

    #region Audio Processing

    /// <summary>
    /// Log mel features of shape [1, frames, mel bins], computed as Hugging Face's
    /// <c>ParakeetFeatureExtractor</c> does: preemphasis, a centered STFT with a symmetric Hann
    /// window, Slaney mel filters, log, and per-bin normalization over the utterance.
    /// </summary>
    /// <remarks>
    /// There is one frame per whole hop of audio. The extractor also emits a last frame that its
    /// attention mask excludes. This export returns NaN for a whole item when the mask removes an
    /// output frame, so that frame is left out instead.
    /// </remarks>
    internal static Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float> AudioToMelSpectrogram(
        float[] audioData, ParakeetConfig config)
    {
        var preemphasizedAudio = ApplyPreemphasis(audioData, config.Preemphasis);
        var window = CreateHannWindow(config.WinLength, config.FftSize);
        var numFrames = Math.Max(1, audioData.Length / config.HopLength);

        var melFilters = GetMelFilterbank(config);
        var melSpec = new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>([1, numFrames, config.NumMelBins]);

        for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
        {
            var frame = ExtractFrameWithPadding(preemphasizedAudio, frameIdx * config.HopLength, config.FftSize);

            for (int i = 0; i < frame.Length; i++)
            {
                frame[i] *= window[i];
            }

            var powerSpectrum = global::NeuralCodecs.Onnx.Audio.PowerSpectrum.Compute(frame);

            for (int melIdx = 0; melIdx < config.NumMelBins; melIdx++)
            {
                float melEnergy = 0f;
                for (int freqIdx = 0; freqIdx < powerSpectrum.Length; freqIdx++)
                {
                    melEnergy += powerSpectrum[freqIdx] * melFilters[melIdx, freqIdx];
                }

                melSpec[0, frameIdx, melIdx] = (float)Math.Log(melEnergy + Math.Pow(2, -24));
            }
        }

        NormalizeMelSpectrogramInPlace(melSpec, numFrames, config.NumMelBins);

        return melSpec;
    }

    private static double[] ApplyPreemphasis(float[] audio, float preemphasis)
    {
        var filtered = new double[audio.Length];
        filtered[0] = audio[0];

        for (int j = audio.Length - 1; j >= 1; j--)
        {
            filtered[j] = audio[j] - preemphasis * audio[j - 1];
        }

        return filtered;
    }

    // Symmetric (periodic=False) Hann window, centered in the FFT frame.
    private static double[] CreateHannWindow(int windowLength, int fftSize)
    {
        var window = new double[fftSize];
        int offset = (fftSize - windowLength) / 2;

        for (int i = 0; i < windowLength; i++)
        {
            window[offset + i] = windowLength == 1 ? 1.0 : 0.5 * (1 - Math.Cos(2 * Math.PI * i / (windowLength - 1)));
        }

        return window;
    }

    private static double[] ExtractFrameWithPadding(double[] audio, int startIdx, int frameSize)
    {
        var frame = new double[frameSize];
        int audioStart = startIdx - frameSize / 2;

        for (int i = 0; i < frameSize; i++)
        {
            int audioIdx = audioStart + i;
            if (audioIdx >= 0 && audioIdx < audio.Length)
            {
                frame[i] = audio[audioIdx];
            }
        }

        return frame;
    }

    private static readonly ConcurrentDictionary<(int, int, int), float[,]> _melFilterbankCache = new();

    private static float[,] GetMelFilterbank(ParakeetConfig config) =>
        _melFilterbankCache.GetOrAdd(
            (config.NumMelBins, config.FftSize, config.SampleRate),
            static key => CreateMelFilterbank(key.Item1, key.Item2, key.Item3));

    /// <summary>
    /// Triangular filters on the Slaney mel scale from 0 Hz to Nyquist with Slaney area
    /// normalization, as <c>librosa.filters.mel</c> builds them.
    /// </summary>
    internal static float[,] CreateMelFilterbank(int melBins, int fftSize, int sampleRate)
    {
        int numFreqBins = fftSize / 2 + 1;
        var filterbank = new float[melBins, numFreqBins];

        double maxMel = HzToMel(sampleRate / 2.0);
        var points = new double[melBins + 2];
        for (int i = 0; i < points.Length; i++)
        {
            points[i] = MelToHz(i * maxMel / (melBins + 1));
        }

        for (int mel = 0; mel < melBins; mel++)
        {
            double lower = points[mel], center = points[mel + 1], upper = points[mel + 2];
            double norm = 2.0 / (upper - lower);
            for (int bin = 0; bin < numFreqBins; bin++)
            {
                double frequency = bin * (double)sampleRate / fftSize;
                double weight = Math.Min(
                    (frequency - lower) / (center - lower),
                    (upper - frequency) / (upper - center));
                filterbank[mel, bin] = (float)(Math.Max(0.0, weight) * norm);
            }
        }

        return filterbank;
    }

    // The Slaney scale is linear up to 1 kHz and logarithmic above it.
    private const double MelLinearStep = 200.0 / 3.0;
    private const double MelBreakHz = 1000.0;
    private const double MelBreak = MelBreakHz / MelLinearStep;
    private static readonly double MelLogStep = Math.Log(6.4) / 27.0;

    private static double HzToMel(double frequency) =>
        frequency < MelBreakHz
            ? frequency / MelLinearStep
            : MelBreak + Math.Log(frequency / MelBreakHz) / MelLogStep;

    private static double MelToHz(double mel) =>
        mel < MelBreak
            ? mel * MelLinearStep
            : MelBreakHz * Math.Exp(MelLogStep * (mel - MelBreak));

    private static void NormalizeMelSpectrogramInPlace(Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> melSpec, int numFrames, int numFeatures)
    {
        const double EPSILON = 1e-5;

        for (int melIdx = 0; melIdx < numFeatures; melIdx++)
        {
            double sum = 0;
            for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
            {
                sum += melSpec[0, frameIdx, melIdx];
            }
            double mean = sum / numFrames;

            double sumSq = 0;
            for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
            {
                double diff = melSpec[0, frameIdx, melIdx] - mean;
                sumSq += diff * diff;
            }
            double variance = sumSq / Math.Max(numFrames - 1, 1);
            double std = Math.Sqrt(variance) + EPSILON;

            double invStd = 1.0 / std;
            for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
            {
                melSpec[0, frameIdx, melIdx] = (float)((melSpec[0, frameIdx, melIdx] - mean) * invStd);
            }
        }
    }

    #endregion Audio Processing

    #region Utility Methods

    /// <summary>
    /// Gets information about the loaded model.
    /// </summary>
    /// <returns>
    /// The model file, architecture, sample rate, configuration metadata, and graph inputs and
    /// outputs. <see cref="ModelInfo.ToString"/> formats it for display.
    /// </returns>
    public ModelInfo GetModelInfo()
    {
        using var lifetime = _lifetime.Enter();
        IReadOnlyList<TensorInfo> inputs = [], outputs = [];
        if (_session is not null)
            (inputs, outputs) = ModelInfo.Describe(_session);

        return new ModelInfo
        {
            ModelName = "Parakeet CTC",
            ModelPath = _modelPath,
            Architecture = "FastConformer-CTC",
            SampleRate = _config.SampleRate,
            HopLength = _config.HopLength,
            Metadata = new Dictionary<string, string>(_config.Metadata),
            Inputs = inputs,
            Outputs = outputs
        };
    }

    /// <summary>
    /// Checks whether <see cref="TranscribeDetailed"/> accepts the audio: the sample rate must be
    /// positive, and audio that is not empty must be at least <see
    /// cref="ParakeetTranscriptionOptions.MinDuration"/> of <see cref="DefaultOptions"/> long. Other
    /// rates are resampled, and long audio is windowed, so there is no upper limit.
    /// </summary>
    /// <param name="audioData">Mono samples.</param>
    /// <param name="sampleRate">Sample rate of <paramref name="audioData"/> in Hz.</param>
    /// <param name="errorMessage">Why the audio is rejected, or empty.</param>
    public bool ValidateAudioInput(float[] audioData, int sampleRate, out string errorMessage)
    {
        using var lifetime = _lifetime.Enter();
        errorMessage = CheckAudioInput(
            audioData, sampleRate, OptionChecks.Required(DefaultOptions.MinDuration)) ?? string.Empty;
        return errorMessage.Length == 0;
    }

    internal static string? CheckAudioInput(float[]? audioData, int sampleRate, float minDuration)
    {
        if (audioData == null)
            return "Audio data is null";

        if (sampleRate <= 0)
            return $"Sample rate must be positive, got {sampleRate}Hz";

        // Empty audio transcribes to empty text.
        var seconds = audioData.Length / (double)sampleRate;
        return audioData.Length > 0 && seconds < minDuration
            ? $"Audio too short: {seconds:F2}s (minimum {minDuration:F2}s)"
            : null;
    }

    #endregion Utility Methods

    #region IDisposable

    /// <summary>
    /// Releases the managed resources when <paramref name="disposing"/> is true.
    /// </summary>
    /// <param name="disposing">True when called from <see cref="Dispose()"/>.</param>
    protected virtual void Dispose(bool disposing)
    {
        if (disposing && _lifetime.TryDispose())
        {
            _tokenizer?.Dispose();
            _session?.Dispose();
            _sessionManager?.Dispose();
        }
    }

    /// <summary>
    /// Releases the session and the tokenizer.
    /// </summary>
    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion IDisposable
}