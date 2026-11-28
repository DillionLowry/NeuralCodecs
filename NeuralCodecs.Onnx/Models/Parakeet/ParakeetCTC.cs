using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Asr;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Buffers;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Models.Parakeet;

/// <summary>
/// Parakeet CTC automatic speech recognition model implementation. Supports FastConformer-CTC
/// architecture for speech-to-text conversion. This is an ASR model (speech-to-text), not a TTS model.
/// </summary>
/// <remarks>
/// Thread safety: an instance is not safe for concurrent use. It reuses inference sessions, scratch
/// buffers and I/O bindings between calls, so call it from one thread at a time, or create one
/// instance per thread.
/// </remarks>
public class ParakeetCTC : IAutomaticSpeechRecognition
{
    private readonly OnnxSessionManager _sessionManager;
    private InferenceSession? _session;
    private readonly ParakeetConfig _config;
    private readonly string _modelPath;
    private readonly ParakeetConfig.InferenceOptions _options;
    private readonly ParakeetCTCTokenizer? _tokenizer;
    private bool _disposed = false;

    private const string AudioInputName = "input_features";
    private const string AttentionMaskInputName = "attention_mask";
    private const string LogitsOutputName = "logits";

    public IModelConfig Config => _config;

    /// <inheritdoc/>
    public int SampleRate => _config.SampleRate;

    /// <summary>
    /// Initializes the Parakeet CTC model.
    /// </summary>
    /// <param name="modelPath">Path to the ONNX model file</param>
    /// <param name="config">Model configuration</param>
    /// <param name="options">Inference options</param>
    /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
    public ParakeetCTC(
        string modelPath,
        ParakeetConfig? config = null,
        ParakeetConfig.InferenceOptions? options = null,
        OnnxRuntimeOptions? runtimeOptions = null)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!File.Exists(modelPath))
            throw new LoadException($"Model file not found: {modelPath}", "ParakeetCTC", modelPath);

        _modelPath = modelPath;
        _config = config ?? ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B;
        _options = options ?? ParakeetConfig.InferenceOptions.Default;
        _options.AudioPreprocessing.Validate();

        _sessionManager = new OnnxSessionManager(runtimeOptions, new OnnxRuntimeOptions { Device = DeviceConfiguration.CUDA() });

        try
        {
            _session = _sessionManager.CreateSession(modelPath);
            _tokenizer = InitializeTokenizer(modelPath);
        }
        catch (Exception ex)
        {
            _session?.Dispose();
            _sessionManager.Dispose();
            throw new LoadException($"Failed to load Parakeet model: {ex.Message}", ex, "ParakeetCTC", modelPath);
        }
    }

    private ParakeetCTCTokenizer InitializeTokenizer(string modelPath)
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
    /// <param name="audioData">Audio samples (16kHz, mono)</param>
    /// <param name="sampleRate">Sample rate of the audio (must be 16000)</param>
    /// <returns>Transcribed text</returns>
    public string Transcribe(float[] audioData, int sampleRate = 16000)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return TranscribeDetailed(audioData, sampleRate).Text;
    }

    /// <inheritdoc/>
    public string Transcribe(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return TranscribeDetailed(audio.ToArray(), _config.SampleRate, cancellationToken).Text;
    }

    /// <summary>
    /// Transcribes speech and returns the text with the details that <see cref="ParakeetConfig.InferenceOptions"/>
    /// requests: word and token timestamps, confidence scores, the frame alignment and beam search alternatives.
    /// </summary>
    /// <param name="audioData">Audio samples (16kHz, mono)</param>
    /// <param name="sampleRate">Sample rate of the audio (must be 16000)</param>
    /// <param name="cancellationToken">Cancels the model run.</param>
    /// <returns>The detailed transcription.</returns>
    /// <exception cref="ArgumentException">
    /// The sample rate is wrong, or the audio is shorter than <see cref="ParakeetConfig.AudioPreprocessConfig.MinDuration"/>.
    /// </exception>
    public ParakeetTranscription TranscribeDetailed(float[] audioData, int sampleRate = 16000, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (audioData == null || audioData.Length == 0)
            return EmptyTranscription;

        if (sampleRate != _config.SampleRate)
            throw new ArgumentException($"Sample rate must be {_config.SampleRate}Hz, got {sampleRate}Hz", nameof(sampleRate));

        ValidateDuration(audioData.Length, sampleRate);

        var windows = SplitWindows(audioData, sampleRate);
        var parts = RunBatches([.. windows.Select(w => w.Samples)], sampleRate, cancellationToken);
        return ParakeetCtcDecoder.Merge(parts, windows.Select(w => w.Offset).ToList());
    }

    /// <summary>
    /// Transcribes speech from audio file to text (synchronous).
    /// </summary>
    /// <param name="audioFilePath">Path to the audio file</param>
    /// <returns>Transcribed text</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public string TranscribeFile(string audioFilePath)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return TranscribeFileDetailed(audioFilePath).Text;
    }

    /// <summary>
    /// Transcribes an audio file and returns the detailed result. See <see cref="TranscribeDetailed"/>.
    /// </summary>
    /// <param name="audioFilePath">
    /// Path to the audio file. It is downmixed and resampled to 16 kHz.
    /// </param>
    /// <param name="cancellationToken">Cancels the model run.</param>
    /// <returns>The detailed transcription.</returns>
    public ParakeetTranscription TranscribeFileDetailed(string audioFilePath, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return TranscribeDetailed(LoadAudioFile(audioFilePath), _config.SampleRate, cancellationToken);
    }

    /// <summary>
    /// Transcribes multiple audio files in batch (synchronous). Files are run through the model
    /// <see cref="ParakeetConfig.InferenceOptions.BatchSize"/> at a time, padded as <see
    /// cref="ParakeetConfig.AudioPreprocessConfig.PaddingSide"/> and <see
    /// cref="ParakeetConfig.AudioPreprocessConfig.PaddingValue"/> specify. Every file is attempted,
    /// even after one fails.
    /// </summary>
    /// <param name="audioFilePaths">Paths to audio files</param>
    /// <returns>Transcriptions in the order of <paramref name="audioFilePaths"/>.</returns>
    /// <exception cref="TranscriptionBatchException">
    /// One or more files failed. The exception holds the transcriptions that succeeded and the
    /// error for each file that failed.
    /// </exception>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public string[] TranscribeFiles(string[] audioFilePaths)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (audioFilePaths == null || audioFilePaths.Length == 0)
            return [];

        var detailed = TranscribeFilesCore(audioFilePaths, CancellationToken.None, out var failures);
        var results = detailed.Select(d => d?.Text).ToArray();

        if (failures.Count > 0)
            throw new TranscriptionBatchException(results, failures);

        return results!;
    }

    /// <summary>
    /// Transcribes multiple audio files in batch and returns the detailed results. See <see cref="TranscribeFiles"/>.
    /// </summary>
    /// <param name="audioFilePaths">Paths to audio files</param>
    /// <param name="cancellationToken">Cancels the remaining model runs.</param>
    /// <returns>Detailed transcriptions in the order of <paramref name="audioFilePaths"/>.</returns>
    /// <exception cref="TranscriptionBatchException">One or more files failed.</exception>
    public ParakeetTranscription[] TranscribeFilesDetailed(string[] audioFilePaths, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (audioFilePaths == null || audioFilePaths.Length == 0)
            return [];

        var detailed = TranscribeFilesCore(audioFilePaths, cancellationToken, out var failures);

        if (failures.Count > 0)
            throw new TranscriptionBatchException(detailed.Select(d => d?.Text).ToArray(), failures);

        return detailed!;
    }

    private static readonly ParakeetTranscription EmptyTranscription = new() { Text = string.Empty };

    private float[] LoadAudioFile(string audioFilePath)
    {
        if (string.IsNullOrEmpty(audioFilePath))
            throw new ArgumentNullException(nameof(audioFilePath));

        if (!File.Exists(audioFilePath))
            throw new FileNotFoundException($"Audio file not found: {audioFilePath}");

        return AudioFile.Load(audioFilePath, _config.SampleRate);
    }

    private void ValidateDuration(int samples, int sampleRate)
    {
        var minDuration = _options.AudioPreprocessing.MinDuration;
        var seconds = samples / (double)sampleRate;
        if (seconds < minDuration)
            throw new ArgumentException(
                $"Audio is {seconds:F2}s, shorter than AudioPreprocessing.MinDuration ({minDuration:F2}s).");
    }

    /// <summary>
    /// Splits audio longer than <see cref="ParakeetConfig.AudioPreprocessConfig.MaxDuration"/> into
    /// consecutive windows of that length. Audio within the limit, or with no limit, is one window.
    /// </summary>
    private List<(float[] Samples, double Offset)> SplitWindows(float[] audio, int sampleRate)
    {
        var maxDuration = _options.AudioPreprocessing.MaxDuration;
        if (maxDuration is not > 0f)
            return [(audio, 0.0)];

        var windowSamples = Math.Max(1, (int)(maxDuration.Value * sampleRate));
        if (audio.Length <= windowSamples)
            return [(audio, 0.0)];

        var windows = new List<(float[] Samples, double Offset)>();
        for (int start = 0; start < audio.Length; start += windowSamples)
        {
            var length = Math.Min(windowSamples, audio.Length - start);
            windows.Add((audio.AsSpan(start, length).ToArray(), start / (double)sampleRate));
        }
        return windows;
    }

    private ParakeetTranscription?[] TranscribeFilesCore(
        string[] audioFilePaths, CancellationToken cancellationToken, out List<TranscriptionFailure> failures)
    {
        failures = [];
        var sampleRate = _config.SampleRate;
        var results = new ParakeetTranscription?[audioFilePaths.Length];

        // Collect windows from every file so batches can combine them.
        var owners = new List<int>();
        var windowAudio = new List<float[]>();
        var windowOffsets = new List<double>();
        var errors = new Exception?[audioFilePaths.Length];
        var hasAudio = new bool[audioFilePaths.Length];

        for (int i = 0; i < audioFilePaths.Length; i++)
        {
            try
            {
                var audio = LoadAudioFile(audioFilePaths[i]);
                if (audio.Length == 0)
                {
                    results[i] = EmptyTranscription;
                    continue;
                }

                ValidateDuration(audio.Length, sampleRate);
                foreach (var (samples, offset) in SplitWindows(audio, sampleRate))
                {
                    owners.Add(i);
                    windowAudio.Add(samples);
                    windowOffsets.Add(offset);
                }
                hasAudio[i] = true;
            }
            catch (Exception ex)
            {
                errors[i] = ex;
            }
        }

        var windowResults = new ParakeetTranscription?[windowAudio.Count];
        var batchSize = Math.Max(1, _options.BatchSize);

        // Keep similar-length windows together to reduce padding within each batch.
        var order = Enumerable.Range(0, windowAudio.Count).OrderByDescending(w => windowAudio[w].Length).ToArray();
        for (int start = 0; start < order.Length; start += batchSize)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var members = order.AsSpan(start, Math.Min(batchSize, order.Length - start)).ToArray();
            var batch = members.Select(w => windowAudio[w]).ToList();
            try
            {
                var decoded = RunModel(batch, sampleRate, cancellationToken);
                for (int j = 0; j < members.Length; j++)
                    windowResults[members[j]] = decoded[j];
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception) when (members.Length > 1)
            {
                // Retry windows individually so failures identify their source files.
                foreach (var w in members)
                {
                    try
                    {
                        windowResults[w] = RunModel([windowAudio[w]], sampleRate, cancellationToken)[0];
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException)
                    {
                        errors[owners[w]] ??= ex;
                    }
                }
            }
            catch (Exception ex)
            {
                errors[owners[members[0]]] ??= ex;
            }
        }

        for (int i = 0; i < audioFilePaths.Length; i++)
        {
            if (errors[i] is { } error)
            {
                failures.Add(new TranscriptionFailure(i, audioFilePaths[i], error));
                continue;
            }
            if (!hasAudio[i])
                continue;

            var parts = new List<ParakeetTranscription>();
            var offsets = new List<double>();
            for (int w = 0; w < owners.Count; w++)
            {
                if (owners[w] != i)
                    continue;
                parts.Add(windowResults[w]!);
                offsets.Add(windowOffsets[w]);
            }
            results[i] = ParakeetCtcDecoder.Merge(parts, offsets);
        }

        return results;
    }

    /// <summary>
    /// Runs windows through the model <see cref="ParakeetConfig.InferenceOptions.BatchSize"/> at a time.
    /// </summary>
    private List<ParakeetTranscription> RunBatches(List<float[]> windows, int sampleRate, CancellationToken cancellationToken)
    {
        var batchSize = Math.Max(1, _options.BatchSize);
        var results = new List<ParakeetTranscription>(windows.Count);
        for (int start = 0; start < windows.Count; start += batchSize)
        {
            cancellationToken.ThrowIfCancellationRequested();
            results.AddRange(RunModel(windows.GetRange(start, Math.Min(batchSize, windows.Count - start)), sampleRate, cancellationToken));
        }
        return results;
    }

    /// <summary>
    /// Runs one batch of audio through the model and decodes each item. Mel features of different
    /// lengths are padded to the longest with <see
    /// cref="ParakeetConfig.AudioPreprocessConfig.PaddingValue"/>, and only the valid output frames
    /// of each item are decoded.
    /// </summary>
    /// <remarks>
    /// The attention mask is all ones. The Parakeet CTC ONNX export returns NaN logits for every
    /// frame of an item whose padded frames are masked out, so padded frames are attended to as
    /// ordinary feature frames instead.
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private List<ParakeetTranscription> RunModel(List<float[]> batch, int sampleRate, CancellationToken cancellationToken)
    {
        var preprocessing = _options.AudioPreprocessing;
        var padLeft = preprocessing.PaddingSide switch
        {
            "right" => false,
            "left" => true,
            _ => throw new ArgumentException(
                $"Unsupported AudioPreprocessing.PaddingSide '{preprocessing.PaddingSide}'. Use 'right' or 'left'.")
        };

        try
        {
            var mels = batch.Select(audio => AudioToMelSpectrogram(audio, sampleRate)).ToList();
            var lengths = mels.Select(m => m.Dimensions[1]).ToArray();
            var maxFrames = lengths.Max();
            var features = preprocessing.NumMelBins;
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
                itemInput.Fill(preprocessing.PaddingValue);
                mels[b].Buffer.Span.CopyTo(itemInput.Slice(first * features, length * features));
            }

            using var melValue = OrtValue.CreateTensorValueFromMemory(input, [batchCount, maxFrames, features]);
            using var maskValue = OrtValue.CreateTensorValueFromMemory(mask, [batchCount, maxFrames]);

            using var runOptions = new RunOptions();
            using var registration = cancellationToken.CanBeCanceled
                ? cancellationToken.Register(static state => ((RunOptions)state!).Terminate = true, runOptions)
                : default;

            if (!_session!.OutputNames.Contains(LogitsOutputName))
                throw new CodecException(
                    $"Model did not produce expected output '{LogitsOutputName}'",
                    "ParakeetCTC",
                    CodecOperation.Decoding);

            using var outputs = _session.Run(
                runOptions, [AudioInputName, AttentionMaskInputName], [melValue, maskValue], [LogitsOutputName]);

            var shape = outputs[0].GetTensorTypeAndShape().Shape;
            var outFrames = (int)shape[1];
            var vocabSize = (int)shape[2];
            var logits = outputs[0].GetTensorDataAsSpan<float>();

            var frameDuration = preprocessing.HopLength / (double)sampleRate * maxFrames / outFrames;

            var results = new List<ParakeetTranscription>(batchCount);
            for (int b = 0; b < batchCount; b++)
            {
                var valid = Math.Min(outFrames, SubsampledLength(lengths[b], maxFrames, outFrames));
                var first = padLeft ? outFrames - valid : 0;
                var itemLogits = logits.Slice((b * outFrames + first) * vocabSize, valid * vocabSize);
                results.Add(ParakeetCtcDecoder.Decode(
                    itemLogits, valid, vocabSize, _tokenizer!.BlankTokenId, _tokenizer, _options,
                    frameDuration, batch[b].Length / (double)sampleRate));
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
            throw new CodecException(
                $"Failed to transcribe audio: {ex.Message}",
                "ParakeetCTC",
                CodecOperation.Decoding,
                $"{batch.Sum(a => a.Length)} samples in {batch.Count} item(s)",
                ex);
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
    /// <param name="audioData">Audio samples (16kHz, mono)</param>
    /// <param name="sampleRate">Sample rate of the audio (must be 16000)</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Transcribed text</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Task<string> TranscribeAsync(
        float[] audioData,
        int sampleRate = 16000,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Task.Run(() => TranscribeDetailed(audioData, sampleRate, cancellationToken).Text, cancellationToken);
    }

    /// <inheritdoc/>
    public Task<string> TranscribeAsync(ReadOnlyMemory<float> audio, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Task.Run(() => TranscribeDetailed(audio.ToArray(), _config.SampleRate, cancellationToken).Text, cancellationToken);
    }

    /// <summary>
    /// Transcribes speech from audio file to text (asynchronous).
    /// </summary>
    /// <param name="audioFilePath">Path to the audio file</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Transcribed text</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Task<string> TranscribeFileAsync(
        string audioFilePath,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Task.Run(() => TranscribeFileDetailed(audioFilePath, cancellationToken).Text, cancellationToken);
    }

    /// <summary>
    /// Transcribes multiple audio files in batch on the thread pool. The files run one after
    /// another, as in <see cref="TranscribeFiles"/>, because the model is not safe for concurrent calls.
    /// </summary>
    /// <param name="audioFilePaths">Paths to audio files</param>
    /// <param name="cancellationToken">Cancels the batch before it starts.</param>
    /// <returns>Transcriptions in the order of <paramref name="audioFilePaths"/>.</returns>
    /// <exception cref="TranscriptionBatchException">One or more files failed.</exception>
    public Task<string[]> TranscribeFilesAsync(
        string[] audioFilePaths,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (audioFilePaths == null || audioFilePaths.Length == 0)
            return Task.FromResult(Array.Empty<string>());

        return Task.Run(() => TranscribeFiles(audioFilePaths), cancellationToken);
    }

    #endregion Transcription - Async API

    #region Audio Processing

    private Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float> AudioToMelSpectrogram(float[] audioData, int sampleRate)
    {
        var config = _options.AudioPreprocessing;

        var preemphasizedAudio = ApplyPreemphasisProper(audioData, config.Preemphasis);
        var window = CreateHannWindow(config.WinLength, config.FFTSize);

        var paddedLength = preemphasizedAudio.Length + config.FFTSize;
        var numFrames = (paddedLength - config.FFTSize) / config.HopLength + 1;
        numFrames = Math.Max(1, numFrames);

        var melFilters = GetMelFilterbank(config);
        var melSpec = new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>([1, numFrames, config.NumMelBins]);

        for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
        {
            var frame = ExtractFrameWithPadding(preemphasizedAudio, frameIdx * config.HopLength, config.FFTSize);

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

    private double[] ApplyPreemphasisProper(float[] audio, float preemphasis)
    {
        var filtered = new double[audio.Length];
        filtered[0] = audio[0];

        for (int j = audio.Length - 1; j >= 1; j--)
        {
            filtered[j] = audio[j] - preemphasis * audio[j - 1];
        }

        return filtered;
    }

    private double[] CreateHannWindow(int windowLength, int fftSize)
    {
        var window = new double[fftSize];
        int offset = (fftSize - windowLength) / 2;

        for (int i = 0; i < windowLength; i++)
        {
            window[offset + i] = 0.5 * (1 - Math.Cos(2 * Math.PI * i / windowLength));
        }

        return window;
    }

    private double[] ExtractFrameWithPadding(double[] audio, int startIdx, int frameSize)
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

    private static readonly ConcurrentDictionary<string, float[,]> _melFilterbankCache = new();

    private float[,] GetMelFilterbank(ParakeetConfig.AudioPreprocessConfig config)
    {
        string cacheKey = $"{config.NumMelBins}_{config.FFTSize}_{config.SampleRate}";

        return _melFilterbankCache.GetOrAdd(cacheKey, _ => CreateMelFilterbank(config));
    }

    private static float[,] CreateMelFilterbank(ParakeetConfig.AudioPreprocessConfig config)
    {
        int numFreqBins = config.FFTSize / 2 + 1;
        var filterbank = new float[config.NumMelBins, numFreqBins];

        double minMel = FreqToMel(0);
        double maxMel = FreqToMel(config.SampleRate / 2.0);

        var melPoints = new double[config.NumMelBins + 2];
        for (int i = 0; i < melPoints.Length; i++)
        {
            melPoints[i] = MelToFreq(minMel + i * (maxMel - minMel) / (config.NumMelBins + 1));
        }

        var binPoints = new int[melPoints.Length];
        for (int i = 0; i < binPoints.Length; i++)
        {
            binPoints[i] = (int)Math.Floor(melPoints[i] * config.FFTSize / config.SampleRate + 0.5);
        }

        for (int melIdx = 0; melIdx < config.NumMelBins; melIdx++)
        {
            int leftBin = binPoints[melIdx];
            int centerBin = binPoints[melIdx + 1];
            int rightBin = binPoints[melIdx + 2];

            for (int bin = leftBin; bin < centerBin; bin++)
            {
                if (bin < numFreqBins)
                {
                    filterbank[melIdx, bin] = (float)(bin - leftBin) / (centerBin - leftBin);
                }
            }

            for (int bin = centerBin; bin < rightBin; bin++)
            {
                if (bin < numFreqBins)
                {
                    filterbank[melIdx, bin] = (float)(rightBin - bin) / (rightBin - centerBin);
                }
            }

            if (melPoints[melIdx + 2] > melPoints[melIdx])
            {
                float norm = 2.0f / (float)(melPoints[melIdx + 2] - melPoints[melIdx]);
                for (int bin = 0; bin < numFreqBins; bin++)
                {
                    filterbank[melIdx, bin] *= norm;
                }
            }
        }

        return filterbank;
    }

    private static double FreqToMel(double freq)
    {
        return 1127.0 * Math.Log(1 + freq / 700.0);
    }

    private static double MelToFreq(double mel)
    {
        return 700.0 * (Math.Exp(mel / 1127.0) - 1);
    }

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
        ObjectDisposedException.ThrowIf(_disposed, this);
        IReadOnlyList<TensorInfo> inputs = [], outputs = [];
        if (_session is not null)
            (inputs, outputs) = ModelInfo.Describe(_session);

        return new ModelInfo
        {
            ModelName = "Parakeet CTC",
            ModelPath = _modelPath,
            Architecture = _config.Architecture,
            Version = _config.Version,
            SampleRate = _config.SampleRate,
            Metadata = new Dictionary<string, string>(_config.Metadata),
            Inputs = inputs,
            Outputs = outputs
        };
    }

    /// <summary>
    /// Validates input audio parameters.
    /// </summary>
    public static bool ValidateAudioInput(float[] audioData, int sampleRate, out string errorMessage)
    {
        errorMessage = string.Empty;

        if (audioData == null || audioData.Length == 0)
        {
            errorMessage = "Audio data is null or empty";
            return false;
        }

        if (sampleRate != 16000)
        {
            errorMessage = $"Sample rate must be 16000Hz, got {sampleRate}Hz";
            return false;
        }

        var durationSeconds = audioData.Length / (float)sampleRate;
        if (durationSeconds < 0.1f)
        {
            errorMessage = $"Audio too short: {durationSeconds:F2}s (minimum 0.1s)";
            return false;
        }

        if (durationSeconds > 30.0f)
        {
            errorMessage = $"Audio too long: {durationSeconds:F2}s (maximum 30s)";
            return false;
        }

        return true;
    }

    #endregion Utility Methods

    #region IDisposable

    /// <summary>
    /// Releases the managed resources when <paramref name="disposing"/> is true.
    /// </summary>
    /// <param name="disposing">True when called from <see cref="Dispose()"/>.</param>
    protected virtual void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            _tokenizer?.Dispose();
            _session?.Dispose();
            _sessionManager?.Dispose();
            _disposed = true;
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