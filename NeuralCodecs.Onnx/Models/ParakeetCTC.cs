using Microsoft.ML.OnnxRuntime;
using NAudio.Wave;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Parakeet;
using NeuralCodecs.Onnx.Utils;
using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Parakeet CTC automatic speech recognition model implementation.
/// Supports FastConformer-CTC architecture for speech-to-text conversion.
/// This is an ASR model (speech-to-text), not a TTS model.
/// </summary>
public class ParakeetCTC : INeuralCodec
{
    private readonly OnnxSessionManager _sessionManager;
    private InferenceSession? _session;
    private readonly ParakeetConfig _config;
    private readonly ParakeetConfig.InferenceOptions _options;
    private readonly ParakeetCTCTokenizer? _tokenizer;
    private bool _disposed = false;

    private const string AudioInputName = "input_features";
    private const string AttentionMaskInputName = "attention_mask";
    private const string LogitsOutputName = "logits";

    // Token IDs based on actual tokenizer config
    private const int UnkTokenId = 0;      // <unk> token
    private const int PadTokenId = 1024;   // <pad> token (also CTC blank)
    private const int VocabSize = 1025;    // Total vocabulary size

    /// <summary>
    /// Initializes the Parakeet CTC model.
    /// </summary>
    /// <param name="modelPath">Path to the ONNX model file</param>
    /// <param name="config">Model configuration</param>
    /// <param name="options">Inference options</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    /// <param name="gpuDeviceId">CUDA device ordinal, when GPU is used</param>
    public ParakeetCTC(
        string modelPath,
        ParakeetConfig? config = null,
        ParakeetConfig.InferenceOptions? options = null,
        bool useGpu = true,
        int gpuDeviceId = 0)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!File.Exists(modelPath))
            throw new LoadException($"Model file not found: {modelPath}", "ParakeetCTC", modelPath);

        _config = config ?? ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B;
        _options = options ?? ParakeetConfig.InferenceOptions.Default;

        var device = useGpu && _options.UseGpu ? DeviceConfiguration.CUDA(gpuDeviceId) : DeviceConfiguration.CPU;

        _sessionManager = new OnnxSessionManager(new OnnxSessionManager.OnnxSessionOptions
        {
            Device = device,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            EnableMemoryPattern = true,
            IntraOpNumThreads = _options.NumThreads > 0 ? _options.NumThreads : 0
        });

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
        => Transcribe(audioData, sampleRate, CancellationToken.None);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private string Transcribe(float[] audioData, int sampleRate, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (audioData == null || audioData.Length == 0)
            return string.Empty;

        if (sampleRate != _config.SampleRate)
        {
            throw new ArgumentException($"Sample rate must be {_config.SampleRate}Hz, got {sampleRate}Hz");
        }

        try
        {
            var melSpectrogram = AudioToMelSpectrogram(audioData, sampleRate);
            var timeSteps = melSpectrogram.Dimensions[1];

            var attentionMask = new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<long>(new[] { 1, timeSteps });
            for (int i = 0; i < timeSteps; i++)
            {
                attentionMask[0, i] = 1;
            }

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(AudioInputName, melSpectrogram),
                NamedOnnxValue.CreateFromTensor(AttentionMaskInputName, attentionMask)
            };

            using var runOptions = new RunOptions();
            using var registration = cancellationToken.CanBeCanceled
                ? cancellationToken.Register(static state => ((RunOptions)state!).Terminate = true, runOptions)
                : default;

            using var outputs = _session!.Run(inputs, _session.OutputNames, runOptions);

            var logitsValue = outputs.FirstOrDefault(o => o.Name == LogitsOutputName)
                ?? throw new CodecException(
                    $"Model did not produce expected output '{LogitsOutputName}'",
                    "ParakeetCTC",
                    CodecOperation.Decoding);

            var logits = logitsValue.AsTensor<float>();

            return DecodeCTC(logits);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex) when (ex is not CodecException)
        {
            throw new CodecException(
                $"Failed to transcribe audio: {ex.Message}",
                "ParakeetCTC",
                CodecOperation.Decoding,
                $"{audioData.Length} samples",
                ex
            );
        }
    }

    /// <summary>
    /// Transcribes speech from audio file to text (synchronous).
    /// </summary>
    /// <param name="audioFilePath">Path to the audio file</param>
    /// <returns>Transcribed text</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public string TranscribeFile(string audioFilePath)
    {
        if (string.IsNullOrEmpty(audioFilePath))
            throw new ArgumentNullException(nameof(audioFilePath));

        if (!File.Exists(audioFilePath))
            throw new FileNotFoundException($"Audio file not found: {audioFilePath}");

        using var audioFileReader = new AudioFileReader(audioFilePath);

        ISampleProvider sourceProvider;
        MediaFoundationResampler? resampler = null;

        if (audioFileReader.WaveFormat.SampleRate != _config.SampleRate || audioFileReader.WaveFormat.Channels != 1)
        {
            resampler = new MediaFoundationResampler(audioFileReader, new WaveFormat(_config.SampleRate, 1));
            sourceProvider = resampler.ToSampleProvider();
        }
        else
        {
            sourceProvider = audioFileReader.ToSampleProvider();
        }

        var audioSamples = new List<float>();
        var buffer = new float[4096];
        int samplesRead;
        while ((samplesRead = sourceProvider.Read(buffer.AsSpan())) > 0)
        {
            audioSamples.AddRange(buffer.Take(samplesRead));
        }

        resampler?.Dispose();

        return Transcribe(audioSamples.ToArray(), _config.SampleRate);
    }

    /// <summary>
    /// Transcribes multiple audio files in batch (synchronous).
    /// </summary>
    /// <param name="audioFilePaths">Paths to audio files</param>
    /// <returns>Array of transcriptions</returns>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public string[] TranscribeFiles(string[] audioFilePaths)
    {
        if (audioFilePaths == null || audioFilePaths.Length == 0)
            return Array.Empty<string>();

        var results = new string[audioFilePaths.Length];

        for (int i = 0; i < audioFilePaths.Length; i++)
        {
            try
            {
                results[i] = TranscribeFile(audioFilePaths[i]);
            }
            catch (Exception)
            {
                results[i] = string.Empty;
            }
        }

        return results;
    }

    #endregion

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
        return Task.Run(() => Transcribe(audioData, sampleRate), cancellationToken);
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
        return Task.Run(() => TranscribeFile(audioFilePath), cancellationToken);
    }

    /// <summary>
    /// Transcribes multiple audio files in batch (asynchronous).
    /// </summary>
    /// <param name="audioFilePaths">Paths to audio files</param>
    /// <param name="cancellationToken">Cancellation token</param>
    /// <returns>Array of transcriptions</returns>
    public async Task<string[]> TranscribeFilesAsync(
        string[] audioFilePaths,
        CancellationToken cancellationToken = default)
    {
        if (audioFilePaths == null || audioFilePaths.Length == 0)
            return Array.Empty<string>();

        var tasks = audioFilePaths.Select(path =>
            TranscribeFileAsync(path, cancellationToken)).ToArray();

        return await Task.WhenAll(tasks);
    }

    #endregion

    #region Audio Processing

    private Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> AudioToMelSpectrogram(float[] audioData, int sampleRate)
    {
        var config = _options.AudioPreprocessing;

        var preemphasizedAudio = ApplyPreemphasisProper(audioData, config.Preemphasis);
        var window = CreateHannWindow(config.WinLength, config.FFTSize);

        var paddedLength = preemphasizedAudio.Length + config.FFTSize;
        var numFrames = (paddedLength - config.FFTSize) / config.HopLength + 1;
        numFrames = Math.Max(1, numFrames);

        var melFilters = GetMelFilterbank(config);
        var melSpec = new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(new[] { 1, numFrames, config.NumMelBins });

        for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
        {
            var frame = ExtractFrameWithPadding(preemphasizedAudio, frameIdx * config.HopLength, config.FFTSize);

            for (int i = 0; i < frame.Length; i++)
            {
                frame[i] *= window[i];
            }

            var powerSpectrum = ComputePowerSpectrum(frame);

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

    private float[] ComputePowerSpectrum(double[] frame)
    {
        int numBins = frame.Length / 2 + 1;
        var powerSpectrum = new float[numBins];

        for (int k = 0; k < numBins; k++)
        {
            double real = 0, imag = 0;
            for (int n = 0; n < frame.Length; n++)
            {
                double angle = -2 * Math.PI * k * n / frame.Length;
                real += frame[n] * Math.Cos(angle);
                imag += frame[n] * Math.Sin(angle);
            }

            powerSpectrum[k] = (float)(real * real + imag * imag);
        }

        return powerSpectrum;
    }

    private static readonly ConcurrentDictionary<string, float[,]> _melFilterbankCache = new();

    public IModelConfig Config => _config;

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

    /// <summary>
    /// Normalize mel spectrogram features in-place (per-feature mean/std normalization)
    /// </summary>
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

    #endregion

    #region CTC Decoding

    private string DecodeCTC(Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> logits)
    {
        var config = _options.Decoding;

        if (config.Strategy == "greedy")
        {
            return DecodeGreedy(logits);
        }
        else if (config.Strategy == "beam_search")
        {
            return DecodeBeamSearch(logits, config.BeamWidth);
        }
        else
        {
            throw new ArgumentException($"Unsupported decoding strategy: {config.Strategy}");
        }
    }

    /// <summary>
    /// Proper CTC decoding based on the Rust tokenizer implementation
    /// Handles deduplication, pad token filtering, and word delimiter processing
    /// </summary>
    private string DecodeGreedy(Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> logits)
    {
        var timeSteps = logits.Dimensions[1];
        var vocabSize = logits.Dimensions[2];

        var rawTokens = new List<int>();
        for (int t = 0; t < timeSteps; t++)
        {
            int bestToken = 0;
            float bestScore = logits[0, t, 0];

            for (int v = 1; v < vocabSize; v++)
            {
                var score = logits[0, t, v];
                if (score > bestScore)
                {
                    bestScore = score;
                    bestToken = v;
                }
            }
            rawTokens.Add(bestToken);
        }

        if (_tokenizer != null)
        {
            return _tokenizer.DecodeCTCPath(rawTokens.ToArray());
        }

        var tokenStrings = new List<string>();
        foreach (var tokenId in rawTokens)
        {
            if (tokenId == PadTokenId)
            {
                tokenStrings.Add("<pad>");
            }
            else if (tokenId == UnkTokenId)
            {
                tokenStrings.Add("<unk>");
            }
            else
            {
                tokenStrings.Add($"<{tokenId}>");
            }
        }

        var decodedTokens = DecodeCTCChain(tokenStrings);
        var result = string.Join("", decodedTokens);
        result = result.Replace("|", " ");
        result = System.Text.RegularExpressions.Regex.Replace(result, @"\s+", " ");

        return result.Trim();
    }

    private List<string> DecodeCTCChain(List<string> tokens)
    {
        var result = new List<string>();
        string? previousToken = null;

        foreach (var token in tokens)
        {
            if (token == previousToken)
            {
                continue;
            }

            var processedToken = token.Replace("<pad>", "");

            if (_options.Decoding.CleanupEnabled)
            {
                processedToken = CleanupToken(processedToken);
            }

            if (!string.IsNullOrEmpty(processedToken))
            {
                result.Add(processedToken);
            }

            previousToken = token;
        }

        return result;
    }

    private string CleanupToken(string token)
    {
        if (string.IsNullOrEmpty(token)) return token;

        token = token.Replace("|", " ");
        token = System.Text.RegularExpressions.Regex.Replace(token, @"([.!?,:;])", " $1");

        token = token.Replace(" 't", "'t");
        token = token.Replace(" 're", "'re");
        token = token.Replace(" 've", "'ve");
        token = token.Replace(" 'll", "'ll");
        token = token.Replace(" 's", "'s");
        token = token.Replace(" 'm", "'m");
        token = token.Replace(" 'd", "'d");

        return token;
    }

    private string DecodeBeamSearch(Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> logits, int beamWidth)
    {
        // Fallback to greedy for now
        // TODO: Implement proper CTC beam search
        return DecodeGreedy(logits);
    }

    #endregion

    #region Utility Methods

    /// <summary>
    /// Gets information about the loaded model.
    /// </summary>
    public string GetModelInfo()
    {
        var sb = new StringBuilder();
        sb.AppendLine("Parakeet CTC Model Information:");
        sb.AppendLine($"Architecture: {_config.Architecture}");
        sb.AppendLine($"Sample Rate: {_config.SampleRate}Hz");
        sb.AppendLine($"Version: {_config.Version}");

        if (_config.Metadata.Any())
        {
            sb.AppendLine("Metadata:");
            foreach (var kvp in _config.Metadata)
            {
                sb.AppendLine($"  {kvp.Key}: {kvp.Value}");
            }
        }

        if (_session != null)
        {
            sb.AppendLine($"Input Names: {string.Join(", ", _session.InputMetadata.Keys)}");
            sb.AppendLine($"Output Names: {string.Join(", ", _session.OutputMetadata.Keys)}");
        }

        return sb.ToString();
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

    #endregion

    #region IDisposable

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

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    #endregion
}