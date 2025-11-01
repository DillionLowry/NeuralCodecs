using Microsoft.ML.OnnxRuntime;
using NAudio.Wave;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Modules.Parakeet;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics.Tensors;
using System.Text;
using System.Threading.Tasks;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Parakeet CTC automatic speech recognition model implementation.
/// Supports FastConformer-CTC architecture for speech-to-text conversion.
/// </summary>
public class ParakeetCTC : IDisposable
{
    private readonly InferenceSession _session;
    private readonly ParakeetConfig _config;
    private readonly ParakeetConfig.InferenceOptions _options;
    private bool _disposed = false;

    // Model input/output names (based on actual ONNX model)
    private const string AudioInputName = "input_features";
    private const string AttentionMaskInputName = "attention_mask";  
    private const string LogitsOutputName = "logits";

    // Token IDs based on actual tokenizer config
    private const int UnkTokenId = 0;      // <unk> token
    private const int PadTokenId = 1024;   // <pad> token (also CTC blank)
    private const int VocabSize = 1025;    // Total vocabulary size

    // Proper tokenizer implementation
    private readonly ParakeetCTCTokenizer? _tokenizer;

    /// <summary>
    /// Initializes the Parakeet CTC model.
    /// </summary>
    /// <param name="modelPath">Path to the ONNX model file</param>
    /// <param name="config">Model configuration</param>
    /// <param name="options">Inference options</param>
    /// <param name="useGpu">Whether to use GPU acceleration</param>
    public ParakeetCTC(string modelPath, ParakeetConfig? config = null, ParakeetConfig.InferenceOptions? options = null, bool useGpu = true)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Model file not found: {modelPath}");

        _config = config ?? ParakeetConfig.ModelConfigs.Parakeet_CTC_0_6B;
        _options = options ?? ParakeetConfig.InferenceOptions.Default;

        try
        {
            Console.WriteLine($"Loading Parakeet CTC model from: {modelPath}");

            // Configure ONNX Runtime session options
            var sessionOptions = new SessionOptions();
            
            if (useGpu && _options.UseGpu)
            {
                try
                {
                    // Try to add CUDA provider
                    sessionOptions.AppendExecutionProvider_CUDA(0);
                    Console.WriteLine("Using GPU acceleration (CUDA)");
                }
                catch
                {
                    try
                    {
                        // Fallback to DirectML on Windows
                        sessionOptions.AppendExecutionProvider_DML(0);
                        Console.WriteLine("Using GPU acceleration (DirectML)");
                    }
                    catch
                    {
                        Console.WriteLine("GPU acceleration not available, using CPU");
                    }
                }
            }

            if (_options.NumThreads > 0)
            {
                sessionOptions.IntraOpNumThreads = _options.NumThreads;
            }

            sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

            _session = new InferenceSession(modelPath, sessionOptions);

            // Initialize proper tokenizer
            _tokenizer = InitializeTokenizer(modelPath);

            Console.WriteLine("Parakeet CTC model loaded successfully");
            Console.WriteLine($"Input names: {string.Join(", ", _session.InputMetadata.Keys)}");
            Console.WriteLine($"Output names: {string.Join(", ", _session.OutputMetadata.Keys)}");
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to load Parakeet model: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Transcribes speech from audio data to text.
    /// </summary>
    /// <param name="audioData">Audio samples (16kHz, mono)</param>
    /// <param name="sampleRate">Sample rate of the audio (must be 16000)</param>
    /// <returns>Transcribed text</returns>
    public string Transcribe(float[] audioData, int sampleRate = 16000)
    {
        if (audioData == null || audioData.Length == 0)
            return string.Empty;

        if (sampleRate != _config.SampleRate)
        {
            throw new ArgumentException($"Sample rate must be {_config.SampleRate}Hz, got {sampleRate}Hz");
        }

        Console.WriteLine($"Transcribing audio: {audioData.Length} samples ({audioData.Length / (float)sampleRate:F2}s)");

        try
        {
            // Preprocess audio to mel spectrogram
            var melSpectrogram = AudioToMelSpectrogram(audioData, sampleRate);
            var timeSteps = melSpectrogram.Dimensions[1]; // Time dimension length
            
            // Create attention mask (all ones for real audio)
            var attentionMask = new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<long>(new[] { 1, timeSteps });
            for (int i = 0; i < timeSteps; i++)
            {
                attentionMask[0, i] = 1;
            }

            // Create input tensors
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(AudioInputName, melSpectrogram),
                NamedOnnxValue.CreateFromTensor(AttentionMaskInputName, attentionMask)
            };

            // Run inference
            using var outputs = _session.Run(inputs);
            var logits = outputs.First().AsTensor<float>();

            // Decode CTC output
            var transcription = DecodeCTC(logits);

            Console.WriteLine($"Transcription: \"{transcription}\"");
            return transcription;
        }
        catch (Exception ex)
        {
            Console.WriteLine($"Transcription failed: {ex.Message}");
            throw new InvalidOperationException($"Failed to transcribe audio: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Transcribes speech from an audio file.
    /// </summary>
    /// <param name="audioFilePath">Path to the audio file</param>
    /// <returns>Transcribed text</returns>
    public string TranscribeFile(string audioFilePath)
    {
        if (string.IsNullOrEmpty(audioFilePath))
            throw new ArgumentNullException(nameof(audioFilePath));

        if (!File.Exists(audioFilePath))
            throw new FileNotFoundException($"Audio file not found: {audioFilePath}");

        Console.WriteLine($"Loading audio file: {audioFilePath}");

        // Load audio using NAudio
        using var audioFileReader = new AudioFileReader(audioFilePath);
        
        // Convert to 16kHz mono if needed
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

        // Read all audio data as float samples
        var audioSamples = new List<float>();
        var buffer = new float[4096];
        int samplesRead;
        while ((samplesRead = sourceProvider.Read(buffer, 0, buffer.Length)) > 0)
        {
            audioSamples.AddRange(buffer.Take(samplesRead));
        }

        resampler?.Dispose();

        // Convert to float array
        var audioData = audioSamples.ToArray();

        return Transcribe(audioData, _config.SampleRate);
    }

    /// <summary>
    /// Transcribes multiple audio files in batch.
    /// </summary>
    /// <param name="audioFilePaths">Paths to audio files</param>
    /// <returns>Array of transcriptions</returns>
    public string[] TranscribeFiles(string[] audioFilePaths)
    {
        if (audioFilePaths == null || audioFilePaths.Length == 0)
            return Array.Empty<string>();

        var results = new string[audioFilePaths.Length];

        // For simplicity, process sequentially (could be optimized for batch processing)
        for (int i = 0; i < audioFilePaths.Length; i++)
        {
            try
            {
                results[i] = TranscribeFile(audioFilePaths[i]);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Failed to transcribe {audioFilePaths[i]}: {ex.Message}");
                results[i] = string.Empty;
            }
        }

        return results;
    }

    /// <summary>
    /// Converts audio samples to mel spectrogram features using proper signal processing
    /// Based on ParakeetFeatureExtractor implementation from Transformers.js
    /// </summary>
    private Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> AudioToMelSpectrogram(float[] audioData, int sampleRate)
    {
        var config = _options.AudioPreprocessing;
        
        // Step 1: Apply preemphasis filter (Parakeet uses custom strategy)
        var preemphasizedAudio = ApplyPreemphasisProper(audioData, config.Preemphasis);
        
        // Step 2: Create Hann window with padding to FFT size
        var window = CreateHannWindow(config.WinLength, config.FFTSize);
        
        // Step 3: Calculate number of frames with center padding
        var paddedLength = preemphasizedAudio.Length + config.FFTSize;
        var numFrames = (paddedLength - config.FFTSize) / config.HopLength + 1;
        numFrames = Math.Max(1, numFrames);
        
        // Step 4: Get or create mel filterbank
        var melFilters = GetMelFilterbank(config);
        
        // Step 5: Create output tensor [batch_size=1, time_frames, num_features]
        var melSpec = new Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(new[] { 1, numFrames, config.NumMelBins });
        
        // Step 6: Process each frame
        for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
        {
            // Extract frame with center padding
            var frame = ExtractFrameWithPadding(preemphasizedAudio, frameIdx * config.HopLength, config.FFTSize);
            
            // Apply Hann window
            for (int i = 0; i < frame.Length; i++)
            {
                frame[i] *= window[i];
            }
            
            // Compute power spectrum (simplified FFT)
            var powerSpectrum = ComputePowerSpectrum(frame);
            
            // Apply mel filterbank
            for (int melIdx = 0; melIdx < config.NumMelBins; melIdx++)
            {
                float melEnergy = 0f;
                for (int freqIdx = 0; freqIdx < powerSpectrum.Length; freqIdx++)
                {
                    melEnergy += powerSpectrum[freqIdx] * melFilters[melIdx, freqIdx];
                }
                
                // Apply log with Parakeet's offset (2^-24)
                melSpec[0, frameIdx, melIdx] = (float)Math.Log(melEnergy + Math.Pow(2, -24));
            }
        }
        
        // Step 7: Apply per-feature normalization (matching Parakeet's approach)
        NormalizeMelSpectrogramInPlace(melSpec, numFrames, config.NumMelBins);
        
        return melSpec;
    }

    /// <summary>
    /// Applies preemphasis filter to audio signal.
    /// </summary>
    private float[] ApplyPreemphasis(float[] audio, float coefficient)
    {
        if (coefficient == 0.0f) return audio;
        
        var filtered = new float[audio.Length];
        filtered[0] = audio[0];
        
        for (int i = 1; i < audio.Length; i++)
        {
            filtered[i] = audio[i] - coefficient * audio[i - 1];
        }
        
        return filtered;
    }

    /// <summary>
    /// Apply preemphasis filter - Parakeet applies to entire waveform at once
    /// </summary>
    private double[] ApplyPreemphasisProper(float[] audio, float preemphasis)
    {
        var filtered = new double[audio.Length];
        filtered[0] = audio[0]; // First sample unchanged
        
        // Parakeet processes from end to start for proper dependency handling
        for (int j = audio.Length - 1; j >= 1; j--)
        {
            filtered[j] = audio[j] - preemphasis * audio[j - 1];
        }
        
        return filtered;
    }
    
    /// <summary>
    /// Create Hann window with zero padding to match FFT size
    /// </summary>
    private double[] CreateHannWindow(int windowLength, int fftSize)
    {
        var window = new double[fftSize];
        int offset = (fftSize - windowLength) / 2;
        
        // Generate Hann window (non-periodic, matching Parakeet)
        for (int i = 0; i < windowLength; i++)
        {
            window[offset + i] = 0.5 * (1 - Math.Cos(2 * Math.PI * i / windowLength));
        }
        
        return window;
    }
    
    /// <summary>
    /// Extract audio frame with center padding
    /// </summary>
    private double[] ExtractFrameWithPadding(double[] audio, int startIdx, int frameSize)
    {
        var frame = new double[frameSize];
        int audioStart = startIdx - frameSize / 2; // Center padding
        
        for (int i = 0; i < frameSize; i++)
        {
            int audioIdx = audioStart + i;
            if (audioIdx >= 0 && audioIdx < audio.Length)
            {
                frame[i] = audio[audioIdx];
            }
            // Padding is implicit (zeros)
        }
        
        return frame;
    }
    
    /// <summary>
    /// Compute power spectrum using simplified DFT (in production, use FFT library)
    /// </summary>
    private float[] ComputePowerSpectrum(double[] frame)
    {
        int numBins = frame.Length / 2 + 1; // Only positive frequencies
        var powerSpectrum = new float[numBins];
        
        // Simplified DFT computation
        for (int k = 0; k < numBins; k++)
        {
            double real = 0, imag = 0;
            for (int n = 0; n < frame.Length; n++)
            {
                double angle = -2 * Math.PI * k * n / frame.Length;
                real += frame[n] * Math.Cos(angle);
                imag += frame[n] * Math.Sin(angle);
            }
            
            // Power = magnitude squared
            powerSpectrum[k] = (float)(real * real + imag * imag);
        }
        
        return powerSpectrum;
    }
    
    // Cache for mel filterbanks to avoid recomputation
    private static readonly Dictionary<string, float[,]> _melFilterbankCache = new();
    
    /// <summary>
    /// Get or create mel filterbank
    /// </summary>
    private float[,] GetMelFilterbank(ParakeetConfig.AudioPreprocessConfig config)
    {
        // Cache key based on config parameters
        string cacheKey = $"{config.NumMelBins}_{config.FFTSize}_{config.SampleRate}";
        
        if (!_melFilterbankCache.TryGetValue(cacheKey, out var filterbank))
        {
            filterbank = CreateMelFilterbank(config);
            _melFilterbankCache[cacheKey] = filterbank;
        }
        
        return filterbank;
    }
    
    /// <summary>
    /// Create mel filterbank using Slaney normalization (matching Parakeet)
    /// </summary>
    private static float[,] CreateMelFilterbank(ParakeetConfig.AudioPreprocessConfig config)
    {
        int numFreqBins = config.FFTSize / 2 + 1;
        var filterbank = new float[config.NumMelBins, numFreqBins];
        
        // Convert frequency range to mel scale
        double minMel = FreqToMel(0);
        double maxMel = FreqToMel(config.SampleRate / 2.0);
        
        // Create mel-spaced frequency points
        var melPoints = new double[config.NumMelBins + 2];
        for (int i = 0; i < melPoints.Length; i++)
        {
            melPoints[i] = MelToFreq(minMel + i * (maxMel - minMel) / (config.NumMelBins + 1));
        }
        
        // Convert to FFT bin indices
        var binPoints = new int[melPoints.Length];
        for (int i = 0; i < binPoints.Length; i++)
        {
            binPoints[i] = (int)Math.Floor(melPoints[i] * config.FFTSize / config.SampleRate + 0.5);
        }
        
        // Create triangular filters
        for (int melIdx = 0; melIdx < config.NumMelBins; melIdx++)
        {
            int leftBin = binPoints[melIdx];
            int centerBin = binPoints[melIdx + 1];
            int rightBin = binPoints[melIdx + 2];
            
            // Left slope
            for (int bin = leftBin; bin < centerBin; bin++)
            {
                if (bin < numFreqBins)
                {
                    filterbank[melIdx, bin] = (float)(bin - leftBin) / (centerBin - leftBin);
                }
            }
            
            // Right slope
            for (int bin = centerBin; bin < rightBin; bin++)
            {
                if (bin < numFreqBins)
                {
                    filterbank[melIdx, bin] = (float)(rightBin - bin) / (rightBin - centerBin);
                }
            }
            
            // Slaney normalization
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
    
    /// <summary>
    /// Convert frequency to mel scale (Slaney)
    /// </summary>
    private static double FreqToMel(double freq)
    {
        return 1127.0 * Math.Log(1 + freq / 700.0);
    }
    
    /// <summary>
    /// Convert mel scale to frequency (Slaney)
    /// </summary>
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
        
        // Calculate mean and std per feature
        for (int melIdx = 0; melIdx < numFeatures; melIdx++)
        {
            // Compute mean
            double sum = 0;
            for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
            {
                sum += melSpec[0, frameIdx, melIdx];
            }
            double mean = sum / numFrames;
            
            // Compute variance (using numFrames - 1 if > 1, else 1)
            double sumSq = 0;
            for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
            {
                double diff = melSpec[0, frameIdx, melIdx] - mean;
                sumSq += diff * diff;
            }
            double variance = sumSq / Math.Max(numFrames - 1, 1);
            double std = Math.Sqrt(variance) + EPSILON;
            
            // Normalize in-place
            double invStd = 1.0 / std;
            for (int frameIdx = 0; frameIdx < numFrames; frameIdx++)
            {
                melSpec[0, frameIdx, melIdx] = (float)((melSpec[0, frameIdx, melIdx] - mean) * invStd);
            }
        }
    }

    /// <summary>
    /// Decodes CTC output logits to text using greedy decoding.
    /// </summary>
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
        // logits shape: [batch_size, time_steps, vocab_size]
        var batchSize = logits.Dimensions[0];
        var timeSteps = logits.Dimensions[1]; 
        var vocabSize = logits.Dimensions[2];

        // Step 1: Get most likely tokens at each timestep (greedy selection)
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

        // Step 2: Use CTC decoding from tokenizer
        if (_tokenizer != null)
        {
            return _tokenizer.DecodeCTCPath(rawTokens.ToArray());
        }
        
        // Fallback: Convert token IDs to strings manually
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
                tokenStrings.Add($"<{tokenId}>"); // Fallback for unknown tokens
            }
        }

        // Step 3: Apply CTC decoding chain (based on Rust implementation)
        var decodedTokens = DecodeCTCChain(tokenStrings);
        
        // Step 4: Join tokens and clean up
        var result = string.Join("", decodedTokens);
        
        // Apply additional cleanup if needed
        result = result.Replace("|", " "); // Word delimiter to space
        result = System.Text.RegularExpressions.Regex.Replace(result, @"\s+", " "); // Collapse whitespace
        
        return result.Trim();
    }
    
    /// <summary>
    /// CTC decoding chain that removes duplicates and filters pad tokens
    /// Based on the Rust CTC decoder implementation
    /// </summary>
    private List<string> DecodeCTCChain(List<string> tokens)
    {
        var result = new List<string>();
        string? previousToken = null;
        
        foreach (var token in tokens)
        {
            // Step 1: Remove consecutive duplicates (dedup)
            if (token == previousToken)
            {
                continue;
            }
            
            // Step 2: Process token (remove pad tokens, handle word delimiters)
            var processedToken = token.Replace("<pad>", "");
            
            // Step 3: Apply cleanup if enabled (matching Rust implementation)
            if (_options.Decoding.CleanupEnabled)
            {
                processedToken = CleanupToken(processedToken);
            }
            
            // Step 4: Skip empty tokens
            if (!string.IsNullOrEmpty(processedToken))
            {
                result.Add(processedToken);
            }
            
            previousToken = token;
        }
        
        return result;
    }
    
    /// <summary>
    /// Cleanup tokenization artifacts (based on Rust wordpiece cleanup)
    /// </summary>
    private string CleanupToken(string token)
    {
        if (string.IsNullOrEmpty(token)) return token;
        
        // Handle word delimiter token (usually "|" in Parakeet)
        token = token.Replace("|", " ");
        
        // Basic cleanup for common tokenization artifacts
        // Add spaces before punctuation
        token = System.Text.RegularExpressions.Regex.Replace(token, @"([.!?,:;])", " $1");
        
        // Handle common English contractions
        token = token.Replace(" 't", "'t");    // don't, won't
        token = token.Replace(" 're", "'re");  // you're, they're
        token = token.Replace(" 've", "'ve");  // I've, we've
        token = token.Replace(" 'll", "'ll");  // I'll, you'll
        token = token.Replace(" 's", "'s");    // it's, John's
        token = token.Replace(" 'm", "'m");    // I'm
        token = token.Replace(" 'd", "'d");    // I'd, he'd
        
        return token;
    }

    /// <summary>
    /// Beam search CTC decoding (more accurate but slower).
    /// </summary>
    private string DecodeBeamSearch(Microsoft.ML.OnnxRuntime.Tensors.Tensor<float> logits, int beamWidth)
    {
        // Simplified beam search implementation
        // In production, use a proper CTC beam search algorithm with prefix beam search
        
        // For now, fallback to greedy decoding
        // TODO: Implement proper CTC beam search with language model integration
        Console.WriteLine($"Beam search not fully implemented, using greedy decoding with beam_width={beamWidth}");
        return DecodeGreedy(logits);
    }

    /// <summary>
    /// Converts token IDs to text string using the proper tokenizer.
    /// </summary>
    private string TokensToText(List<int> tokens)
    {
        if (_tokenizer != null)
        {
            return _tokenizer.Decode(tokens.ToArray(), skipSpecialTokens: true);
        }
        
        // Fallback for when tokenizer is not available
        var text = new StringBuilder();
        foreach (var token in tokens)
        {
            if (token == UnkTokenId)
            {
                text.Append('?');
            }
            else if (token == PadTokenId)
            {
                // Skip pad tokens
                continue;
            }
            else
            {
                text.Append($"[{token}]"); // Show token ID as fallback
            }
        }

        return text.ToString().Trim();
    }

    /// <summary>
    /// Initializes the proper ParakeetCTC tokenizer from tokenizer.json.
    /// Falls back to a test tokenizer if tokenizer.json is not found.
    /// </summary>
    private ParakeetCTCTokenizer InitializeTokenizer(string modelPath)
    {
        // Try to find tokenizer.json in the model directory
        var modelDir = Path.GetDirectoryName(modelPath);
        var tokenizerPath = Path.Combine(modelDir ?? "", "tokenizer.json");
        
        if (File.Exists(tokenizerPath))
        {
            try
            {
                Console.WriteLine($"Loading tokenizer from: {tokenizerPath}");
                return new ParakeetCTCTokenizer(tokenizerPath);
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Failed to load tokenizer.json: {ex.Message}");
                Console.WriteLine("Falling back to test tokenizer");
            }
        }
        else
        {
            Console.WriteLine($"tokenizer.json not found at: {tokenizerPath}");
            Console.WriteLine("Using test tokenizer for basic functionality");
        }
        
        // Fallback to test tokenizer
        return ParakeetCTCTokenizer.CreateTestTokenizer();
    }

    /// <summary>
    /// Converts audio bytes to float array.
    /// </summary>
    private static float[] ConvertBytesToFloatArray(byte[] audioBytes)
    {
        // Assuming 16-bit PCM audio
        var audioData = new float[audioBytes.Length / 2];
        
        for (int i = 0; i < audioData.Length; i++)
        {
            var sample = BitConverter.ToInt16(audioBytes, i * 2);
            audioData[i] = sample / 32768f; // Normalize to [-1, 1]
        }

        return audioData;
    }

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

        sb.AppendLine($"Input Names: {string.Join(", ", _session.InputMetadata.Keys)}");
        sb.AppendLine($"Output Names: {string.Join(", ", _session.OutputMetadata.Keys)}");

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

    #region IDisposable

    protected virtual void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            _session?.Dispose();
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