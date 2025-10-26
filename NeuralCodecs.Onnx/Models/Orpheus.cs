using Microsoft.ML.OnnxRuntimeGenAI;
using NAudio.Wave;
using NeuralCodecs.Core.Operations;
using NeuralCodecs.Onnx.Config;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Tasks;
using static NeuralCodecs.Onnx.Config.OrpheusConfig;

namespace NeuralCodecs.Onnx.Models;
public class Orpheus : OnnxGenAINeuralCodecBase<OrpheusConfig>
{
    private readonly Model _model;
    private readonly Tokenizer _tokenizer;
    private readonly SNAC _decoder;
    private bool _disposed = false;

    /// <summary>
    /// Initializes the Orpheus TTS model.
    /// </summary>
    /// <param name="modelPath">Path to the Orpheus ONNX model directory</param>
    public Orpheus(string modelPath, string snacDecoderPath, bool useGpu = true)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentNullException(nameof(modelPath));

        if (!Directory.Exists(modelPath))
            throw new DirectoryNotFoundException($"Model directory not found: {modelPath}");

        //_modelPath = modelPath;

        try
        {
            Console.WriteLine($"Loading Orpheus TTS model from: {modelPath}");
            _model = new Model(modelPath);
            _tokenizer = new Tokenizer(_model);
            Console.WriteLine("Orpheus TTS model loaded successfully");

            _decoder = new SNAC(snacDecoderPath, useGpu);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to load Orpheus model: {ex.Message}", ex);
        }
    }
    /// <summary>
    /// Formats a text prompt with the Orpheus TTS template.
    /// Format: &lt;custom_token_3&gt;&lt;|begin_of_text|&gt;{voice}: {text}&lt;|eot_id|&gt;&lt;custom_token_4&gt;&lt;custom_token_5&gt;&lt;custom_token_1&gt;
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="voice">Voice to use (default: tara)</param>
    /// <param name="useSpecialTokens">Whether to add special tokens</param>
    /// <returns>Formatted prompt string</returns>
    public string FormatPrompt(string text, string voice = "tara", bool useSpecialTokens = true)
    {
        if (string.IsNullOrEmpty(text))
            throw new ArgumentException("Text cannot be null or empty", nameof(text));

        if (!Voices.All.Contains(voice.ToLower()))
            throw new ArgumentException($"Invalid voice '{voice}'. Valid options: {string.Join(", ", Voices.All)}", nameof(voice));

        if (!useSpecialTokens)
        {
            // Simple format without special tokens
            return $"{voice}: {text}";
        }
        //return $"{AUDIO_TAG}{voice}: {text}{EOT_TAG}<custom_token_4>";

        // Full format with special tokens for production models
        var sb = new StringBuilder();
        sb.Append("<custom_token_3>");
        sb.Append("<|begin_of_text|>");
        sb.Append($"{voice}: {text}");
        sb.Append("<|eot_id|>");
        sb.Append("<custom_token_4>");
        sb.Append("<custom_token_5>");
        sb.Append("<custom_token_1>");

        return sb.ToString();
    }

    /// <summary>
    /// Generates audio tokens from text using the Orpheus TTS model.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Array of generated tokens (includes both text and audio tokens)</returns>
    public long[] GenerateTokens(string text, GenerationOptions? options = null)
    {
        options ??= GenerationOptions.Default;

        // Format prompt with voice
        string prompt = FormatPrompt(text, options.Voice, true); // options.UseSpecialTokens

        Console.WriteLine($"Generating speech for: \"{text}\"");
        Console.WriteLine($"Voice: {options.Voice}");

        // Encode prompt to tokens
        var sequences = _tokenizer.Encode(prompt);

        // Configure generator parameters
        using var generatorParams = new GeneratorParams(_model);
        generatorParams.SetSearchOption("max_length", options.MaxLength);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("do_sample", options.DoSample);
        generatorParams.SetSearchOption("early_stopping", options.EarlyStopping);
        generatorParams.SetSearchOption("length_penalty", options.LengthPenalty);
        generatorParams.SetSearchOption("min_length", options.MinLength);
        generatorParams.SetSearchOption("num_beams", options.NumBeams);
        generatorParams.SetSearchOption("num_return_sequences", options.NumReturnSequences);
        generatorParams.SetSearchOption("past_present_share_buffer", options.PastPresentShareBuffer);
        // "pre_buffer_size"
        //generatorParams.SetSearchOption("pre_buffer_size", 24_000*1.5);
        //var bufferSize = (int)(100);
        //var preBuffer = new int[bufferSize];

        //generator.AppendTokens(preBuffer.AsSpan());

        // Generate tokens
        using var generator = new Generator(_model, generatorParams);
        generator.AppendTokenSequences(sequences);

        var allTokens = new List<long>();

        while (!generator.IsDone())
        {
            generator.GenerateNextToken();

            // Get the latest generated token
            var generatedSequence = generator.GetSequence(0);
            if (generatedSequence.Length > 0)
            {
                long lastToken = generatedSequence[^1];
                allTokens.Add(lastToken);
            }
        }

        Console.WriteLine($"Generated {allTokens.Count} total tokens");

        return allTokens.ToArray();
    }

    /// <summary>
    /// Extracts only audio tokens from a sequence of tokens.
    /// Audio tokens are those >= 128266 (OrpheusTokenConverter.CODE_TOKEN_OFFSET).
    /// </summary>
    /// <param name="allTokens">All generated tokens</param>
    /// <returns>Only the audio tokens</returns>
    public long[] ExtractAudioTokens(long[] allTokens)
    {
        return allTokens.Where(token => token >= OrpheusTokenConverter.CODE_TOKEN_OFFSET).ToArray();
    }

    /// <summary>
    /// Decodes tokens back to text (for debugging).
    /// </summary>
    /// <param name="tokens">Tokens to decode</param>
    /// <returns>Decoded text</returns>
    public string DecodeTokens(ReadOnlySpan<long> tokens)
    {
        using var tokenizerStream = _tokenizer.CreateStream();
        var sb = new StringBuilder();

        foreach (var token in tokens)
        {
            sb.Append(tokenizerStream.Decode((int)token));
        }

        return sb.ToString();
    }

    /// <summary>
    /// Validates the voice name.
    /// </summary>
    public static bool IsValidVoice(string voice)
    {
        return Voices.All.Contains(voice?.ToLower() ?? "");
    }

    /// <summary>
    /// Generates speech from text and returns audio samples.
    /// </summary>
    /// <param name="text">Text to synthesize</param>
    /// <param name="options">Generation options (null for defaults)</param>
    /// <returns>Audio samples as float array</returns>
    public float[] GenerateSpeech(string text, OrpheusConfig.GenerationOptions? options = null)
    {
        Console.WriteLine($"\n=== Text-to-Speech Generation ===");
        Console.WriteLine($"Text: \"{text}\"");

        // Step 1: Generate tokens from text using Orpheus
        var allTokens = GenerateTokens(text, options);

        // Step 2: Extract audio tokens (>= 128266)
        var audioTokens = ExtractAudioTokens(allTokens);

        //var stats = GetTokenStats(allTokens);
        //Console.WriteLine($"Token generation: {stats.totalTokens} total, {stats.audioTokens} audio, {stats.textTokens} text");

        if (audioTokens.Length == 0)
        {
            Console.WriteLine("Warning: No audio tokens generated!");
            return Array.Empty<float>();
        }

        // Validate audio tokens
        //if (!_decoder.ValidateOrpheusTokens(audioTokens))
        //{
        //    Console.WriteLine("Warning: Audio tokens failed validation");
        //}
        var snacCodes = OrpheusTokenConverter.ConvertTokensToSnacCodes(audioTokens);
        // Step 3: Decode audio tokens to audio using SNAC
        var audio = _decoder.DecodeAudioWithBinding(snacCodes);

        Console.WriteLine($"Audio generated: {audio.Length} samples ({audio.Length / 24000.0:F2} seconds)");
        Console.WriteLine("=== Generation Complete ===\n");

        return audio;
    }

    ///// <summary>
    ///// Generates speech from text and saves to a WAV file.
    ///// </summary>
    ///// <param name="text">Text to synthesize</param>
    ///// <param name="outputPath">Path to save the audio file</param>
    ///// <param name="options">Generation options (null for defaults)</param>
    ///// <param name="sampleRate">Sample rate (default: 24000 Hz)</param>
    //public async Task GenerateSpeechToFileAsync(
    //    string text,
    //    string outputPath,
    //    OrpheusModel.GenerationOptions? options = null,
    //    int sampleRate = 24000)
    //{
    //    // Generate speech
    //    var audio = GenerateSpeech(text, options);

    //    if (audio.Length == 0)
    //    {
    //        Console.WriteLine("No audio generated, skipping file save");
    //        return;
    //    }

    //    // Save to file
    //    await _snacProcessor.SaveAudioAsyncPublic(outputPath, audio, sampleRate);
    //    Console.WriteLine($"Speech saved to: {outputPath}");
    //}

    ///// <summary>
    ///// Generates speech from text in streaming fashion.
    ///// Yields audio samples as they are generated for real-time playback.
    ///// </summary>
    ///// <param name="text">Text to synthesize</param>
    ///// <param name="options">Generation options (null for defaults)</param>
    ///// <param name="tokensPerChunk">Number of Orpheus tokens to accumulate before decoding (must be multiple of 7)</param>
    ///// <param name="cancellationToken">Cancellation token</param>
    ///// <returns>Async stream of audio samples</returns>
    //public async IAsyncEnumerable<float> GenerateSpeechStreamAsync(
    //    string text,
    //    OrpheusModel.GenerationOptions? options = null,
    //    int tokensPerChunk = 70,
    //    [EnumeratorCancellation] CancellationToken cancellationToken = default)
    //{
    //    Console.WriteLine($"\n=== Streaming Text-to-Speech Generation ===");
    //    Console.WriteLine($"Text: \"{text}\"");
    //    Console.WriteLine($"Tokens per chunk: {tokensPerChunk}");

    //    // Stream tokens from Orpheus model
    //    var orpheusTokenStream = _orpheusModel.GenerateTokensStreamAsync(text, options, cancellationToken);

    //    // Filter to audio tokens and decode in real-time
    //    var audioTokenStream = FilterToAudioTokensAsync(orpheusTokenStream, cancellationToken);

    //    // Decode audio tokens to samples
    //    await foreach (var sample in _snacProcessor.DecodeOrpheusTokensStreamAsync(
    //        audioTokenStream,
    //        tokensPerChunk,
    //        cancellationToken))
    //    {
    //        yield return sample;
    //    }

    //    Console.WriteLine("=== Streaming Generation Complete ===\n");
    //}

    ///// <summary>
    ///// Generates speech from text with multiple sentences/chunks for long-form content.
    ///// Processes each sentence separately for better quality and memory efficiency.
    ///// </summary>
    ///// <param name="text">Text to synthesize</param>
    ///// <param name="outputPath">Path to save the combined audio file</param>
    ///// <param name="options">Generation options (null for defaults)</param>
    ///// <param name="sampleRate">Sample rate (default: 24000 Hz)</param>
    //public async Task GenerateLongFormSpeechAsync(
    //    string text,
    //    string outputPath,
    //    OrpheusConfig.GenerationOptions? options = null,
    //    int sampleRate = 24000)
    //{
    //    Console.WriteLine($"\n=== Long-Form Text-to-Speech Generation ===");

    //    // Split text into sentences
    //    var sentences = SplitIntoSentences(text);
    //    Console.WriteLine($"Processing {sentences.Length} sentences");

    //    var allAudio = new List<float>();

    //    for (int i = 0; i < sentences.Length; i++)
    //    {
    //        Console.WriteLine($"\nSentence {i + 1}/{sentences.Length}: \"{sentences[i]}\"");

    //        // Generate audio for this sentence
    //        var audio = GenerateSpeech(sentences[i], options);
    //        allAudio.AddRange(audio);

    //        // Add small pause between sentences (100ms)
    //        int pauseSamples = sampleRate / 10;
    //        allAudio.AddRange(new float[pauseSamples]);
    //    }

    //    // Save combined audio
    //    await _snacProcessor.SaveAudioAsyncPublic(outputPath, allAudio.ToArray(), sampleRate);
    //    Console.WriteLine($"\nLong-form speech saved to: {outputPath}");
    //    Console.WriteLine($"Total duration: {allAudio.Count / (double)sampleRate:F2} seconds");
    //    Console.WriteLine("=== Long-Form Generation Complete ===\n");
    //}

    /// <summary>
    /// Helper method to filter token stream to only audio tokens.
    /// </summary>
    private async IAsyncEnumerable<long> FilterToAudioTokensAsync(
        IAsyncEnumerable<long> allTokens,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await foreach (var token in allTokens.WithCancellation(cancellationToken))
        {
            // Only yield audio tokens (>= 128266)
            if (token >= OrpheusTokenConverter.CODE_TOKEN_OFFSET)
            {
                yield return token;
            }
        }
    }

    /// <summary>
    /// Splits text into sentences for long-form processing.
    /// </summary>
    private string[] SplitIntoSentences(string text)
    {
        // Simple sentence splitting (can be enhanced with more sophisticated logic)
        var sentences = text.Split(new string[] { ". ", "! ", "? ", "\n" }, StringSplitOptions.RemoveEmptyEntries);

        // Clean up and filter
        return sentences
            .Select(s => s.Trim())
            .Where(s => s.Length > 0)
            .ToArray();
    }

    /// <summary>
    /// Formats a prompt with emotive tags for expressive speech.
    /// </summary>
    /// <param name="text">Base text</param>
    /// <param name="emotiveTag">Emotive tag to insert (e.g., OrpheusModel.EmotiveTags.Laugh)</param>
    /// <param name="position">Position to insert tag (0-based character index, -1 for end)</param>
    /// <returns>Text with emotive tag inserted</returns>
    public static string AddEmotiveTag(string text, string emotiveTag, int position = -1)
    {
        if (position < 0 || position > text.Length)
        {
            return text + " " + emotiveTag;
        }

        return text.Insert(position, emotiveTag + " ");
    }

    /// <summary>
    /// Gets the available voices for speech synthesis.
    /// </summary>
    public static string[] GetAvailableVoices() => OrpheusConfig.Voices.All;

    /// <summary>
    /// Gets the available emotive tags for expressive speech.
    /// </summary>
    public static string[] GetAvailableEmotiveTags() => OrpheusConfig.EmotiveTags.All;




















    public override Task<OperationResult<float[]>> DecodeAsync(byte[] encodedData, CancellationToken cancellationToken = default)
    {
        throw new NotImplementedException();
    }

    public override Task<OperationResult> DecodeFileAsync(byte[] encodedData, string outputPath, WaveFormat? format = null, CancellationToken cancellationToken = default)
    {
        throw new NotImplementedException();
    }

    public override Task<OperationResult<byte[]>> EncodeAsync(float[] audioData, int sampleRate, int channels, CancellationToken cancellationToken = default)
    {
        throw new NotImplementedException();
    }

    public override Task<OperationResult<byte[]>> EncodeFileAsync(string inputPath, CancellationToken cancellationToken = default)
    {
        throw new NotImplementedException();
    }

    public override int GetDecodedSize(int encodedByteCount)
    {
        throw new NotImplementedException();
    }

    public override int GetEncodedSize(int audioSampleCount, int sampleRate, int channels)
    {
        throw new NotImplementedException();
    }


    protected override void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            _decoder?.Dispose();
            _model?.Dispose();
            _tokenizer?.Dispose();

            base.Dispose(disposing);
            _disposed = true;
        }
    }
}
