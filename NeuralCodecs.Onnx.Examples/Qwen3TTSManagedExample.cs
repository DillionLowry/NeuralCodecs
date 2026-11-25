using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Onnx.Modules.Qwen3TTS;
using Qwen3TTS;
using MelSpectrogram = NeuralCodecs.Onnx.Modules.Qwen3TTS.MelSpectrogram;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Qwen3-TTS example program using pure C# implementation (no Rust DLL).
/// Demonstrates voice cloning with audio preprocessing and BPE tokenization.
/// </summary>
public class Qwen3TTSManagedExample
{
    public static void Main(string[] args)
    {
        var options = ParseArgs(args);

        Console.WriteLine("=== Qwen3-TTS Managed C# Example ===");
        Console.WriteLine("Using pure C# implementation (no native DLL required)");
        Console.WriteLine();

        // Load model configuration
        Console.WriteLine($"Loading config from: {options.ModelDir}");
        var config = Qwen3TTSModelConfig.FromDirectory(options.ModelDir);
        Console.WriteLine($"Model: {config.TtsModelType} {config.TtsModelSize}");

        // Create ONNX session options
        var sessionOptions = new SessionOptions();
        sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        if (options.Device?.ToLower() != "cpu")
        {
            try
            {
                sessionOptions.AppendExecutionProvider_CUDA();
                Console.WriteLine("Using CUDA execution provider");
            }
            catch
            {
                Console.WriteLine("CUDA not available, using CPU");
            }
        }

        // Load text tokenizer (BPE)
        Console.WriteLine("Loading text tokenizer...");
        using var textTokenizer = TextTokenizer.FromDirectory(options.ModelDir);
        Console.WriteLine($"Vocab size: {textTokenizer.VocabSize}");

        // Load ONNX sessions
        Console.WriteLine("Loading ONNX sessions...");
        var onnxPaths = new Qwen3TTSOnnxPaths().ResolveRelativeTo(options.OnnxDir);

        using var speakerEncoderSession = new InferenceSession(onnxPaths.SpeakerEncoder, sessionOptions);
        using var tokenizerEncodeSession = new InferenceSession(onnxPaths.TokenizerEncode, sessionOptions);
        using var tokenizerDecodeSession = new InferenceSession(onnxPaths.TokenizerDecode, sessionOptions);
        using var textProjectSession = new InferenceSession(onnxPaths.TextProject, sessionOptions);
        using var codecEmbedSession = new InferenceSession(onnxPaths.CodecEmbed, sessionOptions);
        using var codePredictorEmbedSession = new InferenceSession(onnxPaths.CodePredictorEmbed, sessionOptions);
        using var talkerPrefillSession = new InferenceSession(onnxPaths.TalkerPrefill, sessionOptions);
        using var talkerDecodeSession = new InferenceSession(onnxPaths.TalkerDecode, sessionOptions);
        using var codePredictorSession = new InferenceSession(onnxPaths.CodePredictor, sessionOptions);

        Console.WriteLine("All sessions loaded successfully");
        Console.WriteLine();

        // Read and preprocess reference audio
        Console.WriteLine($"Loading reference audio: {options.RefAudio}");
        var refAudio = Qwen3TTSAudioPreprocessor.LoadAndResample(
            options.RefAudio,
            config.SpeakerEncoder.SampleRate);
        Console.WriteLine($"Reference audio: {refAudio.Length} samples @ {config.SpeakerEncoder.SampleRate}Hz");
        Console.WriteLine($"Duration: {refAudio.Length / (float)config.SpeakerEncoder.SampleRate:F2}s");

        // Compute mel spectrogram for speaker encoder
        Console.WriteLine("Computing mel spectrogram...");
        var melConfig = config.SpeakerEncoder.ToMelSpecConfig();
        var melSpec = MelSpectrogram.Compute(refAudio, melConfig);
        Console.WriteLine($"Mel shape: [{melSpec.GetLength(0)}, {melSpec.GetLength(1)}]");

        // Transpose mel for ONNX: [n_mels, n_frames] -> [1, n_frames, n_mels]
        var melTensor = TransposeMelForOnnx(melSpec);
        Console.WriteLine($"Mel tensor shape: [1, {melTensor.Dimensions[1]}, {melTensor.Dimensions[2]}]");

        // Get speaker embedding
        Console.WriteLine("Extracting speaker embedding...");
        var speakerInputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("mels", melTensor)
        };
        using var speakerResults = speakerEncoderSession.Run(speakerInputs);
        var speakerEmbedding = speakerResults.First().AsTensor<float>().ToArray();
        Console.WriteLine($"Speaker embedding: {speakerEmbedding.Length} dimensions");

        var providers = new[] { "CUDAExecutionProvider", "CPUExecutionProvider" };
        using var tokenizer = new Tokenizer12HzOnnx(
            options.OnnxDir,
            providers);


        // Encode reference audio to codes (for ICL mode)
        long[,]? refCodes = null;
        if (!options.XVecOnly)
        {
            Console.WriteLine("Encoding reference audio to codes...");
            //refCodes = EncodeAudioToCodes(tokenizerEncodeSession, refAudio);
            refCodes = tokenizer.Encode(
                new List<float[]> { refAudio },
                new List<int> { config.SpeakerEncoder.SampleRate })[0];
            Console.WriteLine($"Reference codes shape: [{refCodes.GetLength(0)}, {refCodes.GetLength(1)}]");
        }

        // Build text prompts
        var inputText = ReadTextArg(options.Text);
        Console.WriteLine($"Input text: \"{inputText}\"");

        var assistantPrompt = PromptBuilder.BuildAssistantText(inputText);
        var inputIds = textTokenizer.Encode(assistantPrompt);
        Console.WriteLine($"Input token count: {inputIds.GetLength(1)}");

        long[,]? refIds = null;
        if (!options.XVecOnly && !string.IsNullOrEmpty(options.RefText))
        {
            var refText = ReadTextArg(options.RefText);
            Console.WriteLine($"Reference text: \"{refText}\"");
            var refPrompt = PromptBuilder.BuildRefText(refText);
            refIds = textTokenizer.Encode(refPrompt);
            Console.WriteLine($"Reference token count: {refIds.GetLength(1)}");
        }

        // Display generation parameters
        Console.WriteLine();
        Console.WriteLine("=== Generation Parameters ===");
        Console.WriteLine($"Mode: {(options.XVecOnly ? "X-Vector Only" : "ICL (In-Context Learning)")}");
        Console.WriteLine($"Language: {options.Language}");
        Console.WriteLine($"Max new tokens: {options.MaxNewTokens}");
        Console.WriteLine($"Seed: {(options.Seed.HasValue ? options.Seed.Value.ToString() : "random")}");
        Console.WriteLine($"EOS token ID: {config.Talker.CodecEosTokenId}");
        Console.WriteLine($"Vocab size: {config.Talker.VocabSize}");
        Console.WriteLine();

        // NOTE: The actual talker inference and code generation would go here.
        // This requires the full OnnxTalker/InputBuilder implementation which uses
        // the embedding sessions (text_project, codec_embed, code_predictor_embed)
        // and the talker sessions (talker_prefill, talker_decode, code_predictor).
        //
        // For a complete implementation, see the existing Qwen3TTS model class in
        // NeuralCodecs.Onnx/Models/Qwen3TTS.cs which handles the full inference pipeline.



        using var talker = new OnnxTalker(
            config.Talker,
            options.OnnxDir,
            options.Device,
            providers);

        var voiceClonePrompt = new VoiceClonePrompt
        {
            RefCode = new List<long[,]> { refCodes },
            RefSpkEmbedding = new List<float[]> { speakerEmbedding },
            XVectorOnlyMode = new List<bool> { options.XVecOnly },
            IclMode = new List<bool> { !options.XVecOnly }
        };


        // Build talker inputs
        var inputs = InputBuilder.BuildTalkerInputsNp(
            config as dynamic,  // Cast to dynamic for interface compatibility
            talker,
            new List<long[,]> { inputIds },
            null,
            refIds != null ? new List<long[,]> { refIds } : null,
            voiceClonePrompt,
            new List<string> { options.Language },
            new List<string> { null! },
            false);

        var talkerCfg = config.Talker;
        int eosTokenId = talkerCfg.CodecEosTokenId;
        int vocabSize = talkerCfg.VocabSize;
        var suppressTokens = Enumerable.Range(vocabSize - 1024, 1024)
            .Where(i => i != eosTokenId)
            .ToArray();

        var result = talker.GenerateCodes(
                    inputs.InputsEmbeds,
                    inputs.AttentionMask,
                    inputs.TrailingTextHidden,
                    inputs.TtsPadEmbed,
                    options.MaxNewTokens,
                    doSample: true,
                    topK: 50,
                    topP: 1.0f,
                    temperature: 0.9f,
                    repetitionPenalty: 1.05f,
                    eosTokenId: eosTokenId,
                    suppressTokens: suppressTokens,
                    subtalkerDoSample: true,
                    subtalkerTopK: 50,
                    subtalkerTopP: 1.0f,
                    subtalkerTemperature: 0.9f,
                    seed: options.Seed);

        // Decode to audio
        var codesForDecode = new List<long[,]>();
        foreach (var codes in result.Codes)
        {
            Console.WriteLine($"Generated codes shape: [{codes.GetLength(0)}, {codes.GetLength(1)}]");
            if (refCodes != null)
            {
                var combined = CombineCodes(refCodes, codes);
                Console.WriteLine($"Combined with ref codes: [{combined.GetLength(0)}, {combined.GetLength(1)}]");
                codesForDecode.Add(combined);
            }
            else
            {
                codesForDecode.Add(codes);
            }
        }



        Console.WriteLine("Decoding to audio...");
        var (wavs, srOut) = tokenizer.Decode(codesForDecode);
        var outputWav = wavs[0];

        Console.WriteLine($"Decoded audio length: {outputWav.Length} samples at {srOut}Hz = {outputWav.Length / (float)srOut:F2}s");

        // Remove reference portion if present
        if (refCodes != null)
        {
            int refLen = refCodes.GetLength(0);
            int totalLen = codesForDecode[0].GetLength(0);
            if (totalLen > 0)
            {
                int cut = (int)((long)refLen * outputWav.Length / totalLen);
                Console.WriteLine($"Removing reference audio: {cut} samples ({cut / (float)srOut:F2}s)");
                outputWav = outputWav.Skip(cut).ToArray();
                Console.WriteLine($"Final audio length: {outputWav.Length} samples ({outputWav.Length / (float)srOut:F2}s)");
            }
        }

        // Save output WAV
        Qwen3TTSAudioPreprocessor.SaveWavPcm16("Q3TTS_local_output", refAudio, config.SpeakerEncoder.SampleRate);
        Console.WriteLine($"Saved reference audio (resampled): Q3TTS_local_output.wav");

        // Demo: Save a test output using the audio preprocessor
        //var demoOutput = Path.Combine(Path.GetDirectoryName(options.Out) ?? ".", "preprocessing_demo.wav");
        //Qwen3TTSAudioPreprocessor.SaveWavPcm16(demoOutput, refAudio, config.SpeakerEncoder.SampleRate);
        //Console.WriteLine($"Saved preprocessing demo (resampled ref audio): {demoOutput}");
    }

    /// <summary>
    /// Encodes audio waveform to codec codes using tokenizer12hz_encode.onnx.
    /// </summary>
    private static long[,] EncodeAudioToCodes(InferenceSession session, float[] audio)
    {
        // Prepare input tensors
        var inputValues = new DenseTensor<float>(new[] { 1, audio.Length });
        for (int i = 0; i < audio.Length; i++)
            inputValues[0, i] = audio[i];

        var paddingMask = new DenseTensor<long>(new[] { 1, audio.Length });
        for (int i = 0; i < audio.Length; i++)
            paddingMask[0, i] = 1;

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_values", inputValues),
            NamedOnnxValue.CreateFromTensor("padding_mask", paddingMask)
        };

        using var results = session.Run(inputs);
        var codesTensor = results.First().AsTensor<long>();

        // Shape: [batch, time, num_codebooks] -> extract [time, num_codebooks]
        var dims = codesTensor.Dimensions.ToArray();
        var codes = new long[dims[1], dims[2]];
        for (int t = 0; t < dims[1]; t++)
        {
            for (int c = 0; c < dims[2]; c++)
            {
                codes[t, c] = codesTensor[0, t, c];
            }
        }

        return codes;
    }

    /// <summary>
    /// Transposes mel spectrogram from [n_mels, n_frames] to [1, n_frames, n_mels] for ONNX.
    /// </summary>
    private static DenseTensor<float> TransposeMelForOnnx(float[,] mel)
    {
        int nMels = mel.GetLength(0);
        int nFrames = mel.GetLength(1);

        var tensor = new DenseTensor<float>(new[] { 1, nFrames, nMels });
        for (int f = 0; f < nFrames; f++)
        {
            for (int m = 0; m < nMels; m++)
            {
                tensor[0, f, m] = mel[m, f];
            }
        }

        return tensor;
    }

    /// <summary>
    /// Combines reference codes with generated codes.
    /// </summary>
    private static long[,] CombineCodes(long[,] refCodes, long[,] genCodes)
    {
        int refLen = refCodes.GetLength(0);
        int genLen = genCodes.GetLength(0);
        int numCodebooks = refCodes.GetLength(1);

        var combined = new long[refLen + genLen, numCodebooks];

        for (int t = 0; t < refLen; t++)
            for (int c = 0; c < numCodebooks; c++)
                combined[t, c] = refCodes[t, c];

        for (int t = 0; t < genLen; t++)
            for (int c = 0; c < numCodebooks; c++)
                combined[refLen + t, c] = genCodes[t, c];

        return combined;
    }

    /// <summary>
    /// Reads text from file if path exists, otherwise returns the string directly.
    /// </summary>
    private static string ReadTextArg(string textOrPath)
    {
        if (File.Exists(textOrPath))
            return File.ReadAllText(textOrPath).Trim();
        return textOrPath;
    }

    /// <summary>
    /// Parses command line arguments.
    /// </summary>
    private static Options ParseArgs(string[] args)
    {
        var opts = new Options();

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--onnx-dir":
                    opts.OnnxDir = args[++i];
                    break;
                case "--model-dir":
                    opts.ModelDir = args[++i];
                    break;
                case "--ref-audio":
                    opts.RefAudio = args[++i];
                    break;
                case "--ref-text":
                    opts.RefText = args[++i];
                    break;
                case "--text":
                    opts.Text = args[++i];
                    break;
                case "--out":
                    opts.Out = args[++i];
                    break;
                case "--language":
                    opts.Language = args[++i];
                    break;
                case "--xvec-only":
                    opts.XVecOnly = true;
                    break;
                case "--device":
                    opts.Device = args[++i];
                    break;
                case "--max-new-tokens":
                    opts.MaxNewTokens = int.Parse(args[++i]);
                    break;
                case "--seed":
                    opts.Seed = int.Parse(args[++i]);
                    break;
                case "--help":
                case "-h":
                    PrintHelp();
                    Environment.Exit(0);
                    break;
            }
        }

        return opts;
    }

    private static void PrintHelp()
    {
        Console.WriteLine("Qwen3-TTS Managed C# Example");
        Console.WriteLine();
        Console.WriteLine("Usage: Qwen3TTSManagedExample [options]");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  --onnx-dir <path>       Path to ONNX model files");
        Console.WriteLine("  --model-dir <path>      Path to model config (vocab.json, merges.txt, config.json)");
        Console.WriteLine("  --ref-audio <path>      Path to reference audio WAV file");
        Console.WriteLine("  --ref-text <text|path>  Reference audio transcript (for ICL mode)");
        Console.WriteLine("  --text <text|path>      Text to synthesize");
        Console.WriteLine("  --out <path>            Output WAV file path");
        Console.WriteLine("  --language <code>       Language code (default: auto)");
        Console.WriteLine("  --xvec-only             Use X-Vector only mode (no ICL)");
        Console.WriteLine("  --device <cpu|cuda>     Execution provider");
        Console.WriteLine("  --max-new-tokens <n>    Maximum tokens to generate");
        Console.WriteLine("  --seed <n>              Random seed for reproducibility");
        Console.WriteLine("  -h, --help              Show this help message");
    }

    private class Options
    {
        public string OnnxDir { get; set; } = @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\onnx_kv_06b";
        public string ModelDir { get; set; } = @"models\Qwen3-TTS\Qwen3-TTS-ONNX-DLL\models\Qwen3-TTS-12Hz-0.6B-Base";
        public string RefAudio { get; set; } = @"repos\neutts-air\samples\dave.wav";
        public string RefText { get; set; } = @"repos\neutts-air\samples\dave.txt";
        public string Text { get; set; } = "Hello world, this is Qwen 3 speaking.";
        public string Out { get; set; } = "qwen3_tts_managed.wav";
        public string Language { get; set; } = "auto";
        public bool XVecOnly { get; set; } = false;
        public string? Device { get; set; } = null;
        public int MaxNewTokens { get; set; } = 1024;
        public int? Seed { get; set; } = null;
    }
}
