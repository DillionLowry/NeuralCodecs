using System.Text.RegularExpressions;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;

namespace NeuralCodecs.Onnx.Hub;

/// <summary>Default sources for every model, used by the <c>NeuralCodecs.Create*Async</c> overloads that download.</summary>
/// <remarks>
/// The repositories and files are read from <c>Hub/model_sources.json</c>, which is embedded in the assembly.
/// Set the <c>NEURALCODECS_MODEL_SOURCES</c> environment variable to a file with the same layout to replace
/// entries by name. The variable is read on first use. Each source selects the files the model reads at the
/// precision NeuralCodecs is tested with, not the whole repository. Sources in the <c>NeuralCodecs</c> namespace
/// are exports made for this library. Check each repository's license before use: several are non-commercial or gated.
/// </remarks>
public static partial class ModelSources
{
    private static readonly Lazy<ModelSourceCatalog> Catalog = new(ModelSourceCatalog.Load);

    /// <summary>Names of the fixed sources, as accepted by <see cref="Get"/>.</summary>
    /// <exception cref="InvalidDataException">The override file is not valid</exception>
    public static IReadOnlyCollection<string> Names => Catalog.Value.Names;

    /// <summary>Gets a fixed source by name, such as <c>Kokoro</c>.</summary>
    /// <param name="name">Name of a property of this class that returns a source</param>
    /// <returns>The source</returns>
    /// <exception cref="ArgumentException">No source has that name</exception>
    /// <exception cref="InvalidDataException">The override file is not valid</exception>
    public static ModelSource Get(string name) => Catalog.Value.Get(name);

    /// <summary>Qwen3 TTS models with a NeuralCodecs export.</summary>
    public static IReadOnlyList<string> Qwen3TtsModels => Catalog.Value.GetTemplate(nameof(Qwen3Tts)).AllowedValues("model");

    /// <summary>Variants of each Qwen3 TTS export. <c>cuda_fp16</c> needs CUDA.</summary>
    public static IReadOnlyList<string> Qwen3TtsVariants => Catalog.Value.GetTemplate(nameof(Qwen3Tts)).AllowedValues("variant");

    // Text to speech

    /// <summary>Chatterbox, fp32 graphs and the default voice. MIT.</summary>
    public static ModelSource Chatterbox => Get(nameof(Chatterbox));

    /// <summary>Chatterbox Turbo, fp32 graphs. MIT. It has no default voice, so set a target voice.</summary>
    public static ModelSource ChatterboxTurbo => Get(nameof(ChatterboxTurbo));

    /// <summary>KittenTTS Nano 0.8. Apache-2.0.</summary>
    public static ModelSource KittenTtsNano => Get(nameof(KittenTtsNano));

    /// <summary>KittenTTS Micro 0.8. Apache-2.0.</summary>
    public static ModelSource KittenTtsMicro => Get(nameof(KittenTtsMicro));

    /// <summary>KittenTTS Mini 0.8. Apache-2.0.</summary>
    public static ModelSource KittenTtsMini => Get(nameof(KittenTtsMini));

    /// <summary>Kokoro 82M v1.0, fp32 model and all voices. Apache-2.0.</summary>
    public static ModelSource Kokoro => Get(nameof(Kokoro));

    /// <summary>Maya1 GenAI fp16 export for CUDA. Apache-2.0.</summary>
    public static ModelSource Maya1 => Get(nameof(Maya1));

    /// <summary>NeuTTS Air GenAI fp32 export. Apache-2.0.</summary>
    public static ModelSource NeuTts => Get(nameof(NeuTts));

    /// <summary>NeuTTS Air GenAI bf16 export, CUDA only and about 1.45 times faster. Apache-2.0.</summary>
    public static ModelSource NeuTtsBf16 => Get(nameof(NeuTtsBf16));

    /// <summary>OmniVoice with the fp32 bidirectional core and the Higgs audio tokenizer. Weights CC-BY-NC, non-commercial.</summary>
    public static ModelSource OmniVoice => Get(nameof(OmniVoice));

    /// <summary>OmniVoice with the fp16 core, about 25% faster on CUDA. Weights CC-BY-NC, non-commercial.</summary>
    public static ModelSource OmniVoiceFp16 => Get(nameof(OmniVoiceFp16));

    /// <summary>
    /// Orpheus 3B 0.1 fine-tuned, fp16 for CUDA. Apache-2.0 with the Llama 3.2 license. The repository has no
    /// GenAI config, so <c>CreateOrpheusAsync</c> adds the library's tested <c>genai_config.json</c>.
    /// </summary>
    public static ModelSource Orpheus => Get(nameof(Orpheus));

    /// <summary>
    /// OuteTTS 1.0 1B, fp16 for CUDA. CC-BY-NC-SA-4.0, non-commercial. The repository has no GenAI config, so
    /// <c>CreateOuteTtsAsync</c> adds the library's tested <c>genai_config.json</c>.
    /// </summary>
    public static ModelSource OuteTts => Get(nameof(OuteTts));

    /// <summary>Piper <c>en_US-lessac-medium</c> voice.</summary>
    public static ModelSource Piper => Get(nameof(Piper));

    /// <summary>Supertonic graphs, configs and voice styles. OpenRAIL, with use restrictions.</summary>
    public static ModelSource Supertonic => Get(nameof(Supertonic));

    // Speech recognition

    /// <summary>Parakeet CTC 0.6B, fp32. CC-BY-4.0.</summary>
    public static ModelSource ParakeetCtc => Get(nameof(ParakeetCtc));

    /// <summary>Nemotron 3.5 streaming ASR 0.6B, int4. NVIDIA Open Model License.</summary>
    public static ModelSource Nemotron => Get(nameof(Nemotron));

    // Codecs

    /// <summary>DAC 16 kHz. MIT.</summary>
    public static ModelSource Dac16kHz => Get(nameof(Dac16kHz));

    /// <summary>DAC 24 kHz. MIT.</summary>
    public static ModelSource Dac24kHz => Get(nameof(Dac24kHz));

    /// <summary>DAC 44.1 kHz. MIT.</summary>
    public static ModelSource Dac44kHz => Get(nameof(Dac44kHz));

    /// <summary>DAC speech codec used by OuteTTS, with its encoder for speaker profiles. CDLA-Permissive-2.0.</summary>
    public static ModelSource DacSpeech => Get(nameof(DacSpeech));

    /// <summary>SNAC 24 kHz, used by Orpheus and Maya1. MIT.</summary>
    public static ModelSource Snac24kHz => Get(nameof(Snac24kHz));

    /// <summary>SNAC 32 kHz. MIT.</summary>
    public static ModelSource Snac32kHz => Get(nameof(Snac32kHz));

    /// <summary>SNAC 44 kHz. MIT.</summary>
    public static ModelSource Snac44kHz => Get(nameof(Snac44kHz));

    /// <summary>Mimi. CC-BY-4.0.</summary>
    public static ModelSource Mimi => Get(nameof(Mimi));

    /// <summary>NeMo Nano codec 22 kHz, 0.6 kbps, 12.5 fps. NVIDIA Open Model License.</summary>
    public static ModelSource NeMoNano0_6Kbps => Get(nameof(NeMoNano0_6Kbps));

    /// <summary>NeMo Nano codec 22 kHz, 1.78 kbps, 12.5 fps. NVIDIA Open Model License.</summary>
    public static ModelSource NeMoNano1_78Kbps => Get(nameof(NeMoNano1_78Kbps));

    /// <summary>NeMo Nano codec 22 kHz, 1.89 kbps, 21.5 fps. NVIDIA Open Model License.</summary>
    public static ModelSource NeMoNano1_89Kbps => Get(nameof(NeMoNano1_89Kbps));

    /// <summary>NeuCodec int8 decoder. Apache-2.0. Gated: accept its terms on Hugging Face and log in with <c>hf auth login</c>.</summary>
    public static ModelSource NeuCodecDecoder => Get(nameof(NeuCodecDecoder));

    /// <summary>NeuCodec fp32 decoder. Apache-2.0. Gated: accept its terms on Hugging Face and log in with <c>hf auth login</c>.</summary>
    public static ModelSource NeuCodecDecoderFp32 => Get(nameof(NeuCodecDecoderFp32));

    /// <summary>NeuCodec encoder. Apache-2.0.</summary>
    public static ModelSource NeuCodecEncoder => Get(nameof(NeuCodecEncoder));

    /// <summary>Higgs audio tokenizer graphs from the OmniVoice export. Boson Higgs Audio 2 Community License.</summary>
    public static ModelSource HiggsAudioCodec => Get(nameof(HiggsAudioCodec));

    /// <summary>Shared Qwen3 TTS codec with <c>codec_encoder.onnx</c> and <c>vocoder.onnx</c>. Apache-2.0.</summary>
    public static ModelSource Qwen3TtsCodec => Get(nameof(Qwen3TtsCodec));

    /// <summary>Gets a Qwen3 TTS export variant. Apache-2.0.</summary>
    /// <param name="model">One of <see cref="Qwen3TtsModels"/></param>
    /// <param name="variant">One of <see cref="Qwen3TtsVariants"/></param>
    /// <returns>The source of the variant's folder</returns>
    /// <exception cref="ArgumentException">The model or variant is unknown</exception>
    public static ModelSource Qwen3Tts(string model = "0.6B-Base", string variant = "cpu_fp32")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(model);
        ArgumentException.ThrowIfNullOrWhiteSpace(variant);
        return Catalog.Value.GetTemplate(nameof(Qwen3Tts)).Create(new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["model"] = model,
            ["variant"] = variant,
        });
    }

    /// <summary>Gets a Piper voice. Each voice carries the license of its dataset, listed in its model card.</summary>
    /// <param name="voice">Voice name of the form <c>{language}_{REGION}-{name}-{quality}</c>, such as <c>en_GB-alba-medium</c></param>
    /// <returns>The source of the voice's model and config</returns>
    /// <exception cref="ArgumentException">The name does not have that form</exception>
    public static ModelSource PiperVoice(string voice)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(voice);
        var first = voice.IndexOf('-', StringComparison.Ordinal);
        var last = voice.LastIndexOf('-');
        var locale = first > 0 ? voice[..first] : "";
        var underscore = locale.IndexOf('_', StringComparison.Ordinal);
        if (first <= 0 || last <= first + 1 || last == voice.Length - 1 || underscore <= 0 || voice.Contains('/'))
            throw new ArgumentException($"'{voice}' is not a Piper voice name of the form en_US-lessac-medium.", nameof(voice));

        return Catalog.Value.GetTemplate(nameof(PiperVoice)).Create(new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["family"] = locale[..underscore],
            ["locale"] = locale,
            ["speaker"] = voice[(first + 1)..last],
            ["quality"] = voice[(last + 1)..],
            ["voice"] = voice,
        });
    }

    /// <summary>Gets one PocketTTS language bundle. CC-BY-4.0.</summary>
    /// <param name="language">Bundle folder name, such as <c>english_2026-04</c>, <c>french_24l</c> or <c>german</c></param>
    /// <param name="precision">Graphs to download: <see cref="ModelPrecision.Int8"/> or <see cref="ModelPrecision.Fp32"/></param>
    /// <returns>The source of the bundle</returns>
    /// <exception cref="ArgumentException">The language is empty or holds a path separator</exception>
    /// <exception cref="ArgumentOutOfRangeException">The precision is not Int8 or Fp32</exception>
    public static ModelSource PocketTts(string language = Models.PocketTts.DefaultLanguage, ModelPrecision precision = ModelPrecision.Int8)
    {
        var bundle = PocketTtsBundleName(language);
        var suffix = precision switch
        {
            ModelPrecision.Int8 => "_int8",
            ModelPrecision.Fp32 => "",
            _ => throw new ArgumentOutOfRangeException(nameof(precision), precision, "PocketTTS supports Int8 and Fp32."),
        };

        return Catalog.Value.GetTemplate(nameof(PocketTts)).Create(new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["language"] = bundle,
            ["suffix"] = suffix,
        });
    }

    /// <summary>Gets the predefined voices of one PocketTTS language from the public <c>kyutai/pocket-tts-without-voice-cloning</c>. CC-BY-4.0.</summary>
    /// <param name="language">Bundle folder name, such as <c>english_2026-04</c></param>
    /// <returns>The source of the language's voice embeddings</returns>
    /// <exception cref="ArgumentException">The language is empty or holds a path separator</exception>
    public static ModelSource PocketTtsVoices(string language = Models.PocketTts.DefaultLanguage) =>
        Catalog.Value.GetTemplate(nameof(PocketTtsVoices)).Create(new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["language"] = PocketTtsBundleName(language),
        });

    /// <summary>Checks a bundle name. Names end in a date written yyyy-mm, and PocketTts also accepts yyyy_mm, so it is mapped the same way.</summary>
    private static string PocketTtsBundleName(string language)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(language);
        if (language.Contains('/') || language.Contains('\\') || language.Contains('*') || language.Contains('?') || language.Contains(".."))
            throw new ArgumentException($"'{language}' is not a PocketTTS bundle name.", nameof(language));
        return BundleDateSuffix().Replace(language, "_$1-$2");
    }

    [GeneratedRegex(@"_(\d{4})_(\d{2})(?!\d)", RegexOptions.CultureInvariant, 1000)]
    private static partial Regex BundleDateSuffix();
}
