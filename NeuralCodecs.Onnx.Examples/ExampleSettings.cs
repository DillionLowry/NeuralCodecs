using Microsoft.Extensions.Configuration;
using System;
using System.Collections.Generic;
using System.IO;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Strongly-typed view of appsettings.json for the example project. All model, sample and
/// reference-file locations used by the examples live here instead of being hardcoded.
///
/// Configuration sources (later sources override earlier ones):
///   1. appsettings.json        - shipped defaults, copied next to the executable
///   2. appsettings.local.json  - optional, machine-specific overrides (git-ignored)
/// </summary>
public sealed class ExampleSettings
{
    private static readonly Lazy<ExampleSettings> _current = new(Load);

    /// <summary>The settings loaded from appsettings.json (and appsettings.local.json, if present).</summary>
    public static ExampleSettings Current => _current.Value;

    public AudioSettings Audio { get; set; } = new();
    public ChatterboxSettings Chatterbox { get; set; } = new();
    public OuteTtsSettings OuteTts { get; set; } = new();
    public Maya1Settings Maya1 { get; set; } = new();
    public NeuTtsSettings NeuTts { get; set; } = new();
    public ParakeetSettings Parakeet { get; set; } = new();
    public SupertonicSettings Supertonic { get; set; } = new();
    public DacSettings Dac { get; set; } = new();
    public MimiSettings Mimi { get; set; } = new();
    public NeMoNanoSettings NeMoNano { get; set; } = new();
    public SnacSettings Snac { get; set; } = new();
    public OrpheusSettings Orpheus { get; set; } = new();
    public Qwen3Settings Qwen3 { get; set; } = new();
    public KokoroSettings Kokoro { get; set; } = new();
    public NemotronSettings Nemotron { get; set; } = new();
    public PiperSettings Piper { get; set; } = new();
    public KittenSettings Kitten { get; set; } = new();
    public PocketTtsSettings PocketTts { get; set; } = new();
    public OmniVoiceSettings OmniVoice { get; set; } = new();
    public EspeakSettings Espeak { get; set; } = new();

    /// <summary>Directory of the golden baselines used by the Golden test tier.</summary>
    public string GoldenRoot { get; set; } = "";

    public static ExampleSettings Load()
    {
        var configuration = new ConfigurationBuilder()
            .SetBasePath(AppContext.BaseDirectory)
            .AddJsonFile("appsettings.json", optional: false, reloadOnChange: false)
            .AddJsonFile("appsettings.local.json", optional: true, reloadOnChange: false)
            .Build();

        return configuration.Get<ExampleSettings>() ?? new ExampleSettings();
    }
}

public sealed class AudioSettings
{
    /// <summary>Generic input clip used by the codec round-trip examples (DAC, Mimi).</summary>
    public string InputPath { get; set; } = "input.wav";

    /// <summary>Clean speech sample used by the Mimi comparison and NeMo Nano examples.</summary>
    public string SpeechSamplePath { get; set; } = "";
}

public sealed class ChatterboxSettings
{
    /// <summary>Directory used by the basic / cloning / streaming Chatterbox examples.</summary>
    public string ModelDirectory { get; set; } = "";

    /// <summary>Chatterbox ONNX model used by the validation examples.</summary>
    public string OnnxModelDirectory { get; set; } = "";

    /// <summary>tokenizer.json used by the tokenizer tests.</summary>
    public string TokenizerPath { get; set; } = "";

    /// <summary>Standard Chatterbox model (Chatterbox vs. Turbo examples).</summary>
    public string StandardModelDirectory { get; set; } = "";

    /// <summary>Chatterbox Turbo model.</summary>
    public string TurboModelDirectory { get; set; } = "";

    /// <summary>Default reference voice used for synthesis and cloning.</summary>
    public string DefaultVoicePath { get; set; } = "";
}

public sealed class OuteTtsSettings
{
    /// <summary>Directory that contains the OuteTTS model and the DAC decoder model folders.</summary>
    public string ModelsRoot { get; set; } = "";

    /// <summary>OuteTTS language-model directory.</summary>
    public string ModelDirectory { get; set; } = "";

    /// <summary>DAC decoder (decoder_model.onnx) used to turn codes into audio.</summary>
    public string DacDecoderPath { get; set; } = "";

    /// <summary>Speaker profile JSON used by the custom speaker example. When the file is missing, the example saves and loads the built-in profile.</summary>
    public string SpeakerPath { get; set; } = "";

    /// <summary>Output directory for the batch example.</summary>
    public string OutputDirectory { get; set; } = "output";
}

public sealed class Maya1Settings
{
    /// <summary>Default Maya1 GenAI model directory.</summary>
    public string ModelDirectory { get; set; } = "";

    /// <summary>INT4 Maya1 GenAI model directory.</summary>
    public string Int4ModelDirectory { get; set; } = "";

    /// <summary>Optimized model directory used by the performance tests.</summary>
    public string PerformanceModelDirectory { get; set; } = "";

    /// <summary>SNAC decoder (decoder_model.onnx) used to turn tokens into audio.</summary>
    public string SnacDecoderPath { get; set; } = "";

    /// <summary>Model variants compared by the multi-model example.</summary>
    public List<string> CandidateModelDirectories { get; set; } = new();
}

public sealed class NeuTtsSettings
{
    /// <summary>Default NeuTTS model directory.</summary>
    public string ModelDirectory { get; set; } = "";

    /// <summary>NeuTTS bf16 GenAI model directory. Needs CUDA.</summary>
    public string Bf16ModelDirectory { get; set; } = "";

    /// <summary>NeuCodec decoder model.</summary>
    public string CodecModelPath { get; set; } = "";

    /// <summary>Reference codes JSON used for voice cloning.</summary>
    public string ReferenceCodesPath { get; set; } = "";

    /// <summary>Transcript text matching the reference codes.</summary>
    public string ReferenceTextPath { get; set; } = "";

    /// <summary>NeuCodec encoder model, used by the encoder golden tests.</summary>
    public string CodecEncoderPath { get; set; } = "";

    /// <summary>Alternative model directories for side-by-side comparison runs.</summary>
    public List<string> ComparisonModelDirectories { get; set; } = new();
}

public sealed class ParakeetSettings
{
    /// <summary>Parakeet CTC 0.6B model file.</summary>
    public string ModelPath { get; set; } = "";

    /// <summary>Parakeet CTC 1.1B model file.</summary>
    public string LargeModelPath { get; set; } = "";

    /// <summary>Single audio file for the basic transcription example.</summary>
    public string SampleAudioPath { get; set; } = "";

    /// <summary>Audio file used by the streaming / configuration examples.</summary>
    public string TestSampleAudioPath { get; set; } = "";

    /// <summary>Audio files for the batch transcription example.</summary>
    public List<string> BatchAudioPaths { get; set; } = new();
}

public sealed class SupertonicSettings
{
    public string ModelDirectory { get; set; } = "";
    public string MaleVoiceStylePath { get; set; } = "";
    public string FemaleVoiceStylePath { get; set; } = "";
}

public sealed class DacSettings
{
    /// <summary>descript/dac_16khz export directory with encoder_model.onnx and decoder_model.onnx.</summary>
    public string ModelDirectory { get; set; } = "";

    /// <summary>descript/dac_24khz export directory.</summary>
    public string Model24kHzDirectory { get; set; } = "";

    /// <summary>descript/dac_44khz export directory.</summary>
    public string Model44kHzDirectory { get; set; } = "";

    /// <summary>OuteAI/DAC-speech-v1.0 export directory with both encoder and decoder.</summary>
    public string SpeechModelDirectory { get; set; } = "";
}

public sealed class MimiSettings
{
    /// <summary>Directory containing encoder_model.onnx and the decoder variants.</summary>
    public string ModelDirectory { get; set; } = "";

    public string ConfigPath { get; set; } = "";
    public string EncoderPath { get; set; } = "";
    public string DecoderPath { get; set; } = "";
}

public sealed class SnacSettings
{
    public string EncoderPath { get; set; } = "";
    public string DecoderPath { get; set; } = "";
}

public sealed class OrpheusSettings
{
    /// <summary>Orpheus GenAI model directory.</summary>
    public string ModelDirectory { get; set; } = "";

    /// <summary>SNAC decoder (decoder_model.onnx) used to turn tokens into audio.</summary>
    public string SnacDecoderPath { get; set; } = "";
}

public sealed class PiperSettings
{
    public string ModelPath { get; set; } = "";
    public string EspeakDataPath { get; set; } = "";
}

public sealed class KittenSettings
{
    public string ModelRoot { get; set; } = "";
    public string Variant { get; set; } = "Mini";
    public string Voice { get; set; } = "Jasper";
    public string EspeakDataPath { get; set; } = "";

    public string ModelDirectory => Path.Combine(ModelRoot, $"KittenTTS-{Variant}-v0.8-ONNX");
}

public sealed class PocketTtsSettings
{
    /// <summary>Directory containing one ONNX bundle folder per language.</summary>
    public string ModelsDirectory { get; set; } = "";

    /// <summary>24 kHz reference clip used for voice conditioning.</summary>
    public string ReferenceAudioPath { get; set; } = "";
}

public sealed class OmniVoiceSettings
{
    /// <summary>OmniVoice export directory with tokenizer.json and audio_tokenizer. The bidirectional core is read from it, or else from a sibling folder named with a -Bidirectional suffix.</summary>
    public string ModelDirectory { get; set; } = "";
}

public sealed class EspeakSettings
{
    /// <summary>espeak-ng install directory.</summary>
    public string InstallDirectory { get; set; } = "";

    /// <summary>The espeak-ng shared library in <see cref="InstallDirectory"/>.</summary>
    public string LibraryPath => Path.Combine(InstallDirectory,
        OperatingSystem.IsWindows() ? "libespeak-ng.dll" : OperatingSystem.IsMacOS() ? "libespeak-ng.dylib" : "libespeak-ng.so.1");
}

public sealed class NemotronSettings
{
    public string ModelDirectory { get; set; } = "";
}

public sealed class KokoroSettings
{
    public string ModelPath { get; set; } = "";
    public string VoicesPath { get; set; } = "";
    public string Voice { get; set; } = "af_heart";
}

public sealed class Qwen3Settings
{
    /// <summary>Directory containing the Qwen3 ONNX graphs, or empty to select the best downloaded variant.</summary>
    public string OnnxDirectory { get; set; } = "";

    /// <summary>Directory containing config.json and the tokenizer files.</summary>
    public string ModelDirectory { get; set; } = "";

    public string ReferenceAudioPath { get; set; } = "";
    public string ReferenceTextPath { get; set; } = "";

    /// <summary>Folder holding one config folder per model, named Qwen3-TTS-{size}-{type}.</summary>
    public string ModelsRoot { get; set; } = "";

    /// <summary>
    /// Folder holding the output of python_tools/Qwen3/export_qwen3.py as
    /// Qwen3-TTS-12Hz-{size}-{type}-ONNX/{variant}, next to the shared codec folder. Empty means the
    /// neuralcodecs folder in <see cref="ModelsRoot"/>.
    /// </summary>
    public string ExportRoot { get; set; } = "";

    /// <summary>Returns the config folder of a model such as "0.6B-Base".</summary>
    public string ConfigDirectory(string model) => Path.Combine(ModelsRoot, $"Qwen3-TTS-{model}");

    /// <summary>Returns the graph folder of one variant, such as "cpu_fp32", of a model such as "0.6B-Base".</summary>
    public string ExportDirectory(string model, string variant) => Path.Combine(
        string.IsNullOrWhiteSpace(ExportRoot) ? Path.Combine(ModelsRoot, "neuralcodecs") : ExportRoot,
        $"Qwen3-TTS-12Hz-{model}-ONNX", variant);

    /// <summary>Returns the configured ONNX directory, or the best variant for the device.</summary>
    public string ResolveOnnxDirectory(bool gpu) => string.IsNullOrWhiteSpace(OnnxDirectory)
        ? global::NeuralCodecs.Onnx.Models.Qwen3Tts.ResolveOnnxDirectory(
            ModelDirectory, preferGpu: gpu, exportRoot: string.IsNullOrWhiteSpace(ExportRoot) ? null : ExportRoot)
        : OnnxDirectory;
}

public sealed class NeMoNanoSettings
{
    /// <summary>Directory containing encoder.onnx and decoder.onnx.</summary>
    public string ModelDirectory { get; set; } = "";

    /// <summary>nemo-nano-codec-22khz-1.78kbps-12.5fps export directory with encoder.onnx and decoder.onnx.</summary>
    public string Model1_78KbpsDirectory { get; set; } = "";

    /// <summary>nemo-nano-codec-22khz-1.89kbps-21.5fps export directory with encoder.onnx and decoder.onnx.</summary>
    public string Model1_89KbpsDirectory { get; set; } = "";

    public string EncoderPath { get; set; } = "";
    public string DecoderPath { get; set; } = "";

    /// <summary>Standalone decoder used by the decoder-only example.</summary>
    public string StandaloneDecoderPath { get; set; } = "";
}
