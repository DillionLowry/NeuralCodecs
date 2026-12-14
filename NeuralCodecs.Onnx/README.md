# NeuralCodecs.Onnx guide

This guide covers model files, runtime options, each model, codecs, audio utilities, errors and performance. Installation, platform support, espeak-ng, a quick start and each model's verification are in the [main README](https://github.com/DillionLowry/NeuralCodecs/blob/main/README.md).

- [Models](#models)
- [Setup](#setup)
- [Runtime options](#runtime-options)
- [Text to speech](#text-to-speech)
- [TTS model notes](#tts-model-notes)
- [Speech recognition](#speech-recognition)
- [Audio codecs](#audio-codecs)
- [Audio utilities](#audio-utilities)
- [Errors, threading and disposal](#errors-threading-and-disposal)
- [Performance](#performance)
- [Examples and tests](#examples-and-tests)
- [More documentation](#more-documentation)

## Models

| Category | Models |
|---|---|
| Text to speech | Chatterbox (Standard and Turbo), KittenTTS 0.8, Kokoro, Maya1, NeuTTS, OmniVoice, Orpheus, OuteTTS, Piper, PocketTTS, Qwen3 TTS, Supertonic |
| Speech to text | Parakeet CTC, Nemotron streaming |
| Audio codecs | DAC, SNAC, Mimi, NeMo Nano, NeuCodec, Higgs (used by OmniVoice) |

Model classes are in `NeuralCodecs.Onnx.Models`. Shared result types and interfaces such as `AudioResult` and `ITextToSpeech` are in `NeuralCodecs.Core`. The verification of each model is listed in the [main README](https://github.com/DillionLowry/NeuralCodecs/blob/main/README.md#supported-models).

## Setup

To build from source, reference the runtime project that matches your target instead of a package:

```xml
<ProjectReference Include="..\NeuralCodecs.Onnx.GPU.Windows\NeuralCodecs.Onnx.GPU.Windows.csproj" />
```

The other runtime projects are `NeuralCodecs.Onnx.CPU` and `NeuralCodecs.Onnx.GPU.Linux`.

Without cuDNN the CUDA sessions still load, but the first convolution fails with `RequireCudnnHandle ... cuDNN is unavailable or disabled`. GenAI text generation does not need cuDNN, so Maya1 or NeuTTS can generate tokens and then fail in the audio decoder.

### Model files

Model files are not included in the packages, and each model has its own license, listed on its source repository. The `OnnxModels` factories download them on first use (see [Downloading models](#downloading-models)). You can also download them from the sources below and pass the folder or files to a `Load` factory or the model's constructor.

| Model | Source | What to load |
|---|---|---|
| Chatterbox | [onnx-community/chatterbox-ONNX](https://huggingface.co/onnx-community/chatterbox-ONNX) | Export root holding `tokenizer.json` and an `onnx/` folder with `speech_encoder`, `embed_tokens`, `language_model` and `conditional_decoder` |
| Chatterbox Turbo | [ResembleAI/chatterbox-turbo-ONNX](https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX) | Same layout as Chatterbox |
| KittenTTS 0.8 | [onnx-community/KittenTTS-Nano-v0.8-ONNX](https://huggingface.co/onnx-community/KittenTTS-Nano-v0.8-ONNX), [Micro](https://huggingface.co/onnx-community/KittenTTS-Micro-v0.8-ONNX), [Mini](https://huggingface.co/onnx-community/KittenTTS-Mini-v0.8-ONNX) | Folder with `kitten_config.json`, `voices.npz` and the ONNX model, plus the espeak-ng directory |
| Kokoro | [onnx-community/Kokoro-82M-v1.0-ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) | Model `.onnx` file and a voices folder or archive. Tested with the fp32 model |
| Maya1 | [NeuralCodecs/maya1-ONNX](https://huggingface.co/NeuralCodecs/maya1-ONNX) | GenAI model directory and a SNAC 24 kHz decoder file |
| NeuTTS | [NeuralCodecs/neutts-air-ONNX](https://huggingface.co/NeuralCodecs/neutts-air-ONNX) (fp32) or [NeuralCodecs/neutts-air-bf16-ONNX](https://huggingface.co/NeuralCodecs/neutts-air-bf16-ONNX). [neuphonic/neutts-air-onnx](https://huggingface.co/neuphonic/neutts-air-onnx) also works | GenAI model directory (fp32, or bf16 on CUDA) and a NeuCodec decoder file |
| OmniVoice | [NeuralCodecs/OmniVoice-ONNX](https://huggingface.co/NeuralCodecs/OmniVoice-ONNX) | Directory with `tokenizer.json`, `audio_tokenizer/` and `omnivoice_core.onnx`. The fp16 core is in its `fp16/` folder |
| Orpheus | [onnx-community/orpheus-3b-0.1-ft-ONNX](https://huggingface.co/onnx-community/orpheus-3b-0.1-ft-ONNX) (files from 2026-02-22 or later) plus a [genai_config.json](Docs/GenAIConfigs/README.md) | GenAI model directory and a SNAC 24 kHz decoder file |
| OuteTTS | [NeuralCodecs/Llama-OuteTTS-1.0-1B-ONNX](https://huggingface.co/NeuralCodecs/Llama-OuteTTS-1.0-1B-ONNX) and [OuteAI/DAC-speech-v1.0-ONNX](https://huggingface.co/OuteAI/DAC-speech-v1.0-ONNX) | GenAI model directory and a DAC speech decoder file. Add the DAC encoder to create speaker profiles |
| Piper | Any voice from [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) | Voice `.onnx`, its JSON (defaults to the model path plus `.json`) and the espeak-ng directory |
| PocketTTS | The `onnx/` folder of [KevinAHM/pocket-tts-onnx](https://huggingface.co/KevinAHM/pocket-tts-onnx). Predefined voices are in `languages/{bundle}/embeddings` of [kyutai/pocket-tts-without-voice-cloning](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) | A bundle directory, or a directory with one folder per language |
| Qwen3 TTS | `NeuralCodecs/Qwen3-TTS-12Hz-{0.6B\|1.7B}-{Base\|CustomVoice\|VoiceDesign}-ONNX` and [NeuralCodecs/Qwen3-TTS-12Hz-Codec-ONNX](https://huggingface.co/NeuralCodecs/Qwen3-TTS-12Hz-Codec-ONNX) on [Hugging Face](https://huggingface.co/NeuralCodecs) | An export variant directory, which holds `config.json` and the tokenizer files. See [Qwen3 TTS details](Docs/Qwen3TTS.md#neuralcodecs-export) |
| Supertonic | The `onnx/` and `voice_styles/` folders of [supertone-oss-archive/supertonic](https://huggingface.co/supertone-oss-archive/supertonic) or [supertone-oss-archive/supertonic-3](https://huggingface.co/supertone-oss-archive/supertonic-3) | Directory with the four ONNX graphs and their config files. Voice styles are read from `voice_styles/` inside or beside it |
| Parakeet CTC | [onnx-community/parakeet-ctc-0.6b-ONNX](https://huggingface.co/onnx-community/parakeet-ctc-0.6b-ONNX) | `model.onnx`, with `tokenizer.json` beside it or in its parent folder |
| Nemotron streaming | [onnx-community/nemotron-3.5-asr-streaming-0.6b-onnx-int4](https://huggingface.co/onnx-community/nemotron-3.5-asr-streaming-0.6b-onnx-int4) | GenAI model directory |
| DAC | [onnx-community/dac_16khz-ONNX](https://huggingface.co/onnx-community/dac_16khz-ONNX), [dac_24khz-ONNX](https://huggingface.co/onnx-community/dac_24khz-ONNX), [dac_44khz-ONNX](https://huggingface.co/onnx-community/dac_44khz-ONNX) | Encoder and decoder files, or a directory holding them directly or in `onnx/`. A decoder file alone loads a decoder-only codec |
| SNAC | [onnx-community/snac_24khz-ONNX](https://huggingface.co/onnx-community/snac_24khz-ONNX) | Same as DAC |
| Mimi | [onnx-community/kyutai-mimi-ONNX](https://huggingface.co/onnx-community/kyutai-mimi-ONNX) | Same as DAC |
| NeMo Nano | [NeuralCodecs/nemo-nano-codec-22khz-0.6kbps-12.5fps-ONNX](https://huggingface.co/NeuralCodecs/nemo-nano-codec-22khz-0.6kbps-12.5fps-ONNX), [1.78kbps-12.5fps](https://huggingface.co/NeuralCodecs/nemo-nano-codec-22khz-1.78kbps-12.5fps-ONNX), [1.89kbps-21.5fps](https://huggingface.co/NeuralCodecs/nemo-nano-codec-22khz-1.89kbps-21.5fps-ONNX) | Same as DAC |
| NeuCodec | Decoder: [neuphonic/neucodec-onnx-decoder-int8](https://huggingface.co/neuphonic/neucodec-onnx-decoder-int8) (gated, accept the terms first) or [neuphonic/neucodec-onnx-decoder](https://huggingface.co/neuphonic/neucodec-onnx-decoder). Encoder: [NeuralCodecs/neucodec-encoder-ONNX](https://huggingface.co/NeuralCodecs/neucodec-encoder-ONNX) | Encoder and decoder files or directories. The encoder is optional |
| HiggsAudioCodec | The `audio_tokenizer/` folder of the OmniVoice export | Directory with `acoustic_encoder.onnx`, `semantic_encoder.onnx`, `quantizer_encoder.onnx` and `higgs_decoder.onnx` |

Notes on the tested files:

- **Maya1** uses the fp16 export built by `export_maya1_to_genai.py` in [OnnxTools](https://github.com/DillionLowry/OnnxTools/tree/main/Maya1).
- **OmniVoice** needs a bidirectional core, made by `export_omnivoice_core.py` in [OnnxTools](https://github.com/DillionLowry/OnnxTools/tree/main/OmniVoice). A causal `llm_decoder.onnx` export does not work. The core is loaded from the model directory, or from `{modelDirectory}-Bidirectional` when the model directory has none. Pass `coreDirectory` to use another core, such as the fp16 one (`Path.Combine(dir, "fp16")`), which is about 25% faster on CUDA.
- **NeuTTS** exports are built by `export_neutts_to_genai.py` in [OnnxTools](https://github.com/DillionLowry/OnnxTools/tree/main/NeuTTS). bf16 is about 1.45x faster than fp32 and runs on CUDA only. The official [neutts-air-onnx](https://huggingface.co/neuphonic/neutts-air-onnx) gives the same greedy output but runs half as fast on CUDA.
- **Orpheus and OuteTTS** need a `genai_config.json`. The factories write one when the download has none. The Orpheus repository has none, so for a manual download copy the matching file from [GenAIConfigs](Docs/GenAIConfigs/README.md) into the folder. The OuteTTS download from NeuralCodecs includes it. The OuteTTS 1B weights are CC-BY-NC-SA-4.0 (non-commercial). The Apache-2.0 0.6B model has not been tested.

### Downloading models

Each model has a factory on the static `OnnxModels` class (namespace `NeuralCodecs.Onnx`) that downloads its files from Hugging Face, caches them and loads the model:

```csharp
using NeuralCodecs.Core.Loading;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Hub;
using NeuralCodecs.Onnx;

using var kokoro = await OnnxModels.CreateKokoroAsync();
using var orpheus = await OnnxModels.CreateOrpheusAsync(runtimeOptions: OnnxRuntimeOptions.Cuda());
using var alba = await OnnxModels.CreatePiperAsync(espeakDirectory, ModelSources.PiperVoice("en_GB-alba-medium"));
```

Each `Create` factory takes an optional `ModelSource`: a repository, a revision and the file patterns to download. Null uses the model's default from `ModelSources`, which selects only the files the model reads at the precision NeuralCodecs is tested with. To pick other files, change the patterns, for example `ModelSources.Kokoro with { Files = ["config.json", "tokenizer.json", "onnx/model_fp16.onnx", "voices/*.bin"] }`. In a pattern, `*` and `?` match within one folder and `**` matches across folders.

| Model | Factory | Default source in `ModelSources` |
|---|---|---|
| Chatterbox | `CreateChatterboxAsync` | `Chatterbox`. `ChatterboxTurbo` for Turbo |
| KittenTTS | `CreateKittenTtsAsync(espeakDataPath)` | `KittenTtsMini`. Also `KittenTtsNano` and `KittenTtsMicro` |
| Kokoro | `CreateKokoroAsync` | `Kokoro` (fp32 and all voices) |
| Maya1 | `CreateMaya1Async` | `Maya1` and the SNAC 24 kHz decoder |
| NeuTTS | `CreateNeuTtsAsync` | `NeuTts` (fp32) and `NeuCodecDecoder`. `NeuTtsBf16` for CUDA |
| OmniVoice | `CreateOmniVoiceAsync` | `OmniVoice`. `OmniVoiceFp16` for CUDA |
| Orpheus | `CreateOrpheusAsync` | `Orpheus` (fp16) and the SNAC 24 kHz decoder |
| OuteTTS | `CreateOuteTtsAsync` | `OuteTts` (1B, fp16) and `DacSpeech` |
| Piper | `CreatePiperAsync(espeakDataPath)` | `Piper` (`en_US-lessac-medium`). `PiperVoice(name)` for other voices |
| PocketTTS | `CreatePocketTtsAsync(language, precision)` | `PocketTts(language, precision)` and `PocketTtsVoices(language)` |
| Qwen3 TTS | `CreateQwen3TtsAsync` | `Qwen3Tts("0.6B-Base", variant)` and `Qwen3TtsCodec`. The variant is `cuda_fp16` when CUDA is requested and available, otherwise `cpu_fp32` |
| Supertonic | `CreateSupertonicAsync` | `Supertonic` |
| Parakeet CTC | `CreateParakeetCtcAsync` | `ParakeetCtc` (fp32) |
| Nemotron streaming | `CreateNemotronStreamingAsrAsync` | `Nemotron` (int4) |
| DAC | `CreateDacAsync` | `Dac44kHz`. Also `Dac16kHz`, `Dac24kHz` and `DacSpeech` |
| SNAC | `CreateSnacAsync` | `Snac24kHz`. Also `Snac32kHz` and `Snac44kHz` |
| Mimi | `CreateMimiAsync` | `Mimi` |
| NeMo Nano | `CreateNeMoNanoAsync` | `NeMoNano0_6Kbps`. Also `NeMoNano1_78Kbps` and `NeMoNano1_89Kbps` |
| NeuCodec | `CreateNeuCodecAsync` | `NeuCodecDecoder` (int8). Pass `NeuCodecEncoder` as the encoder source to encode |
| HiggsAudioCodec | `CreateHiggsAudioCodecAsync` | `HiggsAudioCodec` |

To load files you already have, use the matching `Load` factory, such as `LoadKokoroAsync`. It takes the export directory, followed by the eSpeak NG, SNAC, codec or DAC path where the model needs one:

```csharp
using var orpheus = await OnnxModels.LoadOrpheusAsync(orpheusDirectory, snacDirectory, OnnxRuntimeOptions.Cuda());
using var kitten = await OnnxModels.LoadKittenTtsAsync(kittenDirectory, espeakDirectory);
```

Files are cached in `%LOCALAPPDATA%\NeuralCodecs\models` on Windows and `~/.cache/neuralcodecs/models` elsewhere. Files already in the Hugging Face cache load without a second download. Gated repositories need `hf auth login` or `HF_TOKEN`. The cache, offline use, authentication, other hosts and the `ModelHub` API are described in [Model downloads](Docs/ModelDownloads.md).

## Runtime options

Pass `OnnxRuntimeOptions` to a constructor to control how a model runs. **Every model defaults to CPU.**

| Preset | Use |
|---|---|
| `OnnxRuntimeOptions.Cpu` | CPU |
| `OnnxRuntimeOptions.Cuda(deviceIndex)` | CUDA, device 0 by default |
| `OnnxRuntimeOptions.HighPerformanceCpu` | All logical processors, parallel graph execution. Not valid for GenAI models |
| `OnnxRuntimeOptions.LowLatency` | Single-threaded execution |

Unset properties keep the model's defaults, so you can change one value:

```csharp
using NeuralCodecs.Onnx.Config;

var options = OnnxRuntimeOptions.Cuda(1) with { IntraOpNumThreads = 4 };
```

- Always pass CUDA options for `cuda_fp16` and `bf16` exports. On CPU they may fail or run very slowly.
- A CUDA request that cannot be met falls back to CPU with a trace warning, and `OnnxSessionFactory.CpuFallback` (in `NeuralCodecs.Onnx.Runtime`) reports it. For GenAI models `ModelPath` is the model directory:

  ```csharp
  OnnxSessionFactory.CpuFallback += (_, e) => Console.WriteLine($"{e.ModelPath}: {e.Message}");
  ```

- `ExecutionProviderName` selects another provider. See [Other execution providers](#other-execution-providers).
- Thread spinning is off by default because it slows models that have several sessions.
- A CUDA `device_id` in `ProviderOptions` that conflicts with `Device` is rejected.
- `ProviderOptions` passes CUDA provider settings through to ONNX Runtime and GenAI. To bound the GPU memory of each session when several models share a GPU, set `gpu_mem_limit` in bytes and `arena_extend_strategy` to `kSameAsRequested`. A model that does not fit the limit loads on CPU and raises `CpuFallback`.

NeuCodec is fastest on CPU. NeuTTS keeps its NeuCodec decoder on CPU even when its language model runs on CUDA.

### Other execution providers

`NeuralCodecs.Onnx` has no native libraries of its own. Instead of a runtime package, you can reference it together with your own native ONNX Runtime package or build, then select the provider by its ONNX Runtime name with `OnnxRuntimeOptions.ExecutionProviderName`. This route has not been tested.

- The native library must be ONNX Runtime 1.32 or later and include the provider. That rules out the DirectML, OpenVINO and QNN packages on NuGet, which stop at 1.24.
- A named provider does not fall back to CPU. Use `Device` for CUDA.
- `ExecutionProviderName` applies to plain ONNX Runtime sessions. The GenAI models below reject it and need the native ONNX Runtime GenAI 0.20 library.

### GenAI models

Maya1, Orpheus, OuteTTS, NeuTTS and Nemotron run on ONNX Runtime GenAI:

- Unset runtime values come from `genai_config.json`.
- `ExecutionMode`, `OptimizedModelFilePath` and `ExecutionProviderName` are rejected.
- `MaxNewTokens` excludes the prompt. The library converts it to GenAI's `max_length`.
- Shut GenAI down before the process exits, or native teardown can crash. Create `using var oga = new Microsoft.ML.OnnxRuntimeGenAI.OgaHandle();` at the start of the program and dispose your models before it.

## Text to speech

### Common interface

All TTS classes implement `ITextToSpeech<TOptions>`, which extends `ITextToSpeech`. Both provide `Generate` and `GenerateStreamAsync`.

```csharp
using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;

async Task SpeakAsync(ITextToSpeech tts, string text, CancellationToken ct)
{
    await foreach (AudioResult chunk in tts.GenerateStreamAsync(text, ct))
    {
        // chunk.Samples is mono float PCM at chunk.SampleRate.
    }
}
```

Method names follow one pattern across the models:

| Method | Meaning |
|---|---|
| `Generate` | Text to one `AudioResult` |
| `GenerateStreamAsync` | Text to a sequence of `AudioResult` chunks |
| `GenerateBatch`, `GenerateBatchAsync` | Several texts or requests in one call (OmniVoice, Qwen3 TTS, Supertonic), or the batched sentence groups of one text (OuteTTS) |
| `GenerateWithCodes` | Audio together with the codec codes (NeuTTS, Qwen3 TTS) |
| `GenerateTokens`, `GenerateTokenSequences`, `GenerateTokensStreamAsync` | Raw model tokens without decoding (Chatterbox, Maya1, NeuTTS, Orpheus, OuteTTS) |

Type names write acronyms as words, so `OuteTts`, `NeuTts`, `Qwen3Tts`, `ParakeetCtc`, `Dac` and `Snac`.

Options are records with nullable properties. An unset value takes the loaded model's default, which `model.DefaultOptions` reports. This matters for Chatterbox, where Standard and Turbo have different defaults.

```csharp
using NeuralCodecs.Onnx.Models;

var options = new OrpheusGenerationOptions { Voice = OrpheusVoices.Leo, Temperature = 0.7f, Seed = 42 };
```

NeuTTS has no default voice. Calls without a `Voice` throw `InvalidOperationException`.

Models with token sampling (Chatterbox, Maya1, NeuTTS, Orpheus, OuteTTS, Qwen3 TTS) share `Temperature`, `TopK`, `TopP`, `RepetitionPenalty`, `DoSample` and `Seed`. Maya1, Orpheus and OuteTTS also accept `Beams` for beam search, which needs `DoSample = false`.

### Voices and long text

| Model | Rate (Hz) | Voice selection | Default voice | Long text in `Generate` |
|---|---:|---|---|---|
| Chatterbox | 24000 | `TargetVoicePath` (cloning) | `default_voice.wav` in the model folder | Not split. Rejected if the prompt and `MaxNewTokens` cannot fit |
| KittenTTS | 24000 | `Voice` | `expr-voice-5-m` | Split into chunks |
| Kokoro | 24000 | `Voice` | `af_heart`, else first by name | Split at up to 510 phonemes |
| Maya1 | 24000 | `Description` (free text) | Built-in description | Not split. Stops at 1000 tokens (about 12 s) |
| NeuTTS | 24000 | `Voice` (cloning) | None | Split unless `SplitLongText` is false |
| OmniVoice | 24000 | `Voice` (cloning) or `Instruct` | Chosen by the model | Split above an estimated 30 s |
| Orpheus | 24000 | `Voice` | `tara` | Not split. Stops at 2048 tokens |
| OuteTTS | 24000 | `Speaker` (profile) | An English speaker (`OuteTtsSpeakerProfile.Default`) | Not split by default. See `GenerationType` |
| Piper | Per voice | `SpeakerId` | Speaker 0 | Split into sentences |
| PocketTTS | 24000 | `Voice` or `PreparedVoice` | First predefined voice | Split to fit the cache |
| Qwen3 TTS | 24000 | `Voice`, `Speaker` or `Instruct` | Depends on model type | Not split. Stops at 1024 frames (about 82 s) |
| Supertonic | 44100 | `VoiceStyle` or `VoiceStylePath` | `M1.json`, else first style | Split at 300 characters |

Chatterbox, Maya1, NeuTTS, Orpheus, OuteTTS and Qwen3 TTS set `AudioResult.ReachedLengthLimit` and log a trace warning when speech is cut off by a length limit. Check it if you do not split text yourself. When the library splits text, the flag is set if any part was cut off. Token-level methods such as `GenerateTokens` only log the warning.

### Streaming

| Streaming granularity | Models |
|---|---|
| Within an utterance | Maya1, NeuTTS, Orpheus, PocketTTS, Qwen3 TTS |
| Per phoneme batch, chunk or sentence | KittenTTS, Kokoro, Piper, Supertonic |
| Per group of about 300 characters, each generated whole | Chatterbox, OmniVoice, OuteTTS |

- In a stream, `ReachedLengthLimit` is set on the last result, which can be empty.
- Maya1 and Orpheus with beam search return no audio until generation ends.
- The last group can split longer text differently from `Generate`, so the two outputs can differ even with the same seed. OuteTTS streaming ignores `GenerationType`.
- Text, option range and disposal errors are thrown by the call itself. Some Chatterbox and PocketTTS voice errors (unreadable file, input that does not fit the model) only appear during enumeration.

### Seeds

A seed does not guarantee identical samples for every model.

| Model | Behavior |
|---|---|
| KittenTTS, Kokoro | No seed option. KittenTTS output varies between runs |
| Piper | No seed option. Set `NoiseScale` and `NoiseWScale` to 0 for repeatable output |
| Maya1, Orpheus | The SNAC decoder adds random noise, so equal tokens can give different samples |
| NeuTTS | Streamed and one-shot audio have equal length but different samples. Each split part reuses the seed |
| PocketTTS | With int8, samples depend on decoder chunk size, so streaming differs from `Generate`. Use fp32 to match |
| Qwen3 TTS | For non-cloned voices, streaming and `Generate` can produce different codes from one seed |
| Chatterbox | The seed fixes the speech tokens, not the audio, because the decoder draws unseeded noise. Each stream group restarts from the seed |
| OuteTTS | In `Chunked` mode each chunk restarts from the seed |
| OmniVoice, Supertonic | One random source covers all chunks in a call |

## TTS model notes

### Chatterbox

```csharp
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

using var chatterbox = new Chatterbox(@"path\to\chatterbox-turbo-ONNX", OnnxRuntimeOptions.Cuda());
var audio = chatterbox.Generate("Nice to meet you.",
    new ChatterboxGenerationOptions { TargetVoicePath = "reference.wav" });
```

- Standard decodes greedily by default. `Temperature`, `TopK`, `TopP` and `MinP` do nothing until `DoSample = true`. `RepetitionPenalty` always applies.
- `Exaggeration` applies to Standard only. `CfmSteps` needs an export with an `n_timesteps` input, which the published Standard and Turbo exports do not have.
- Turbo ships without `default_voice.wav` in some exports. Set `TargetVoicePath` if the folder has none.
- Only the first 10 s of the reference are used. Turbo normalizes reference loudness to -27 LUFS by default.
- Standard allows at most 4100 new tokens.
- A folder without `config.json` is treated as Standard.

### KittenTTS

- English (en-us) only. Voices are Bella, Jasper, Luna, Bruno, Rosie, Hugo, Kiki and Leo.
- Each voice has a speed prior that multiplies `Speed`.
- Number and abbreviation cleanup is on by default (`CleanText`).

### Kokoro

```csharp
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

using var kokoro = new Kokoro(@"path\to\onnx\model.onnx", @"path\to\voices", runtimeOptions: OnnxRuntimeOptions.Cuda());
var audio = kokoro.Generate("Good morning.", new KokoroGenerationOptions { Voice = "af_heart", Speed = 1.1f });
```

- `Language` follows the first letter of the voice name: `a` en-us, `b` en-gb, `e` es, `f` fr-fr, `h` hi, `i` it, `j` ja, `p` pt-br, `z` cmn. Other names use en-us.
- `Speed` ranges from 0.5 to 2.0. Some exports accept only whole numbers.
- `IsPhonemes` skips phonemization and drops unknown characters.
- A single word over 510 phonemes is cut mid-word. `Trim` also affects pauses between batches.
- `GetVoices()` lists the loaded voices.

### Maya1

- `Description` describes the voice in free text and cannot contain a double quote. Presets are in `Maya1VoiceDescriptions`.
- The first 2048 samples are dropped as decoder warmup.
- `DetectRepetitionLoops` is off by default. When on, any repeated frame ends generation, even a legitimate one, and streaming is delayed by six tokens.

### NeuTTS

A voice is a short reference recording given as NeuCodec codes plus its exact transcript. Load saved codes (`.json` integer array or `.bin` int64 values) or encode audio with the NeuCodec encoder from [NeuralCodecs/neucodec-encoder-ONNX](https://huggingface.co/NeuralCodecs/neucodec-encoder-ONNX), exported with `export_encoder_onnx.py` in [OnnxTools](https://github.com/DillionLowry/OnnxTools/tree/main/NeuCodec).

```csharp
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

using var codec = new NeuCodec(@"path\to\encoder.onnx", @"path\to\decoder.onnx");
var reference = await codec.LoadAudioAsync("reference.wav");   // resampled to 16 kHz
var voice = new NeuTtsVoice(codec.Encode(reference).Data, "Transcript of the reference recording.");

using var neutts = new NeuTts(@"path\to\neutts-genai", @"path\to\decoder.onnx", OnnxRuntimeOptions.Cuda());
var audio = neutts.Generate("This uses the cloned voice.", new NeuTtsGenerationOptions { Voice = voice });
```

With saved codes, use `NeuTtsVoice.Load("reference.json", transcript)`.

- Input is phonemized as en-us.
- Prompt and output share a 2048-token context, and the reference often takes several hundred.
- `GenerateWithCodes` returns audio and codes. `GenerateTokens` and the code stream do not split long text.
- Defaults add top-p 0.8 and repetition penalty 1.1 to the upstream temperature 1 and top-k 50.
- Some sampled runs speak slowly with long pauses, up to about 2.5 times the usual length. Upstream PyTorch NeuTTS Air does the same at a similar rate, so this comes from the model. Try another seed when it happens.

### OmniVoice

```csharp
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

using var omni = new OmniVoice(@"path\to\OmniVoice-ONNX", runtimeOptions: OnnxRuntimeOptions.Cuda());
// fp16 core: new OmniVoice(dir, Path.Combine(dir, "fp16"), OnnxRuntimeOptions.Cuda())
var voice = omni.CreateVoice("reference.wav", "Transcript of the reference recording.");
var audio = omni.Generate("Cloned speech.", new OmniVoiceGenerationOptions { Voice = voice, Seed = 7 });
```

- Supports automatic voice, voice design (`Instruct`), cloning, batching (`GenerateBatch`), and fixed `Duration` or `Speed`.
- Without `Voice` or `Instruct`, long-text and streaming generation use the first chunk as the voice reference for the rest.
- `CreateVoice` needs a transcript unless a `transcriber` was passed to the constructor. Reference audio of 3 to 10 s is recommended, and over 20 s logs a warning.
- `Duration` overrides `Speed`. With split text the total duration is approximate.
- An unknown `Language` logs a warning and uses automatic detection. An invalid `Instruct` throws.
- Unseeded output varies, because `PositionTemperature` defaults to 5 even though `ClassTemperature` is 0.
- In a batch request, `RefAudioPath` is ignored if `Voice` is also set.

### Orpheus

- Voices are in `OrpheusVoices`. Text can contain the tags in `OrpheusEmotiveTags`, such as `<laugh>` and `<sigh>`. No test or listening check covers the tags yet.
- Keep `RepetitionPenalty` at 1.1 or higher.
- Generation stops at end-of-speech token 128258 (`StopTokenId`). The later end token in `genai_config.json` costs 16 to 45 extra tokens.
- A malformed audio frame is skipped with a warning, which shortens the audio slightly.
- KV buffer sharing has a large speed effect on some exports. One q4f16 graph measured 181 tokens/s with it and 38 without.

### OuteTTS

```csharp
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

using var oute = new OuteTts(@"path\to\model", @"path\to\dac_encoder.onnx", @"path\to\dac_decoder.onnx",
    OnnxRuntimeOptions.Cuda());

var words = new[] { new OuteTtsSpeakerWord("Hello", 0.10, 0.45), new OuteTtsSpeakerWord("there", 0.50, 0.90) };
var speaker = await oute.CreateSpeakerProfileAsync("reference.wav", words);
await speaker.SaveToFileAsync("speaker.json");

var audio = oute.Generate("Speaking with a profile.", new OuteTtsGenerationOptions { Speaker = speaker });
```

- The language is detected from the text. There is no language option.
- The default voice is `OuteTtsSpeakerProfile.Default`, an English speaker. `OuteTtsSpeakerProfile.None` uses the model's own voice, which is unreliable for short text. Some short sentences then end before any audio and throw `CodecException` ("No audio tokens were generated"), whatever the seed.
- A speaker profile needs a start and end time in seconds for every word of the reference, from your own recognizer or aligner. About 15 s or less of audio works best. Load saved profiles with `OuteTtsSpeakerProfile.LoadFromFileAsync`. Only interface version 3 is accepted.
- `GenerationType` selects `Regular`, `Chunked` or `Batch`. A chunk that produces no audio fails the request.
- The default min-p and 64-token repetition window run in a C# sampler, which copies logits to the CPU at each step. Set `MinP = 0` and `RepetitionPenaltyRange = 0` to use GenAI search. Beam search requires both.
- Do not apply the repetition penalty to the whole context. The model card reports degraded audio.
- The context is 8192 tokens. Each concurrent `Batch` chunk needs about 256 MB of KV cache at 7000 tokens, and throughput stops improving at 4 chunks.
- Output is faded and normalized to -18 LUFS with a -1 dBFS peak limit. `ApplyPostProcessing = false` returns raw decoder output.

Sampling defaults, token ranges and the speaker profile format are in the [OuteTTS notes](Models/OuteTTS/README.md).

### Piper

```csharp
using NeuralCodecs.Onnx.Models;

using var piper = new Piper(@"path\to\voice.onnx", null, @"C:\Program Files\eSpeak NG");
var audio = piper.Generate("Hello from Piper.");
```

- Voices are in [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices). Download a voice's `.onnx` and `.onnx.json` into one folder. Tested with `en_US-lessac-medium` and a community GLaDOS voice.
- Sample rate and default scales come from the voice's JSON.
- `StartGeneration` and `TryGenerateNext` give chunk-level access. Each chunk uses buffers that the next call overwrites. The queue is shared per instance, so use it from one thread. `Generate` and streams have their own queues.
- Sentences are split from punctuation in the phoneme text.
- Per-phoneme sample counts need a voice with upstream's alignment patch. `PhonemeCodepoints` is not indexed like `PhonemeIds`.

### PocketTTS

```csharp
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Models;

using var pocket = new PocketTts(@"path\to\PocketTTS-ONNX\onnx", precision: ModelPrecision.Fp32);
using var voice = pocket.CreateVoice("reference.wav");
var audio = pocket.Generate("Reusing a prepared voice.", new PocketTtsGenerationOptions { PreparedVoice = voice });
```

- `Voice` accepts a predefined name, a `.safetensors` voice state or a WAV reference. These are prepared again on every call, so use `CreateVoice` for reuse.
- Predefined voice files come from `languages/{bundle}/embeddings` of the public `kyutai/pocket-tts-without-voice-cloning` repository, which `CreatePocketTtsAsync` downloads. With a constructor, pass their folder as `voicesDirectory`.
- The default bundle is `english_2026-04` and the default precision is int8.
- The voice, text tokens and output frames share one cache (1000 positions in published bundles). Long references leave less room for speech. An explicit `MaxFrames` that cannot fit is rejected.
- The default CPU setup was faster than the CUDA preset in testing.

### Qwen3 TTS

`Qwen3Tts` runs the NeuralCodecs exports of Qwen3-TTS, made by `export_qwen3.py` in [OnnxTools](https://github.com/DillionLowry/OnnxTools/tree/main/Qwen3) and published as `NeuralCodecs/Qwen3-TTS-12Hz-{0.6B|1.7B}-{Base|CustomVoice|VoiceDesign}-ONNX` on [Hugging Face](https://huggingface.co/NeuralCodecs). An export variant folder holds the graphs, their `config.json` and the tokenizer files, so it loads on its own.

```csharp
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Onnx;

using var qwen = await OnnxModels.LoadQwen3TtsAsync(
    @"path\to\Qwen3-TTS-12Hz-0.6B-Base-ONNX\cuda_fp16",
    runtimeOptions: OnnxRuntimeOptions.Cuda());

var voice = qwen.CreateVoice("reference.wav", "Transcript of the reference recording.");
var audio = qwen.Generate("Cloned speech.", new Qwen3GenerationOptions { Voice = voice });
```

| Model type | Voice option |
|---|---|
| Base | `Voice` (clone). `xVectorOnly` clones without a transcript and follows the voice less closely |
| CustomVoice | `Speaker`, optionally `Instruct` |
| VoiceDesign | `Instruct` |

- Unknown speakers and languages are rejected. `Language` defaults to `auto`. `Voice` needs a Base model, `Speaker` a CustomVoice model, and `Instruct` a CustomVoice or VoiceDesign model.
- A `Qwen3Voice` holds the reference audio, not its encoding. Every generation call computes the speaker embedding again, and full cloning also encodes the audio again.
- The speaker encoder needs at least 1280 samples of reference audio at 24 kHz (about 53 ms). `CreateVoice`, `ComputeSpeakerEmbedding` and cloned generation throw `ArgumentException` for shorter audio.
- The sub-talker, which predicts code groups 1 to 15, has its own sampling settings in `Subtalker`. For greedy decoding, set `DoSample = false` on both the main options and `Subtalker`.
- `GenerateWithCodes` returns codes with the audio. `GenerateStream` can return codes only. `GenerateStreamAsync` always decodes audio.
- `Streaming` defaults to 10-frame chunks with a 3-frame overlap that is crossfaded. With full cloning, each chunk is decoded together with all the reference codes, so a longer reference makes every chunk cost more.
- Concurrent generations and streams on one instance are queued and run together in batches of up to `BatchSize` sequences. Each call completes, streams and cancels on its own. See [Errors, threading and disposal](#errors-threading-and-disposal).
- If the codec decoder runs out of GPU memory, it moves to CPU for the life of the instance and raises `OnnxSessionFactory.CpuFallback`.
- onnx-community exports and the original nine-graph export (`onnx_kv_06b`, `onnx_kv`) no longer load. Their folders fail with a `LoadException`.
- The shared codec (`codec_encoder.onnx` and `vocoder.onnx`) is read from a `codec` folder in the export folder or one of its two parents. The constructor's `codecDir` and the factory's `codecDirectory` select another folder.

#### Batches

`GenerateBatch` runs up to `BatchSize` requests in one generation loop and splits larger lists into parts of that size. Each request keeps its own text, voice, text mode, sampling settings, seed and frame limit. A finished row stops changing while the others continue. The example reuses `qwen` and `voice` from the Qwen3 example above.

```csharp
using NeuralCodecs.Onnx.Models;

qwen.BatchSize = 32;   // default 16, at most MaxBatchSize (64 for batched exports)
var results = qwen.GenerateBatch(new[]
{
    new Qwen3Request("First text.", new Qwen3GenerationOptions { Voice = voice, Seed = 1 }),
    new Qwen3Request("Second text.", new Qwen3GenerationOptions { Voice = voice, Temperature = 0.7f }),
});
```

Batch memory use, batched precision on CUDA (including the `ORT_CUDA_GEMM_OPTIONS=2` setting), the export format, its verification, speed, and how export and codec folders are found are in [Qwen3 TTS details](Docs/Qwen3TTS.md).

### Supertonic

- `Generate` takes a single-voice style. `GenerateBatch` needs one voice per text (`LoadVoiceStyles`) and does not split long text.
- Defaults are 5 denoising steps (`TotalSteps`) and speed 1.05.
- Some punctuation and symbols are replaced before tokenizing, and missing end punctuation is added.

## Speech recognition

Parakeet CTC and Nemotron implement `IAutomaticSpeechRecognition`. `Transcribe`, `TranscribeFile` and their `Async` forms return a `Transcription`. Its `Text` holds the recognized text, and `ToString()` returns it too. Parakeet adds `TranscribeFiles` for batches and takes `ParakeetTranscriptionOptions` for timestamps, confidence and beam search.

### Parakeet CTC

```csharp
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

using var parakeet = new ParakeetCtc(@"path\to\parakeet-ctc-0.6b-ONNX\onnx\model.onnx",
    runtimeOptions: OnnxRuntimeOptions.Cuda());

var result = parakeet.TranscribeFile("speech.wav",
    new ParakeetTranscriptionOptions { ReturnTimestamps = true });

foreach (var word in result.Words ?? [])
    Console.WriteLine($"{word.Start:F2}-{word.End:F2} {word.Text}");
```

- `tokenizer.json` must be beside the model file or in its parent folder.
- Only the 0.6B ONNX export is tested. There is a 1.1B config preset but no tested export.
- Input at other sample rates is resampled. Audio over 60 s is processed in overlapping windows. Non-empty audio under 0.1 s throws.
- `BatchSize` defaults to 1. Batched results can differ slightly because the encoder sees the padding.
- Beam search has no language model. `BeamWidth` defaults to 1, so set it when you select `BeamSearch`.
- `ConfidenceThreshold` removes words whose mean token confidence is below it. The default of 0 keeps every word.
- Multi-file calls try every file, then throw `TranscriptionBatchException` containing the successes and failures.

### Nemotron streaming

```csharp
using NeuralCodecs.Onnx.Models;

using var nemotron = new NemotronStreamingAsr(@"path\to\nemotron-3.5-asr-streaming-0.6b-onnx-int4");
Console.WriteLine(nemotron.TranscribeFile("speech.wav").Text);

// Incremental: push mono 16 kHz chunks as they arrive.
using var stream = nemotron.CreateStream();
foreach (float[] chunk in chunks)
    Console.Write(stream.Push(chunk));
Console.Write(stream.Flush());
```

- Streams take 16 kHz audio. `Transcribe` has an overload with a `sampleRate` argument that resamples, and the overload without one assumes 16 kHz.
- A stream cannot be reused after `Flush` or after cancellation partway through audio. Disposing the model disposes its streams.
- Silero VAD is always off because GenAI crashes on CUDA with it.
- `languageIndex` (0 to 127) is passed to the encoder as `lang_id`. The mapping to languages is unverified.

## Audio codecs

| Codec | Codes | Output of `Run` | Notes |
|---|---|---|---|
| `Dac` | `AudioCodes` | Trimmed to input | Input is zero-padded to whole frames |
| `Snac` | `long[][]` (one per level) | Trimmed to input | 3 levels at 24 kHz, 4 at 32 and 44.1 kHz. The decoder adds random noise |
| `Mimi` | `AudioCodes` | Trimmed to input | 24 kHz, 12.5 frames/s |
| `NeMoNano` | `AudioCodes` | Trimmed to input | 22.05 kHz. `Decode` returns whole frames including padding. Variant follows codebook count |
| `NeuCodec` | `AudioCodes` (1 codebook) | Up to 20 ms short | 16 kHz in, 24 kHz out. N codes give (N - 1) × 480 samples |
| `HiggsAudioCodec` | `AudioCodes` | Trimmed to input | Four graphs, 24 kHz |

All codecs implement `INeuralCodec<TCodes>`. `Encode` and `Decode` use host memory. DAC, SNAC, Mimi and NeMoNano also have `EncodeOrt` and `DecodeOrt`, which keep tensors on the device. `AudioCodes` is a row-major `[codebooks, frames]` grid.

```csharp
using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Onnx;

using var mimi = await OnnxModels.LoadMimiAsync(@"path\to\kyutai-mimi-ONNX");

// Round trip a file.
await mimi.ProcessAudioFileAsync("input.wav", "reconstructed.wav");

// Or work with the codes.
float[] samples = await mimi.LoadAudioAsync("input.wav");
var codes = mimi.Encode(samples);
var decoded = mimi.Decode(codes);
```

- The codec loaders (`LoadDacAsync`, `LoadSnacAsync`, `LoadMimiAsync`, `LoadNeMoNanoAsync`, `LoadNeuCodecAsync`) find model files in a directory or its `onnx/` subfolder. For DAC, SNAC, Mimi and NeMo Nano, a single file path loads a decoder only. Check `CanEncode`.
- With no config argument, codecs read `config.json` or fall back to a preset matching the model. Pass `SnacConfig.Snac32kHz` explicitly for the 32 kHz export. Of the 4-level SNAC models, only 44.1 kHz is published as ONNX.
- Two-path constructors and factories take the encoder first. Pass a null encoder path or source to `LoadNeuCodecAsync` or `CreateNeuCodecAsync` to create a decoder only.
- Create a decoder-only codec with the static `FromDecoder` method, such as `Snac.FromDecoder(decoderPath)`.
- The NeuCodec decoder has no padding mask, so padding or batching sequences changes their audio. Decode one sequence at a time.
- When streaming SNAC, use `SnacStreamDecoder`, which keeps the 4 frames of context each side needed to match a full decode.

## Audio utilities

`NeuralCodecs.Core.Audio` provides:

- `AudioFile.ReadWav` and `ReadWavMono`: built-in WAV reader with the same behavior on all platforms.
- `AudioFile.Load(path, sampleRate)`: loads through NAudio and resamples. Compressed format support depends on the platform.
- `AudioFile.WriteWav`: 16-bit PCM by default, or another `WavSampleFormat`.
- `AudioResampler.Resample`: matches the torchaudio default. An overload resamples interleaved multichannel audio. The linear resampler does not filter and can alias.

`AudioFile` averages multichannel input to mono.

## Errors, threading and disposal

- **Thread safety:** model instances are safe for concurrent use. Calls share the inference sessions and keep their own buffers, and `Dispose` waits for running calls and open streams. Qwen3 TTS queues concurrent generations and runs them in batches. Concurrent seeded calls on CUDA can differ from sequential ones for some exports, such as the NeuTTS MultiHeadAttention export (see [Model peculiarities](Docs/ModelPeculiarities.md#neutts)).
- **Disposal:** dispose every model, stream and prepared PocketTTS voice. A disposed model throws `ObjectDisposedException`.
- **Lifetime:** load each model once and share the instance between threads and requests. Loading creates the inference sessions and allocates device memory, which takes seconds, so creating a model per request is slow. With dependency injection, register the model as a singleton and the container disposes it at shutdown.
- **Memory:** a model keeps the memory its largest request needed until it is disposed. Disposing it releases its sessions and device memory, so another model can use the GPU. ONNX Runtime GenAI keeps part of its CUDA memory pool until the process exits (about 500 MB after Orpheus or NeuTTS on an RTX 3090), and loading a GenAI model again reuses it.
- **Load errors:** missing or invalid model files throw `LoadException`. Invalid config values raise `ConfigurationException`, which codec constructors wrap in `LoadException`.
- **Argument errors:** null text throws `ArgumentNullException`, empty text throws `ArgumentException`, and out-of-range options throw `ArgumentOutOfRangeException`.
- **Warnings:** CPU fallbacks and length limits are reported through `System.Diagnostics.Trace`. Add a trace listener to see them.

## Performance

Real-time factor (processing time divided by audio duration, lower is faster). CUDA is an RTX 3090 and CPU is a 24-thread desktop processor. OuteTTS uses its default speaker. Values are medians of warm runs on a short prompt (3 to 4 s of audio) and exclude model load. Results depend on hardware, export and text length.

| TTS model | CUDA | CPU |
|---|---:|---:|
| Supertonic | 0.012 | 0.036 |
| Piper | 0.042 | 0.11 |
| Kokoro | 0.044 | 0.18 |
| KittenTTS | 0.088 | 0.079 |
| OmniVoice | 0.20 | 2.1 |
| Chatterbox Turbo | 0.38 | 1.0 |
| Chatterbox | 0.40 | 2.1 |
| NeuTTS | 0.42 | 2.8 |
| PocketTTS | 0.54 | 0.19 |
| Qwen3 TTS 0.6B | 0.73 | 2.7 |
| Orpheus (fp16) | 0.86 | 17 |
| Maya1 (fp16) | 0.87 | 17 |
| OuteTTS (fp16) | 0.97 | 17 |

The CPU figures for Orpheus, Maya1 and OuteTTS use fp16 GPU exports. Use CUDA for these models. Maya1 and Orpheus have little real-time headroom on this GPU.

| Other model | CUDA | CPU |
|---|---:|---:|
| Parakeet CTC | 0.004 | 0.024 |
| Nemotron (int4) | 0.045 | 0.53 |
| DAC | 0.010 | 0.16 |
| SNAC | 0.007 | 0.095 |
| Mimi | 0.011 | 0.11 |
| NeMo Nano | 0.016 | 0.17 |
| NeuCodec | 0.30 | 0.017 |

NeuCodec is slower on CUDA because ONNX Runtime copies data to the CPU around operators that have no CUDA kernel. Its default device is CPU.

## Examples and tests

Set model paths in `NeuralCodecs.Onnx.Examples/appsettings.local.json`, which overrides `appsettings.json`. The test project uses the same files.

```bash
# Interactive menu
dotnet run --project NeuralCodecs.Onnx.Examples

# One real inference per model, non-interactive
dotnet run --project NeuralCodecs.Onnx.Examples -- --list
dotnet run --project NeuralCodecs.Onnx.Examples -- --smoke --model kokoro --device cuda --runs 3

# Tests that need no model files
dotnet test NeuralCodecs.Onnx.Tests --filter Category=Unit
```

Other test categories are `Load`, `Inference` and `Golden`. Model-dependent tests skip when files are missing, and most inference tests use CUDA. The full suite takes more than 20 minutes.

On multi-GPU machines, set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and use `CUDA_VISIBLE_DEVICES` to choose a GPU. ONNX Runtime may still allocate about 100 MB on the first visible device when a session targets another one.

## More documentation

- [Model peculiarities](Docs/ModelPeculiarities.md): behavior details for callers and maintainers
- [Model downloads](Docs/ModelDownloads.md): cache, offline use, authentication and other hosts
- [Qwen3 TTS details](Docs/Qwen3TTS.md): batch memory, export format, verification and speed
- [OuteTTS notes](Models/OuteTTS/README.md): sampling defaults, token ranges and speaker profiles
- [Comparisons with Python](Docs/ComparisonsToPython.md)
- [Third-party notices](https://github.com/DillionLowry/NeuralCodecs/blob/main/THIRD-PARTY-NOTICES.TXT)
