# <img src="https://raw.githubusercontent.com/DillionLowry/NeuralCodecs/main/nc_logo.png" width="50" height="50">  NeuralCodecs

[![NuGet](https://img.shields.io/nuget/v/NeuralCodecs.Onnx?style=flat)](https://www.nuget.org/packages/NeuralCodecs.Onnx)

NeuralCodecs runs neural audio codecs, text-to-speech models, and speech-to-text models in .NET 10 on [ONNX Runtime](https://onnxruntime.ai/) and [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai). CPU and CUDA are the tested primary targets.

## Supported models

| Model | Type | Verification |
|---|---|---|
| DAC, SNAC, Mimi | Audio codec | Codes match Python, exactly on CPU |
| NeMo Nano | Audio codec | Tokens match Python, exactly on CPU |
| NeuCodec | Audio codec | Encoder codes match PyTorch, exactly on CPU. Decoder output is not compared with a reference. Tests check its length and level, and that batch decodes equal single decodes |
| Parakeet CTC | Speech-to-text | Reference clip within 5% word error rate |
| Nemotron streaming | Speech-to-text | Reference clip within 8% word error rate, with voice activity detection off |
| Kokoro | TTS | Waveform matches Python on CPU. On CUDA only the loudness envelope is checked, within 2% |
| Piper | TTS | Phoneme IDs and noise-free waveform match a Python reference |
| KittenTTS 0.8 Nano, Micro, Mini | TTS | Tokens and seeded CPU waveform match a Python reference |
| Qwen3 TTS | TTS | Talker and code predictor match PyTorch step by step. With `cuda_fp16`, 95% to 98% of greedy predictor codes match |
| Chatterbox, Chatterbox Turbo | TTS | The ONNX export conditions on the voice differently, so only 44% (Standard) and 55% (Turbo) of next tokens match PyTorch. Test clips transcribe as accurately as PyTorch's. Seeded audio varies between runs |
| OmniVoice | TTS | The core graph's logits are within 0.00065 of PyTorch. Greedy codes match on 69% of steps for the model's own voice and 82% for a cloned voice. Noise of the same size added to PyTorch's logits changes 42% of its own codes |
| PocketTTS | TTS | Voice embeddings, latents and audio match Python at temperature 0 |
| NeuTTS | TTS | Greedy output matches the official ONNX export |
| OuteTTS | TTS | Matches PyTorch on 98.9% of greedy steps using the edwko/OuteTTS prompt and DAC |
| Orpheus | TTS | Matches PyTorch on 99.2% of greedy steps. Emotive tags are not tested |
| Maya1 | TTS | Matches PyTorch on 98.9% of greedy steps |
| Supertonic | TTS | Audio matches the official Python example for the same noise. Long text is trimmed differently, but identical when trimmed the same |

The comparison method and per-model details are in [Comparisons with Python](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/Docs/ComparisonsToPython.md).

Model files are not included in the packages, and each model has its own license, listed on its source repository. The factories download each model from a default Hugging Face source. The Maya1, NeuTTS, OmniVoice, OuteTTS, Qwen3 TTS, NeMo Nano and NeuCodec encoder exports are published by [NeuralCodecs](https://huggingface.co/NeuralCodecs), and the scripts that build and verify them are in [OnnxTools](https://github.com/DillionLowry/OnnxTools). The source and expected files of every model are listed in the guide under [Model files](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/README.md#model-files).


## Install

The library ships as a managed package plus one runtime package that brings in the native ONNX Runtime and ONNX Runtime GenAI libraries:

| Package | Platforms | Use |
|---|---|---|
| `NeuralCodecs.Onnx` | Any | Managed code for every model. Depends on `NeuralCodecs.Core` |
| `NeuralCodecs.Onnx.CPU` | Windows, Linux, macOS | CPU only |
| `NeuralCodecs.Onnx.GPU.Windows` | Windows | CUDA + CPU |
| `NeuralCodecs.Onnx.GPU.Linux` | Linux | CUDA + CPU |

Windows and Linux on x64 are tested. The ONNX Runtime libraries also cover ARM64 on Windows, Linux and macOS, which is untested.

Each runtime package depends on `NeuralCodecs.Onnx`, so one reference is enough:

```bash
dotnet add package NeuralCodecs.Onnx.GPU.Windows
```

The CPU package and a GPU package cannot be combined, because both ship ONNX Runtime native libraries for the same platforms. Referencing both fails the build with error `NCONNX001`. `NeuralCodecs.Onnx.GPU.Windows` and `NeuralCodecs.Onnx.GPU.Linux` can be referenced together.

The GPU packages need CUDA 13 and cuDNN 9 for CUDA 13, which they do not include. Install both from NVIDIA and put their library folders on `PATH` (Windows) or `LD_LIBRARY_PATH` (Linux). The ONNX Runtime 1.32 and GenAI 0.20 CUDA libraries link CUDA 13, so a CUDA 12 install does not work.

`NeuralCodecs.Onnx` has no native libraries of its own, so it can also run on your own ONNX Runtime build with another execution provider. This is untested. See [Other execution providers](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/README.md#other-execution-providers).

### espeak-ng

Kokoro, Piper, KittenTTS, and NeuTTS phonemize text with [espeak-ng](https://github.com/espeak-ng/espeak-ng), which you install yourself. NeuralCodecs does not include or redistribute it.
These models load the `libespeak-ng` shared library at run time from the install directory you pass to their constructors.

espeak-ng is initialized once per process and sets the library and data paths on first use.

## Quick start

Text-to-speech with KittenTTS. The factory downloads the model from Hugging Face on first use and caches it. Models run on CPU unless runtime options say otherwise:

```csharp
using NeuralCodecs.Onnx;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;
using NeuralCodecs.Core.Audio;

using var tts = await OnnxModels.CreateKittenTtsAsync(
    @"C:\Program Files\eSpeak NG",
    runtimeOptions: OnnxRuntimeOptions.Cuda());

var result = tts.Generate("Hello from NeuralCodecs.", new KittenTtsGenerationOptions { Voice = "Jasper" });
AudioFile.WriteWav("output.wav", result.Samples.Span, result.SampleRate, WavSampleFormat.Float32);
```

You can use the `OnnxModels.Load*Async` factories to load models from an export directory, or pass their folder to the model's constructor, as in `new KittenTts(@"path\to\KittenTTS-Mini-v0.8-ONNX", espeakDirectory)`. See [Model downloads](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/Docs/ModelDownloads.md) for the cache, tokens for gated repositories, and offline use.

Every TTS model implements `ITextToSpeech` with `Generate` and `GenerateStreamAsync`. See [Text to speech](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/README.md#text-to-speech) in the guide.

Streaming speech-to-text with Nemotron:

```csharp
using NeuralCodecs.Onnx.Models;

using var asr = new NemotronStreamingAsr("path/to/nemotron-3.5-asr-streaming-0.6b-onnx-int4");
Console.WriteLine(asr.TranscribeFile("speech.wav").Text);
```

## Thread safety and disposal

Model instances are safe for concurrent use. Load each model once, share it, and dispose it to release its memory. Details are in [Errors, threading and disposal](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/README.md#errors-threading-and-disposal).

Third-party code notices are in [THIRD-PARTY-NOTICES.TXT](https://github.com/DillionLowry/NeuralCodecs/blob/main/THIRD-PARTY-NOTICES.TXT).

## Documentation

- [Full guide](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/README.md): runtime options, every model, codecs, audio utilities, errors, and performance
- [Model downloads](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/Docs/ModelDownloads.md): cache, offline use, authentication and other hosts
- [Model peculiarities](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/Docs/ModelPeculiarities.md): behavior details for callers and maintainers
- [Comparisons with Python](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/Docs/ComparisonsToPython.md)
- [Qwen3 TTS details](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Onnx/Docs/Qwen3TTS.md)
- [Changelog](https://github.com/DillionLowry/NeuralCodecs/blob/main/CHANGELOG.md)

## Legacy TorchSharp engine

The earlier TorchSharp engine is published as the `NeuralCodecs.Torch` package. Versions up to 0.4.0 were published as `NeuralCodecs`. Its documentation is in [NeuralCodecs.Torch/README.md](https://github.com/DillionLowry/NeuralCodecs/blob/main/NeuralCodecs.Torch/README.md).

## License

Apache-2.0. See [LICENSE.txt](https://github.com/DillionLowry/NeuralCodecs/blob/main/LICENSE.txt).
