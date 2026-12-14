# OuteTTS notes

OuteTTS 1.0 is a Llama-based text-to-speech model that generates audio tokens for the DAC (Descript Audio Codec) speech decoder. `OuteTts` runs the language model with ONNX Runtime GenAI and decodes the audio with the DAC ONNX decoder. Model files and general usage are in the [guide](../../README.md#outetts). This file covers sampling defaults, token ranges and speaker profiles.

## Sampling

The defaults (`OuteTts.DefaultOptions`) follow the OuteTTS 1.0 model card. Options left unset in an `OuteTtsGenerationOptions` take these values:

| Parameter | Value | Option |
|-----------|-------|--------|
| Temperature | 0.4 | `Temperature` |
| Repetition penalty | 1.1 | `RepetitionPenalty` |
| Repetition penalty window | last 64 tokens | `RepetitionPenaltyRange` |
| Top-k | 40 | `TopK` |
| Top-p | 0.9 | `TopP` |
| Min-p | 0.05 | `MinP` |

ONNX Runtime GenAI has no min-p and applies its repetition penalty to the whole sequence, which the model card says degrades the audio. When `MinP` is above zero, or `RepetitionPenaltyRange` is above zero with a repetition penalty other than 1, `OuteTts` samples each token in C# (`OuteTtsSampler`) from the model logits instead of using GenAI's search. That path copies the logits to the CPU every step and does not support `Beams`. Set both to zero to use GenAI's search, including beam search.

`MaxNewTokens` counts the tokens generated after the prompt. The default is 7000, as the model card recommends. The prompt and the generated tokens together are also capped at the 8192-token context the model was trained with, and a prompt longer than that is rejected with an `ArgumentException`.

`MinNewTokens` (default 0) keeps end tokens from being picked until that many tokens exist. The C# sampler blocks the end-of-sequence and audio end tokens. GenAI's search blocks only the end-of-sequence tokens of the export, so the audio end token can still stop it earlier.

## Token ranges

### DAC codebook tokens

- **C1 codebook**: 128256 to 129279 (1024 codes)
- **C2 codebook**: 129281 to 130304 (1024 codes)
- **Note**: token 129280 is unused, so c2 starts at 129281

### Special tokens

- `<|im_start|>`: 133309 (BOS)
- `<|im_end|>`: 133310 (EOS)
- `<|text_start|>`: 133311
- `<|text_end|>`: 133312
- `<|audio_start|>`: 133317
- `<|audio_end|>`: 133318

## Speaker profiles

Speaker profiles use the OuteTTS v3 interface format, with separate c1/c2 codes per word:

```json
{
  "text": "The reference transcript",
  "words": [
    {
      "word": "hello",
      "duration": 0.42,
      "c1": [720, 474, 924, ...],
      "c2": [658, 237, 915, ...],
      "features": {
        "energy": 10,
        "spectral_centroid": 15,
        "pitch": 45
      }
    }
  ],
  "global_features": {
    "energy": 12,
    "spectral_centroid": 18,
    "pitch": 42
  },
  "interface_version": 3
}
```

- `OuteTtsSpeakerProfile.Default` is the embedded `default-speaker.json`, an English speaker. It is the voice when `Speaker` is null.
- `OuteTtsSpeakerProfile.None` has no words, so the model picks its own voice. This mode can drop words or produce no audio, most often with short text.
- `OuteTtsSpeakerProfile.LoadFromFileAsync(path)` loads a profile file, such as the `en-female-1-neutral.json` that ships with the ONNX export. `FromJson` parses one from a string and `SaveToFileAsync` writes one.

`CreateSpeakerProfile` and `CreateSpeakerProfileAsync` create a profile from reference audio of at most 20 seconds (up to 15 works best) and the start and end time of each word in it (`OuteTtsSpeakerWord`). No transcription is run, so the word times must come from a speech recognizer or aligner. Creating a profile needs the DAC encoder, passed through the constructor that takes `dacEncoderPath`. Without it these methods throw `CodecException`.

## DAC configuration

OuteTTS uses DAC Speech v1.0:

- Sample rate: 24 kHz
- Codebooks: 2 (c1 and c2)
- Codebook size: 1024 codes each

## Usage

```csharp
using NeuralCodecs.Core;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Models;

using var outetts = new OuteTts(modelDirectory, dacDecoderPath, OnnxRuntimeOptions.Cuda());

// The default English speaker
AudioResult audio = outetts.Generate("Hello world");

// A speaker profile
var speaker = await OuteTtsSpeakerProfile.LoadFromFileAsync(speakerJsonPath);
AudioResult cloned = outetts.Generate("Hello world", new OuteTtsGenerationOptions { Speaker = speaker });

// GenerationType selects regular, chunked or batch generation.
var options = new OuteTtsGenerationOptions { Speaker = speaker, GenerationType = OuteTtsGenerationType.Chunked };
AudioResult longAudio = outetts.Generate(longText, options);

// One result per sentence group
await foreach (var part in outetts.GenerateStreamAsync(longText, options))
{
    // part.Samples holds the audio of one group at outetts.SampleRate.
}

// A profile from reference audio, which needs the DAC encoder
using var cloner = new OuteTts(modelDirectory, dacEncoderPath, dacDecoderPath, OnnxRuntimeOptions.Cuda());
OuteTtsSpeakerWord[] words = [new("Hello", 0.10, 0.42), new("world.", 0.48, 0.95)];
var created = await cloner.CreateSpeakerProfileAsync(referenceWavPath, words);
```

`modelDirectory` is the GenAI export folder (for example `Llama-OuteTTS-1.0-1B-ONNX`), which needs a `genai_config.json`. `dacDecoderPath` and `dacEncoderPath` are the DAC speech models (`DAC-speech-v1.0-ONNX/onnx/decoder_model.onnx` and `encoder_model.onnx`).

`Generate` with `GenerationType.Chunked` or `Batch` splits the text into groups of up to 2000 characters. `GenerateStreamAsync` uses groups of up to 300 characters. Batch runs up to `MaxBatchSize` (default 4) groups at once, and `GenerateBatchAsync` does the same without blocking the calling thread. `GenerateTokens`, `GenerateTokenSequences` and `DecodeAudioTokens` expose the token level.
