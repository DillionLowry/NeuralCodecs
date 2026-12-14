# GenAI configs for Orpheus and OuteTTS

`Orpheus` and `OuteTTS` load their language model through ONNX Runtime GenAI, which requires a `genai_config.json`. The files here are the configs NeuralCodecs is tested with. The Orpheus export has none. For Orpheus, use the repository as of 2026-02-22 or later. Earlier files have wrong rotary embeddings, which change the output.

For OuteTTS, use the NeuralCodecs copy of the export, which includes the config. [OuteAI/Llama-OuteTTS-1.0-1B-ONNX](https://huggingface.co/OuteAI/Llama-OuteTTS-1.0-1B-ONNX) has wrong rotary embeddings, and its speech loops or ignores the text.

| Model | Export | Config |
|---|---|---|
| Orpheus | [onnx-community/orpheus-3b-0.1-ft-ONNX](https://huggingface.co/onnx-community/orpheus-3b-0.1-ft-ONNX) | [Orpheus/genai_config.json](Orpheus/genai_config.json) |
| OuteTTS 1.0 1B | [NeuralCodecs/Llama-OuteTTS-1.0-1B-ONNX](https://huggingface.co/NeuralCodecs/Llama-OuteTTS-1.0-1B-ONNX) | [OuteTTS/genai_config.json](OuteTTS/genai_config.json) |

## Use

`OnnxModels.CreateOrpheusAsync` and `OnnxModels.CreateOuteTtsAsync` download the fp16 files and write the matching config into the download folder, so these steps are only needed for a manual download.

1. Download the export repository into a folder.
2. Copy the matching `genai_config.json` into the root of that folder, next to `config.json` and `tokenizer.json`.
3. Pass the folder to the model constructor.

The config points at `onnx/model_fp16.onnx`, so the fp16 files of the export must be present (`model_fp16.onnx` and its `_data` files). fp16 runs on CUDA. Other precisions need `decoder.filename` changed to the file you want.

## What the configs set

- `decoder.filename` is `onnx/model_fp16.onnx`.
- `decoder.inputs` lists `position_ids`, an input of these graphs.
- `search.past_present_share_buffer` is `true`, which the CUDA GroupQueryAttention graphs use.
- `decoder.session_options.provider_options` holds a CUDA entry with CUDA graphs off. NeuralCodecs replaces the providers with the ones from `OnnxRuntimeOptions`, so this entry only matters to direct GenAI use.
- Architecture values come from the checkpoints: Orpheus has 28 layers, 24 attention heads, 8 key-value heads, hidden size 3072 and vocabulary 156940. OuteTTS has 16 layers, 32 attention heads, 8 key-value heads, hidden size 2048 and vocabulary 134400.
- The `search` defaults (temperature, top-k, top-p, repetition penalty, `max_length` 8192) apply to direct GenAI use. NeuralCodecs sets every search option from its generation options.

Avoid fp32 GroupQueryAttention graphs on CUDA, because attention falls back to CPU.

## Licenses

Orpheus is Apache-2.0. The OuteTTS 1B export is CC-BY-NC-SA-4.0, which forbids commercial use. The 0.6B OuteTTS export is Apache-2.0 and needs its own config, so adapt the 1B file to its layer count and sizes.
