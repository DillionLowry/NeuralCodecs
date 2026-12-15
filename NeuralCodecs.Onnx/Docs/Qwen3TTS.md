# Qwen3 TTS details

Usage is in the [guide](../README.md#qwen3-tts). This file covers batch memory and precision, the export format, its verification and speed, and how the export and codec folders are found.

## Batches

- Each row reserves KV cache for its prompt and frame limit, rounded up to 1,024 positions. With the default limit of 1,024 frames that is 235 MB per row in fp16 and 470 MB in fp32, for both model sizes. The cache stays allocated until the instance is disposed. Lower `MaxNewTokens` to fit more rows.
- One layer's buffer is limited to 2 GB. A batch whose rows need more runs as several loops, without an error.
- On `cpu_fp32`, a seeded request gives the same codes and audio in a batch as alone. On `cuda_fp16`, matrix products round differently at another batch size, which can change a code where two choices are nearly tied. `BatchedRowsSpeakTheirTexts` checks the words of every row on CUDA.
- For batched `cuda_fp16`, set the environment variable `ORT_CUDA_GEMM_OPTIONS=2` before the first CUDA session. By default cuBLAS may sum split-K partial products in fp16, and batched codes agreed with the fp32 model 1.8% less often than single-request codes over 2,048 rows. With the setting they agree as often, at the same speed. ONNX Runtime reads it once per process and applies it to every fp16 CUDA GEMM, so the library does not set it. It changes the seeded output of other fp16 models such as Maya1 and OuteTTS.
- Exports whose graphs have a batch of 1 (the first `neuralcodecs` exports) still load. `MaxBatchSize` is 1 and batches run one request at a time.

## NeuralCodecs export

[`export_qwen3.py`](https://github.com/DillionLowry/OnnxTools/tree/main/Qwen3) writes a complete export of one model from the PyTorch checkpoint. Each model has three variants:

| Variant | Weights | Runs on |
|---|---|---|
| `cuda_fp16` | fp16 products with fp32 residual streams. Layers whose calibrated activations come within 16 times of the fp16 maximum stay fp32 | CUDA, with CUDA graphs |
| `cpu_fp32` | fp32 | CPU |
| `cpu_int8` | 8-bit `MatMulNBits` weights in the talker. The code predictor stays fp32 | CPU |

```text
Qwen3-TTS-12Hz-{0.6B|1.7B}-{Base|CustomVoice|VoiceDesign}-ONNX/{variant}/
  config.json           model settings (token ids, languages, speakers, layer sizes) and export settings
                        (max_batch, source checkpoint, device, precision)
  vocab.json, merges.txt, tokenizer_config.json   copied from the checkpoint
  talker.onnx           prefill and decode in one graph
  code_predictor.onnx   the 15 residual codes of a frame, sampled in the graph, and the next talker input
  text_embed.onnx, codec_embed.onnx, residual_embed.onnx
  speaker_encoder.onnx  Base models only. Takes a mel spectrogram computed in C#
codec/vocoder.onnx, codec/codec_encoder.onnx   shared codec
```

The talker and code predictor follow the ONNX Runtime GenAI decoder conventions: `GroupQueryAttention` with one KV buffer per layer bound as both `past_key_values.{i}` and `present.{i}`, which the operator writes in place. The GenAI runtime itself cannot run the two-level frame loop, so the config has its own name.

- Batched graphs take a batch dimension of up to `max_batch` (64). `seqlens_k` holds each row's position, so rows with different prompt lengths decode together. Each row is prefilled alone, then the rows decode in one call per step.
- The talker keeps its KV cache in buffers that grow in steps of 1,024 positions, up to 32,768.
- The code predictor runs its 15 steps with a KV cache and samples each code like `SamplingUtils.SampleNextToken`, from uniform random numbers drawn from the request's `Random`. Each row has its own temperature, top-k, top-p and random numbers. Seeded runs repeat.
- Inside each layer, activations use the variant's precision and only the residual stream is fp32. Norms compute in fp32. The fp16 variant keeps norms in fp32 because the talker residual stream holds values near 1,100 (0.6B) and 6,000 (1.7B), whose squares overflow fp16.
- On CUDA, the decode step and the code predictor replay captured CUDA graphs, one per batch size, when `OrtEnv.CopyTensors` works. That needs the ONNX Runtime CUDA provider library next to the application. Otherwise they run without CUDA graphs. Growing the KV buffers captures new graphs.

The export and verification commands, and the Python environment they need, are in the [OnnxTools Qwen3 README](https://github.com/DillionLowry/OnnxTools/tree/main/Qwen3).

`native_verify.py` checks the talker as the C# code runs it (shared KV buffers, CUDA graphs on CUDA), the in-graph sampler against a port of the C# sampler, the code predictor against fp32 PyTorch greedy decoding and sampling, and the embedding and speaker graphs. `batch_verify.py` runs rows of different lengths and sampling settings in one batch and compares them with the same rows run alone. Without `--reference` the code predictor codes must be equal. With it, batched rows must agree with the reference export as often as single rows do, within 3 standard errors of the paired difference. Results, with the lowest value over all cases:

| Model | Variant | Talker first code | Talker logits cosine | Predictor greedy codes | Predictor sampled codes | Batched rows |
|---|---|---|---|---|---|---|
| 0.6B Base | `cuda_fp16` | 100% | 1.00000 | 96.9% | 95.75% | PASS |
| 0.6B Base | `cpu_fp32` | 100% | 1.00000 | 100% | 99.98% | PASS |
| 0.6B Base | `cpu_int8` | 95.92% | 0.99981 | 100% | 99.98% | PASS |
| 0.6B CustomVoice | `cuda_fp16` | 99.83% | 1.00000 | 97.93% | 98.36% | PASS |
| 0.6B CustomVoice | `cpu_fp32` | 100% | 1.00000 | 100% | 100% | PASS |
| 0.6B CustomVoice | `cpu_int8` | 99.5% | 0.99902 | 100% | 100% | PASS |
| 1.7B Base | `cuda_fp16` | 100% | 1.00000 | 95.52% | 96.14% | PASS |
| 1.7B Base | `cpu_fp32` | 100% | 1.00000 | 100% | 99.99% | PASS |
| 1.7B Base | `cpu_int8` | 100% | 0.99986 | 100% | 99.99% | PASS |
| 1.7B CustomVoice | `cuda_fp16` | 100% | 1.00000 | 96.82% | 96.11% | PASS |
| 1.7B CustomVoice | `cpu_fp32` | 100% | 1.00000 | 100% | 100% | PASS |
| 1.7B CustomVoice | `cpu_int8` | 100% | 0.99978 | 100% | 100% | PASS |
| 1.7B VoiceDesign | `cuda_fp16` | 100% | 1.00000 | 95.89% | 96.8% | PASS |
| 1.7B VoiceDesign | `cpu_fp32` | 100% | 1.00000 | 100% | 100% | PASS |
| 1.7B VoiceDesign | `cpu_int8` | 97.62% | 0.99985 | 100% | 100% | PASS |

Greedy predictor codes are not teacher forced within a frame, so one near-tie flip also changes the later codes of that frame. Sampled codes count as agreeing when fp32 PyTorch, teacher forced on them, would sample the same code with the same random number. The embedding and speaker graphs match PyTorch with a cosine of 1.000000 in every variant. In `cpu_int8` the talker's first code differs from PyTorch on up to 4% of frames, where the top two logits are close. An int8 code predictor agreed with PyTorch on only 66% to 85% of greedy codes and mispronounced a word in the 0.6B CustomVoice test, so it stays fp32. `native_verify.py` runs with ONNX Runtime's default GEMM settings, as the library does. `batch_verify.py` sets `ORT_CUDA_GEMM_OPTIONS=2` unless it is set.

Time per generated frame in C# (Release build) for one request, including the prefill and decoding the audio. CUDA on an RTX 3090, CPU on a 24-thread desktop processor. Base models clone a reference voice in context, which adds encoding the reference and decoding it with the new codes. A frame is 80 ms of audio:

| Model | `cuda_fp16` | `cpu_fp32` | `cpu_int8` |
|---|---|---|---|
| 0.6B Base | 14.4 ms | 141 ms | 123 ms |
| 0.6B CustomVoice | 12.4 ms | 122 ms | 105 ms |
| 1.7B Base | 17.2 ms | 200 ms | 146 ms |
| 1.7B CustomVoice | 15.3 ms | 178 ms | 125 ms |
| 1.7B VoiceDesign | 15.3 ms | 178 ms | 126 ms |

Frames per second of `GenerateBatch` over all rows, every row speaking the same text with its own seed:

| Model | Variant | 1 row | 4 rows | 16 rows | 32 rows |
|---|---|---|---|---|---|
| 0.6B CustomVoice | `cuda_fp16` | 81 | 232 | 586 | 775 |
| 0.6B Base, cloned | `cuda_fp16` | 64 | 157 | 250 | 272 |
| 1.7B Base, cloned | `cuda_fp16` | 53 | 133 | 227 | 246 |
| 0.6B Base, cloned | `cpu_int8` | 7.6 | 15.5 | 17.7 (8 rows) | |

A cloned request encodes its reference audio and decodes the reference codes together with its generated codes. Both run on the calling thread, one request at a time, so cloned batches gain less. At batch 1 a batched export runs as fast as a batch-1 export in C#, within 3% on every case measured. In Python, without the C# overhead, its CUDA graphs are 0.5% to 1.5% slower, from the nodes that handle the batch dimension.

To compare with the qwen_tts PyTorch model, run `Qwen3SpeedComparisonTests` (`--filter Category=Benchmark`) and `speed_compare.py pytorch` from [OnnxTools](https://github.com/DillionLowry/OnnxTools/tree/main/Qwen3) for each model, device and dtype, then `speed_compare.py report`. Both write timings and one WAV per run to `%TEMP%/qwen3_speed`, or to `NEURALCODECS_QWEN3_SPEED_DIR` when set. `batch_speed.py` times the talker and code predictor graphs per batch size in Python.

`ModelSpeaksTheText` and `BaseClonesVoice` (`Qwen3InferenceTests`) load the variants, check that CUDA runs both graphs as CUDA graphs, and require the test sentence within 15% word error rate. `BatchedRowsMatchSingleGeneration` checks that seeded `cpu_fp32` rows give the same codes and audio in a batch as alone.

## Discovery

`new Qwen3Tts(onnxDir)` loads one export variant. `new Qwen3Tts(modelDir, onnxDir)` reads the model settings and the tokenizer from `modelDir` instead, such as a PyTorch checkpoint, and rejects an export made from another model type or size. `Qwen3TtsConfig.Load` reads a `config.json`. A variant folder is one that holds `talker.onnx` (`Qwen3TtsConfig.IsModelFolder`). Its `config.json` also has the export settings, such as `max_batch` (`Qwen3TtsConfig.MaxBatch`). `CreateQwen3TtsAsync(path)` loads `path` when it is an export variant. Otherwise `path` is a model config folder, and when `onnxDirectory` is null the factory finds the export with `Qwen3Tts.ResolveOnnxDirectory`. That searches the model config folder and its two parents, each with a `neuralcodecs` folder inside:

```text
Qwen3-TTS-12Hz-{0.6B|1.7B}-{Base|CustomVoice|VoiceDesign}-ONNX/{variant}/
neuralcodecs/Qwen3-TTS-12Hz-{0.6B|1.7B}-{Base|CustomVoice|VoiceDesign}-ONNX/{variant}/
```

- Variants are searched in the order `cuda_fp16`, `cpu_int8`, `cpu_fp32` with a CUDA device and an installed CUDA provider, and `cpu_int8`, `cpu_fp32` otherwise. A variant is selected when it holds `talker.onnx`.
- All variants at one folder level are checked before moving to the parent, so the nearest export wins over a preferred variant further up.
- `ResolveOnnxDirectory` takes an `exportRoot` folder that holds the `-ONNX` folders. It then searches only there.
- `ResolveOnnxDirectory` prefers CUDA variants unless you pass `preferGpu: false`. The factory follows `runtimeOptions`, so it searches only CPU variants by default.
- A missing graph file or invalid `config.json` fails at load with a `LoadException`. The graph files have fixed names. A graph with other input or output names fails when it runs.
- The graphs are not an ONNX Runtime GenAI model. The GenAI Model Builder makes a `genai_config.json` for the talker (`config_only` and `exclude_embeds`, from a Qwen3ForCausalLM config with the talker settings), and GenAI loads `talker.onnx` with it, but cannot create a generator: GenAI feeds token ids and the talker takes embeddings. Each step's input is the sum of the 16 codebook embeddings from the code predictor and a text embedding. `genai_probe.py` in OnnxTools makes the config and repeats the check.
- Older exports hold `qwen3_tts_config.json` or `qwen3_tts_onnx.json` and the checkpoint's `config.json`, or no `config.json`. `migrate_config.py` in OnnxTools writes the single `config.json` and deletes the old files. `--checkpoints` supplies the model settings and tokenizer files for folders without them:

```bash
python migrate_config.py path/to/neuralcodecs --checkpoints path/to/checkpoints
```

## Codec

The codec processes each sequence in one run, with no fixed window. Its two files are shared by all models and are not listed in the export config. By default a `codec` folder holding `codec_encoder.onnx` and `vocoder.onnx` is searched for in the export folder and its two parents, so `neuralcodecs/codec` serves every export in the layout above. The constructor's `codecDir` and the factory's `codecDirectory` select another folder. Without a codec the model fails to load.

[NeuralCodecs/Qwen3-TTS-12Hz-Codec-ONNX](https://huggingface.co/NeuralCodecs/Qwen3-TTS-12Hz-Codec-ONNX) has both files. They are made from the PyTorch 12.5 Hz tokenizer with the codec scripts in [OnnxTools](https://github.com/DillionLowry/OnnxTools/tree/main/Qwen3#codec). Each graph is verified against PyTorch before it is written: decoder samples must be within 0.001, and encoder codes must match exactly.
