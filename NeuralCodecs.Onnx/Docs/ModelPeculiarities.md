# Model peculiarities

Behavior of the `NeuralCodecs.Onnx` models that a caller or maintainer might not expect.

- [All models](#all-models)
- [Text to speech compared](#text-to-speech-compared)
- [Text to speech by model](#text-to-speech-by-model)
- [Codecs](#codecs)
- [Speech recognition](#speech-recognition)

## All models

### Device and sessions

- Every model defaults to CPU. A `cuda_fp16` or `bf16` export needs `OnnxRuntimeOptions.Cuda()`, otherwise it runs on CPU, where it may fail or be slow.
- A CUDA request that cannot be met falls back to CPU. It writes a trace warning and raises `OnnxSessionFactory.CpuFallback` with the model path and reason. GenAI models raise it only when loading on CUDA fails. A named `ExecutionProviderName` does not fall back.
- Thread spinning is off unless `OnnxRuntimeOptions` enables it. With several sessions, spinning threads slow the next session. The recorded effect of turning it off was 38 s to 7.7 s for Chatterbox on CUDA and 4.2 s to 0.17 s for Supertonic on CPU.
- A CUDA `device_id` provider option that differs from `OnnxRuntimeOptions.Device` is rejected.
- Model instances are safe for concurrent use. Calls run in parallel on shared sessions, and Dispose waits for running calls and open streams. Qwen3 TTS queues every generation for one worker that batches them. See [Errors, threading and disposal](../README.md#errors-threading-and-disposal).

### GenAI models (Maya1, Orpheus, OuteTTS, NeuTTS, Nemotron)

- They reject `ExecutionMode`, `OptimizedModelFilePath` and `ExecutionProviderName`.
- Unset runtime values keep what `genai_config.json` says.
- GenAI `max_length` counts the prompt. The library adds the prompt length to `MaxNewTokens`.
- GenAI needs to be shut down through `OgaHandle` before the process exits, or native teardown can crash.
- On CPU, GenAI appends the end token to the sequence and on CUDA it does not. The library never returns end tokens, so both devices give the same result.

### Text and audio input

- espeak-ng is one instance per process. The first phonemizer sets its configuration, and later `EspeakConfig` values are ignored.
- `AudioFile.ReadWav` is self-contained and behaves the same on every platform. `AudioFile.Load` uses NAudio, so compressed format support depends on the platform.
- Multichannel audio is averaged to mono. `AudioResampler.Resample` matches the torchaudio default. The linear resampler does not filter and can alias.

## Text to speech compared

### Voice, long text and streaming

The default voice, long-text handling and streaming granularity of each model are in the guide under [Voices and long text](../README.md#voices-and-long-text) and [Streaming](../README.md#streaming).

- When generation reaches its length limit before the end of speech, Chatterbox, Maya1, NeuTTS, Orpheus, OuteTTS and Qwen3 TTS log a trace warning and set `AudioResult.ReachedLengthLimit`. In a stream the flag is on the last result, which can be empty when no audio was left. The token methods (`GenerateTokens` and similar) only warn.
- Maya1 logs a separate warning when `DetectRepetitionLoops` ends generation.
- For longer text in Chatterbox, OmniVoice and OuteTTS, streaming can split differently from `Generate`, so the two can sound different even with the same seed. OuteTTS `GenerateStreamAsync` always splits this way, whatever `GenerationType` says.

### Errors that appear after the streaming call returns

`ITextToSpeech` promises that text, option range and disposal errors are thrown by the call. These other errors only appear during enumeration:

| Model | Error |
|---|---|
| Chatterbox | Unreadable reference voice, or a group that does not fit the model's positions. A missing file is reported by the call |
| PocketTTS | Unreadable voice file, or a chunk that does not fit beside a voice given by name or path. A missing file is reported by the call |

Supertonic differs in the other direction. Its call loads the voice style file before returning.

### Seeds and repeatability

| Model | What a seed does or does not guarantee |
|---|---|
| Chatterbox | The seed fixes the speech tokens, so lengths match between runs, but the audio differs in both modes. The conditional decoder exports contain `RandomNormalLike` and `RandomUniformLike` nodes without a seed, and the ONNX Runtime C# API cannot seed them. Each stream group restarts from the same seed |
| KittenTTS, Kokoro | No seed option |
| Maya1, Orpheus | The SNAC decoder adds random noise, so equal tokens need not give equal samples |
| NeuTTS | Each part of split text uses the same seed. Streamed and one-shot audio from one seed have equal length but different samples |
| OmniVoice | One random source covers all chunks of a call |
| OuteTTS | `Chunked` restarts each chunk from the same seed. The seed drives the C# sampler by default and GenAI when `MinP` and the penalty window are off |
| Piper | No seed option. Set `NoiseScale` and `NoiseWScale` to 0 for repeatable output |
| PocketTTS | One random source covers all chunks. With int8, samples depend on the decoder chunk size (about 20 dB SNR between sizes), so streaming does not match `Generate`. fp32 matches within about 6e-7. Temperature 0 removes the noise |
| Qwen3 TTS | Streaming uses streaming text mode. For non-cloned voices `Generate` shows the model all text first, so one seed need not give the same codes |
| Supertonic | One random source covers all chunks of a call |

## Text to speech by model

### Chatterbox

- Standard and Turbo have different defaults. Standard decodes greedily and uses 10 CFM steps. Turbo samples, uses 2 and normalizes the reference voice.
- Because Standard is greedy by default, `Temperature`, `TopK`, `TopP` and `MinP` have no effect until `DoSample` is true. `RepetitionPenalty` applies either way.
- `Exaggeration` applies to Standard only.
- `CfmSteps` only applies to exports with an `n_timesteps` input. The published Standard and Turbo exports have no such input, so it has no effect on them.
- Only the first 10 s of the reference voice are used. Loudness is measured on the whole file first, in the order upstream uses.
- Reference loudness normalization to -27 LUFS is on by default for Turbo, as in the Python Turbo pipeline, and off for Standard.
- Standard allows at most 4100 new tokens.
- The language model cache stays in CPU memory on purpose. Binding it to CUDA doubled the decode time of each step.
- A directory without `config.json` is treated as Standard. A file that cannot be parsed throws.
- The tokenizer type comes from the vocabulary size (above 40000 is Turbo). Text punctuation is normalized by different rules for each type.
- Speech tokens outside the speech vocabulary are dropped.
- The sampling order follows the ONNX model card scripts. The upstream Python Turbo pipeline applies the repetition penalty after temperature, top-k and top-p, so sampled tokens differ from it even with matching random draws.
- A reference voice under 1079 samples at 24 kHz is rejected. A silent reference or one of 5 s or less is accepted with a trace warning. The upstream Turbo pipeline requires more than 5 s.
- The directory constructor requires `tokenizer.json` and checks that `embed_tokens` matches the variant in `config.json`.

### KittenTTS

- English (en-us) only.
- 5000 samples are cut from the end of every chunk.
- The voice style row is picked by the chunk's character count.
- Each voice has a speed prior from `kitten_config.json` that multiplies `Speed`.
- Text cleanup (numbers, abbreviations) is on by default.

### Kokoro

- `Language` defaults to the voice's language, read from the first letter of its name (`a` en-us, `b` en-gb, `e` es, `f` fr-fr, `h` hi, `i` it, `j` ja, `p` pt-br, `z` cmn). Other names use en-us.
- `Speed` is limited to 0.5 to 2.0. Some exports take only a whole number, and the call rejects a fractional speed for them.
- A single word longer than 510 phonemes is split into 510-phoneme pieces, which breaks the word mid-pronunciation.
- `IsPhonemes` skips phonemization. Characters outside the vocabulary are dropped.
- `Trim` removes silence from each phoneme batch, which also affects the pauses between batches.
- Without a `vocabConfigPath`, the vocabulary is searched beside the model and in its parent folder. `FromSession` has no model path and reads from the application directory.

### Maya1

- The voice is a free text description. It cannot contain a double quote.
- The first 2048 samples (one SNAC frame) are dropped as decoder warmup, in both generation methods. This follows the upstream Maya1 reference pipeline. The Orpheus reference decodes without this trim, so Orpheus keeps the first frame although it uses the same SNAC decoder.
- Fewer than 7 audio tokens decode to empty audio with a trace warning.
- `DetectRepetitionLoops` is off by default. Any repeated frame ends generation, even one that the speech needed. It also delays streamed output by six tokens.
- Audio tokens are mapped to codes with a modulo, so every token in the SNAC range is accepted. Orpheus instead rejects a token in the wrong slot.

### NeuTTS

- A reference voice (NeuCodec codes and their transcript) is required. There is no default.
- Input is phonemized as `en-us`.
- Prompt and output share a 2048-token context. The reference voice usually takes several hundred of those tokens.
- `GenerateTokens` and the code stream send the text as one prompt. Only the audio methods split long text.
- The C# defaults add top-p 0.8 and repetition penalty 1.1 to the upstream temperature 1 and top-k 50.
- The model runs on the chosen device, but the NeuCodec decoder defaults to CPU, where the int8 export is fastest.
- The default minimum of 50 new tokens is lowered to `MaxNewTokens` when that is smaller.
- NeuralCodecs exports are built by `export_neutts_to_genai.py` in [OnnxTools](https://github.com/DillionLowry/OnnxTools/tree/main/NeuTTS), which runs the GenAI model builder and corrects its output.
- Use the fp32 or bf16 export. FP16 exports produce NaN logits. Shared KV buffers (`PastPresentShareBuffer`) are off by default and fail with the MultiHeadAttention export.
- Generation fails after 32 non-speech tokens in a row. A healthy model emits only speech tokens until the end token, and NaN logits produce non-speech tokens.
- Concurrent seeded calls on CUDA can differ from the same calls run one at a time. With the MultiHeadAttention export the logits change slightly when calls overlap, and sampling turns that into different codes, sometimes from the first token. Greedy output differed once in 16 calls. On CPU, and with the official GroupQueryAttention export (attention on CPU), concurrent calls match.
- Some sampled runs speak slowly, with long pauses, and take up to about 2.5 times the usual length. The words are correct. Upstream PyTorch NeuTTS Air does the same at a similar rate with an identical prompt (about 1 in 10 runs for a short sentence). Seeds 17 and 23 show it with the `dave` voice. `python_tools/parity/neutts_lengths.py` repeats the comparison.

### OmniVoice

- An unrecognized `Language` logs a warning and generates with automatic detection, as upstream does. An invalid `Instruct` throws `ArgumentException`, from the call itself for streams.
- With no `Voice` and no `Instruct`, the model picks a voice. In long-text and streaming generation, the first chunk becomes the voice reference for the rest.
- `Duration` overrides `Speed`. When text is split, it sets one speech rate, so the total length is approximate.
- When later chunks clone the first one, the speed is not applied again. Upstream applies it twice.
- Voice cloning needs a transcript unless a transcriber was passed to the constructor.
- Reference audio without a transcript can be trimmed. With a transcript it is not trimmed, because the text would no longer match. Over 20 s logs a warning, and 3 to 10 s is recommended.
- `ClassTemperature` defaults to 0 (greedy) but `PositionTemperature` defaults to 5, so default output still varies between unseeded runs.
- If both `Voice` and `RefAudioPath` are set on a request, the path is ignored with a warning.

### Orpheus

- Voice names are fixed (`OrpheusVoices`), and text may hold emotive tags.
- Keep the repetition penalty at 1.1 or higher.
- Generation stops at end-of-speech token 128258 by default. `genai_config.json` lists only a later token, which the model emits 16 to 45 tokens afterwards. The stop token is kept as the last returned token, while Maya1 returns no end token.
- `AddEmotiveTag` accepts only the tags in `OrpheusEmotiveTags.All`.
- The constructor checks that the tokenizer encodes the prompt markers (`<custom_token_3>`, `<|begin_of_text|>`, `<|eot_id|>`, `<custom_token_4>`, `<custom_token_5>`, `<custom_token_1>`) as single tokens.
- A frame with a token in the wrong slot is skipped with a warning, which shortens the audio slightly.
- Beam search scores the whole sequence, including tokens after the stop token that are removed from the result.
- KV buffer sharing matters for speed on some exports. The recorded onnx-community q4f16 result was 181 tokens/s with sharing and 38 without.

### OuteTTS

- The language is read from the text. There is no language option.
- The default voice is `OuteTtsSpeakerProfile.Default`, an English speaker whose words and audio codes fill about 1,800 prompt tokens.
- With `OuteTtsSpeakerProfile.None`, the model's own voice, short text is unreliable. Some short sentences end at once with no audio tokens for every seed (for example "The library closes early on Sundays."), and generation throws `CodecException`. PyTorch does the same. Setting `MinNewTokens` makes it speak, but the output then skips the global feature header for some seeds.
- OuteAI's 1B ONNX export computes its `llama3` RoPE scaling for 131072 positions instead of 8192. NeuralCodecs downloads a corrected copy. `python_tools/fix_llama3_rope.py` makes the same correction to another copy.
- The default min-p and 64-token penalty window are not available in GenAI, so tokens are sampled in C# and logits are copied to the CPU at every step. Set `MinP` and `RepetitionPenaltyRange` to 0 to use GenAI's search.
- Beam search requires both of those to be 0.
- Penalizing the whole context degrades the audio, according to the model card.
- The model context is 8192 tokens.
- Creating a speaker profile needs the DAC encoder and a time for each word, from any recognizer or aligner. Around 15 s or less of reference audio works best, and longer audio logs a warning.
- Only profile interface version 3 is accepted.
- Each concurrent `Batch` chunk has its own KV cache of about 256 MB at 7000 tokens. The recorded throughput gain stops at 4 chunks.
- An audio token without its codebook partner is skipped with a warning.
- A text chunk that produces no audio codes fails the whole request in `Chunked` and `Batch`, so no text is left out of the audio.
- Decoded audio is processed as upstream does: decoded in pieces of 2048 frames (about 27 s), each faded in and out over 15 ms, then normalized to -18 LUFS with a -1 dBFS peak limit. `ApplyPostProcessing = false` returns the raw decoder output.
- `Chunked` decodes the codes of all chunks together, as upstream does. Streams decode and normalize each group separately.

### Piper

- Default scales come from the voice's config file, so they differ between voices. The sample rate does too.
- `StartGeneration` and `TryGenerateNext` share one sentence queue per instance, so use them from one thread. `Generate` and each stream have their own queue and do not affect it.
- A chunk from `TryGenerateNext` uses internal buffers that the next call overwrites.
- Sentence splitting works from punctuation in the phoneme text, because stock espeak-ng has no terminator API.
- Per-phoneme sample counts are only available from voices patched with upstream's alignment patch.
- `PhonemeCodepoints` is longer than `PhonemeIds` and is not indexed like it.

### PocketTTS

- Predefined voice files come from `languages/{bundle}/embeddings` of the public `kyutai/pocket-tts-without-voice-cloning` repository, which `CreatePocketTtsAsync` downloads. With a constructor, pass their folder as `voicesDirectory`.
- The voice, a chunk's text tokens and its output frames share the cache (1000 positions in published bundles). A long reference voice leaves less room for speech.
- An estimated frame limit is shortened to fit. An explicit `MaxFrames` that does not fit is rejected.
- All chunks are checked before any audio is generated.
- A voice given by name or path is prepared again for each call. Use `CreateVoice` and `PreparedVoice` to reuse it.
- Use fp32 when streamed and one-shot samples need to match. See the seeds table.

### Qwen3 TTS

- The model type decides which voice option is valid. Base clones a `Voice`, CustomVoice takes a `Speaker` (and `Instruct`), and VoiceDesign takes an `Instruct`.
- Unknown speakers and languages are rejected.
- `Qwen3Tts` runs only NeuralCodecs exports (from `export_qwen3.py` in [OnnxTools](https://github.com/DillionLowry/OnnxTools/tree/main/Qwen3)). An onnx-community export or the original nine-graph export (`onnx_kv_06b`, `onnx_kv`) has no `talker.onnx` and fails to load with a `LoadException`. A NeuralCodecs export missing the talker, code predictor or codec also fails at load.
- In-context cloning (a `Voice` with a transcript) uses streaming text mode, matching the official defaults. Other requests use non-streaming text mode, except in `GenerateStream` and `GenerateStreamAsync`. Each request in a batch keeps its own mode.
- `GenerateBatch` runs up to `BatchSize` requests (default 16, at most `MaxBatchSize`) in one generation loop. Batch memory, batched precision on CUDA (including `ORT_CUDA_GEMM_OPTIONS=2`) and batch-1 exports are covered in [Qwen3 TTS details](Qwen3TTS.md#batches).
- The talker and code predictor run the same graphs on CPU and CUDA. On CUDA, each decode step and code predictor call replays a captured CUDA graph, one per batch size. KV buffers grow in steps of 1,024 positions, and each growth captures new graphs. Copying to and from the fixed GPU buffers registers the ONNX Runtime CUDA provider library with the environment once per process (`OrtDeviceCopy`).
- The code predictor samples in the graph with uniforms from the request's `Random`, so seeded runs repeat. The speaker encoder takes a mel spectrogram computed in C#.
- In `cpu_int8` only the talker has int8 weights. The talker's first code can differ from fp32 where the top two logits are close.
- The codec decoder can move to CPU for the rest of the instance's life after a GPU out of memory error. This raises `OnnxSessionFactory.CpuFallback` with `CpuFallbackReason.GpuOutOfMemory`.
- `GenerateStreamAsync` always decodes audio and rejects `DecodeChunks = false`. Use `GenerateStream` for codes only. Its chunks carry `ReachedLengthLimit` too.

### Supertonic

- Defaults are 5 denoising steps and speed 1.05. A speed of 1.0 is therefore slightly slower than the default.
- `Generate` takes a style with one voice. `GenerateBatch` needs one voice per text and does not split long text.
- Each chunk is cut to its predicted duration, and silence is added between chunks.
- Some punctuation and symbols are replaced before tokenizing, and a period is added when the text has no ending punctuation.
- Style dimensions that the graph leaves dynamic are not checked.

## Codecs

| Codec | Output length of `Run` | Notes |
|---|---|---|
| DAC | Trimmed to the input | The library zero-pads to whole frames. The exports would otherwise drop a partial frame and fail on very short input |
| SNAC | Trimmed to the input | 3 levels at 24 kHz and 4 at 32 and 44.1 kHz. Only 44.1 kHz of the 4-level models is published as ONNX. The decoder adds random noise |
| Mimi | Trimmed to the input | 12.5 frames per second |
| NeMo Nano | Trimmed to the input | `Decode` and `DecodeOrt` return whole frames, including the padding. The variant is chosen by codebook count |
| NeuCodec | Up to 20 ms short | Input is 16 kHz and output is 24 kHz. N codes give (N - 1) x 480 samples. Encoding needs the locally exported encoder |
| Higgs (OmniVoice) | Trimmed to the input | Four graphs, with an internal resample to 16 kHz for the semantic encoder |

- When no config is passed, codecs read `config.json` and fall back to a preset that matches the model's codebook count.
- A config's `Validate` throws `ConfigurationException`. The DAC, SNAC, Mimi, NeMo Nano and NeuCodec constructors report an invalid config as a `LoadException` that holds it.
- Decoder-only instances come from the static `FromDecoder` method of each codec. The constructors always take an encoder and a decoder path.
- The NeuCodec decoder uses attention without a padding mask. Padding or batching sequences changes their audio, and the int8 export shares one activation scale across a batch. The public `Decode` takes one sequence, so decode several sequences one at a time.
- SNAC chunks need 4 frames of context on each side to match a full decode. `SnacStreamDecoder` handles this.

## Speech recognition

### Parakeet CTC

- Audio longer than 60 s is encoded in overlapping windows. Encoder memory grows with the square of the window length.
- Audio shorter than `MinDuration` (0.1 s) throws, but empty audio is accepted.
- The export returns NaN when padded frames are masked, so padding stays visible to the encoder. Batched results can differ slightly from unbatched ones. `BatchSize` defaults to 1.
- The last feature frame that Hugging Face masks out is left out instead, for the same reason.
- `ConfidenceThreshold` removes words whose mean token confidence is below it. The default of 0 keeps every word.
- Beam search has no language model. `BeamWidth` defaults to 1, so set it when choosing beam search without the preset.
- A batch tries every file, then throws `TranscriptionBatchException` with the successful results and the failures.
- `ParakeetConfig` metadata is descriptive and is not read from the model files.

### Nemotron streaming ASR

- Silero VAD is turned off on every device. GenAI crashes on CUDA with it (confirmed through 0.20.0), and results should not depend on the device.
- `languageIndex` accepts 0 to 127.
- A stream cannot be reused after it is flushed or after cancellation part way through audio.
- Disposing the model also disposes its open streams.
