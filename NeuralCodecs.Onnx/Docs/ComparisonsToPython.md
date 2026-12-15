# Comparisons with Python

Six TTS model families were compared with their original Python implementations on an RTX 3090, using eight English sentences. Each model ran with greedy decoding and with two sampling seeds. Supertonic ran with two voice styles. Both sides used the same voice, description and sampling settings, and Whisper large-v3 transcribed the output. This is a small test. It does not cover other languages, long text (except for Supertonic) or emotive tags.

| Model | Python reference | Same next token | Clips transcribed exactly (NeuralCodecs, Python) |
|---|---|---|---|
| Chatterbox | [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) | 44% | 24 of 24, 24 of 24 |
| Chatterbox Turbo | [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox) | 55% | 24 of 24, 24 of 24 |
| OmniVoice | [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) | See below | 40 of 40, 40 of 40 |
| OuteTTS | [edwko/OuteTTS](https://github.com/edwko/OuteTTS) prompt and DAC, the model through transformers | 98.9% | 24 of 24, 24 of 24 |
| Orpheus | canopylabs weights with transformers and SNAC | 99.2% | 23 of 24, 24 of 24 |
| Maya1 | maya-research model card code | 98.9% | 24 of 24, 24 of 24 |
| Supertonic | [supertone-inc/supertonic](https://github.com/supertone-inc/supertonic) version 1 example | Not a token model | Not transcribed |

"Same next token" is measured by giving PyTorch the tokens NeuralCodecs has produced so far and checking whether it would choose the same next one. Greedy output diverges after the first difference, so whole sequences rarely match.

- **Chatterbox**: The difference comes from the ONNX export's voice conditioning. When PyTorch is given that conditioning, it agrees on 838 of 850 steps, and the other 12 are near ties. The export also has no classifier-free guidance, which the Python library uses by default. Similarity to the cloned voice is 0.93 to 0.94 on both sides.
- **Chatterbox Turbo**: The export keeps 150 of the 186 voice prompt tokens, computes a different voice conditioning, and appends two end tokens to the text. When PyTorch is given the export's conditioning and text embeddings, it agrees on all 702 steps. Similarity to the cloned voice is 0.87 to 0.88 on both sides.
- **OmniVoice**: The core graph's logits are within 0.00065 of PyTorch. Greedy codes match on 69% of steps for the model's own voice and 82% for a cloned voice. Adding noise of the same size to PyTorch's logits changes 42% of its own codes, so the remaining differences are within that sensitivity. Frame counts always match.
- **OuteTTS**: The fp16 export was compared with fp32 PyTorch, both with the default English speaker. OuteAI's own ONNX export computes its rotary embeddings for the wrong context length, which makes the speech loop or ignore the text. NeuralCodecs downloads a corrected copy, [NeuralCodecs/Llama-OuteTTS-1.0-1B-ONNX](https://huggingface.co/NeuralCodecs/Llama-OuteTTS-1.0-1B-ONNX).
- **Orpheus, Maya1**: The fp16 exports were compared with fp32 PyTorch. Both sides stop at the same point in all greedy clips.
- **Supertonic**: With the same initial noise, all 16 short clips match to floating point precision. Long text is split into chunks. NeuralCodecs trims each chunk to its predicted length, while the Python example trims only the joined audio. With the same trimming, the output is identical.

Audio decoders were also compared on identical tokens, by the mean mel spectrogram difference. For OuteTTS, Orpheus and Maya1 it equals the difference between two Python decodes. For Chatterbox it is about 0.2 dB above that, and for OmniVoice it is 0.01 dB.
