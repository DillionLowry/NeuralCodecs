# NeuralCodecs.Onnx third-party notices

These notices apply to the NeuralCodecs.Core, NeuralCodecs.Onnx, NeuralCodecs.Onnx.CPU,
NeuralCodecs.Onnx.GPU.Windows and NeuralCodecs.Onnx.GPU.Linux packages. 

NeuralCodecs.Onnx is licensed under Apache-2.0 (see LICENSE.txt). The sections below list the packages it depends
on and the upstream projects its code was ported from or derived from.

Model weights are not included in any NeuralCodecs package. Each model has its own license,
published with the model files. Check the license of every model you download before using it in a product.

# Package dependencies

License notice for Microsoft.Extensions.Logging.Abstractions
------------------------------------

https://github.com/dotnet/runtime

https://dot.net/

Copyright © Microsoft Corporation. All rights reserved.

Licensed under MIT

Available at https://licenses.nuget.org/MIT


License notice for NAudio (NAudio, NAudio.Core and its platform assemblies)
------------------------------------

https://github.com/naudio/NAudio

Copyright (c) Mark Heath

Licensed under MIT

Available at https://licenses.nuget.org/MIT


License notice for ONNX Runtime (Microsoft.ML.OnnxRuntime, Microsoft.ML.OnnxRuntime.Managed,
Microsoft.ML.OnnxRuntime.Gpu, Microsoft.ML.OnnxRuntime.Gpu.Windows, Microsoft.ML.OnnxRuntime.Gpu.Linux)
------------------------------------

https://github.com/microsoft/onnxruntime

Copyright (c) Microsoft Corporation

Licensed under MIT

Available at https://licenses.nuget.org/MIT

The native ONNX Runtime packages ship their own ThirdPartyNotices.txt, which covers the
libraries linked into the runtime (CUDA, cuDNN, protobuf and others).


License notice for ONNX Runtime GenAI (Microsoft.ML.OnnxRuntimeGenAI, Microsoft.ML.OnnxRuntimeGenAI.Managed,
Microsoft.ML.OnnxRuntimeGenAI.Cuda)
------------------------------------

https://github.com/microsoft/onnxruntime-genai

Copyright (c) Microsoft Corporation.

Licensed under MIT

Available at https://licenses.nuget.org/MIT


License notice for Microsoft.ML.Tokenizers
------------------------------------

https://github.com/dotnet/machinelearning

Copyright (c) .NET Foundation and Contributors

Licensed under MIT

Available at https://licenses.nuget.org/MIT


# Ported upstream logic and embedded data


The following parts of NeuralCodecs.Onnx are C# ports of, or are derived from, the
listed upstream projects. The ported code has been translated to C# and modified to run
on ONNX Runtime. Apache License 2.0 text: https://www.apache.org/licenses/LICENSE-2.0
MIT License text: https://licenses.nuget.org/MIT


License notice for SNAC
------------------------------------

https://github.com/hubertsiuzdak/snac/

Copyright (c) 2023, Descript
Copyright (c) 2024, Hubert Siuzdak

Licensed under MIT

Used in: Models/Codecs/SNAC.cs and the SNAC decoding in Models/Orpheus and Models/Maya1.


License notice for Descript Audio Codec
------------------------------------

https://github.com/descriptinc/descript-audio-codec

Copyright (c) 2023-present, Descript

Licensed under MIT

Used in: Models/Codecs/DAC.cs and the DAC decoding in Models/OuteTTS.


License notice for Kyutai Mimi (moshi)
------------------------------------

https://github.com/kyutai-labs/moshi

Copyright (c) Kyutai

The moshi Python package is licensed under MIT.

Used in: Models/Codecs/Mimi.cs (frame layout, streaming encode and decode logic).


License notice for NeuCodec
------------------------------------

https://github.com/neuphonic/neucodec

Copyright (c) Neuphonic

Licensed under Apache-2.0

Used in: Models/Codecs/NeuCodec*.cs (encoder and decoder pipeline) and Models/NeuTTS.


License notice for NeuTTS
------------------------------------

https://github.com/neuphonic/neutts

Copyright (c) Neuphonic

Licensed under Apache-2.0

Used in: Models/NeuTTS (prompt format, phonemization and the generation pipeline).


License notice for Hugging Face Transformers
------------------------------------

https://github.com/huggingface/transformers

Copyright (c) The HuggingFace Inc. team

Licensed under Apache-2.0

Used in: Models/Codecs/NeuCodecFeatureExtractor.cs, a port of SeamlessM4TFeatureExtractor
as configured by facebook/w2v-bert-2.0.


License notice for Maya1
------------------------------------

https://huggingface.co/maya-research/maya1

Copyright (c) Maya Research

Licensed under Apache-2.0

Used in: Models/Maya1 (prompt format, voice descriptions, SNAC token layout and the
generation pipeline).


License notice for Orpheus TTS
------------------------------------

https://github.com/canopyai/Orpheus-TTS

Copyright (c) Canopy Labs

Licensed under Apache-2.0

Used in: Models/Orpheus (prompt format, voices, emotive tags, SNAC token layout and the
generation pipeline).


License notice for Higgs Audio
------------------------------------

https://github.com/boson-ai/higgs-audio

Copyright (c) Boson AI USA, Inc.

Code licensed under Apache-2.0

Used in: Models/OmniVoice/HiggsAudioCodec.cs
(Higgs Audio v2 tokenizer pipeline).


License notice for OuteTTS
------------------------------------

https://github.com/edwko/OuteTTS

Copyright (c) OuteAI

Licensed under Apache-2.0

Used in: Models/OuteTTS (PromptFormatter, OuteTTSTokenConverter, SpeakerProfile) and
Text/TextChunker.cs, ported from the OuteTTS v3 prompt processor and text chunker.
Embedded resource Models/OuteTTS/default-speaker.json is the upstream default speaker
outetts/version/v3/default_speakers/json/en-female-1-neutral.json, unmodified.


License notice for KittenTTS
------------------------------------

https://github.com/KittenML/KittenTTS

Copyright (c) KittenML

Licensed under Apache-2.0

Used in: Models/KittenTTS (text normalization and the inference pipeline).


License notice for Kokoro
------------------------------------

https://github.com/hexgrad/kokoro

Copyright (c) hexgrad

Licensed under Apache-2.0

https://github.com/thewh1teagle/kokoro-onnx

Copyright (c) 2025 github.com/thewh1teagle

Licensed under MIT

Used in: Models/Kokoro (phoneme tokenization, voice bank loading, and the inference pipeline).


License notice for Chatterbox
------------------------------------

https://github.com/resemble-ai/chatterbox

Copyright (c) 2025 Resemble AI

Licensed under MIT

Used in: Models/Chatterbox (text normalization, tokenization, and the standard and turbo
generation pipelines).


License notice for Qwen3-TTS
------------------------------------

https://github.com/QwenLM/Qwen3-TTS

Copyright 2026 Alibaba Cloud

Licensed under Apache-2.0

Used in: Models/Qwen3 (input construction, tokenization, and the generation pipeline).


License notice for OmniVoice
------------------------------------

https://github.com/k2-fsa/OmniVoice

Copyright 2026 Xiaomi Corp.

Code licensed under Apache-2.0

Used in: Models/OmniVoice (text processing and the generation pipeline). Embedded resource Models/OmniVoice/omnivoice_languages.json is
the LANG_NAME_TO_ID table from omnivoice/utils/lang_map.py, converted to JSON.


License notice for Supertonic
------------------------------------

https://github.com/supertone-inc/supertonic

Copyright (c) 2025 Supertone Inc.

Licensed under MIT

Used in: Models/Supertonic (text processing and the inference pipeline).


License notice for Pocket TTS
------------------------------------

https://github.com/kyutai-labs/pocket-tts

Copyright (c) Kyutai

Licensed under MIT

Used in: Models/PocketTTS (text preparation and the generation pipeline).


License notice for Piper
------------------------------------

https://github.com/rhasspy/piper

Copyright (c) 2022 Michael Hansen

Licensed under MIT

Used in: Models/Piper (voice config format, phoneme-to-ID mapping, and the synthesis pipeline).


License notice for NVIDIA NeMo
------------------------------------

https://github.com/NVIDIA/NeMo

Copyright (c) NVIDIA CORPORATION & AFFILIATES

Licensed under Apache-2.0

Used in: Models/Codecs/NeMoNano.cs, Models/Parakeet and Models/Nemotron (preprocessing and
decoding logic).
