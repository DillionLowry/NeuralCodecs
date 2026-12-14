# Changelog

## 0.5.0

First release of the ONNX engine, on .NET 10 with ONNX Runtime 1.32 and ONNX Runtime GenAI 0.20.

- Packages: `NeuralCodecs.Core`, `NeuralCodecs.Onnx`, and the runtime packages `NeuralCodecs.Onnx.CPU`, `NeuralCodecs.Onnx.GPU.Windows` and `NeuralCodecs.Onnx.GPU.Linux`. Reference one runtime package.
- Codecs: DAC, SNAC, Mimi, NeMo Nano, NeuCodec and the Higgs audio tokenizer.
- Speech-to-text: Parakeet CTC and Nemotron streaming.
- Text-to-speech: Kokoro, Piper, KittenTTS, Qwen3 TTS, Chatterbox, Chatterbox Turbo, OmniVoice, PocketTTS, NeuTTS, OuteTTS, Orpheus, Maya1 and Supertonic.
- Text-to-speech models implement `ITextToSpeech<TOptions>` with `Generate` and `GenerateStreamAsync`. Options are sealed records with nullable properties, so unset values take the model default.
- Speech-to-text models implement `IAutomaticSpeechRecognition`, and every method returns a `Transcription`.
- Every model runs on CPU by default. Pass `OnnxRuntimeOptions.Cuda()` for GPU.
- Model files are not included. The `OnnxModels.Load*Async` factories load local files. The `OnnxModels.Create*Async` factories download them from Hugging Face on first use into a local cache, with a default source for every model in `ModelSources`. The defaults live in an embedded `model_sources.json`, and `NEURALCODECS_MODEL_SOURCES` names a file that replaces entries. The downloader is in `NeuralCodecs.Core.Loading` (`ModelHub`, `ModelSource`, `ModelDownloadOptions`) and also fetches GitHub release assets and plain addresses. The TorchSharp engine uses it too, which replaces `IModelCache`, `DefaultModelCache`, `IModelRepository` and the Hugging Face, GitHub and direct URL repositories. `TorchModelLoader` now takes `ModelDownloadOptions` instead of a cache and a repository. Downloads resume, are checked against the hub's hashes and work offline once cached. The [guide](NeuralCodecs.Onnx/README.md#model-files) lists each model's source and expected files. Each model's weights carry their own license, listed on the source repository.
- `OnnxRuntimeOptions.ExecutionProviderName` selects other ONNX Runtime providers when you bring your own native ONNX Runtime 1.32 build. This is untested.
