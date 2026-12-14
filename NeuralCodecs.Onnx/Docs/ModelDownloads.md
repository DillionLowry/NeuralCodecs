# Model downloads

The `OnnxModels` factories download model files through `ModelHub`. The factory table and default sources are in the [guide](../README.md#downloading-models).

## Cache

Files are cached under `{owner}--{name}/{revision}` with their repository paths.

- **NeuralCodecs cache:** `%LOCALAPPDATA%\NeuralCodecs\models` on Windows, `~/.cache/neuralcodecs/models` elsewhere. Override with `ModelDownloadOptions.CacheDirectory` or the `NEURALCODECS_CACHE` environment variable.
- **Hugging Face cache:** Hugging Face sources not in the NeuralCodecs cache are read from `HF_HUB_CACHE` (or `hub` in `HF_HOME`, default `~/.cache/huggingface/hub`) when the snapshot of their revision holds the files. Models fetched with `hf download`, `huggingface_hub`, or transformers load without a second download. This cache is never written. Set `ModelDownloadOptions.UseHuggingFaceCache = false` to skip it.

A source whose files are all cached loads without network access. A branch such as `main` is not checked for updates. Pin `Revision` to a commit, or set `ForceDownload`, to refresh it.

## Offline use and mirrors

- `LocalFilesOnly`, or `HF_HUB_OFFLINE=1`, never contacts the hub and fails if a file is absent from both caches.
- `HF_ENDPOINT` selects a mirror.
- `Progress` reports downloaded bytes.

## Authentication

Authentication is left to the Hugging Face tools. Gated repositories (the NeuCodec decoders) require accepting their terms on Hugging Face, then one of:

- Log in with `hf auth login` (the library reads the stored token).
- Set the `HF_TOKEN` environment variable.
- Set `ModelDownloadOptions.AuthToken` (overrides both).

A gated model already fetched with `hf download` loads from the Hugging Face cache without a token.

## Download reliability

- Interrupted downloads resume automatically.
- Every file is verified against the size and hash listed by the hub.
- Concurrent downloads of the same repository wait for each other, including across processes.

## GenAI config

The Orpheus and OuteTTS factories write a tested [genai_config.json](GenAIConfigs/README.md) into the download folder when the download has none. The default Orpheus repository has none. The default OuteTTS repository includes one. Because the Hugging Face cache is read-only, a source without the file always downloads into the NeuralCodecs cache.

## Model sources

Defaults are read from [`Hub/model_sources.json`](../Hub/model_sources.json), embedded in the assembly. To change them without code, set `NEURALCODECS_MODEL_SOURCES` to a file with the same layout.

- Entries can specify a `host` (`HuggingFace`, `GitHub`, or `Url`), `optionalFiles`, and `checksums`.
- Entries with the same name replace the defaults, the rest are kept.
- The variable is read once, on first use of `ModelSources`.
- `ModelSources.Get(name)` looks up a source by name.

Besides Hugging Face repositories, a source can be:

- **GitHub release:** `ModelSource.GitHubRelease` (set `GITHUB_TOKEN` for a higher request limit), cached under `github/` in the cache root.
- **Direct URL:** `ModelSource.FromUrl` with an optional SHA-256, cached under `url/` in the cache root.

## API reference

`ModelSource`, `ModelHub`, and `ModelDownloadOptions` are in `NeuralCodecs.Core.Loading`, shared with the TorchSharp engine. `ModelSources` is in `NeuralCodecs.Onnx.Hub`.

| Method | Description |
|---|---|
| `ModelHub.DownloadAsync(source)` | Downloads without loading and returns the folder for use with a model constructor. |
| `ModelHub.IsCached` | Checks the cache without network access. |
| `ModelHub.GetInfoAsync` | Lists remote files with their sizes. |
| `ModelHub.ClearCache` | Deletes cached repositories. |
