using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Sampling;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;

namespace NeuralCodecs.Onnx.Models
{
    /// <summary>
    /// Result of codec generation containing codes and optional hidden states.
    /// </summary>
    internal class GenerationResult
    {
        /// <summary>
        /// Codec codes for each batch element: (codes array, frame count, group count).
        /// </summary>
        public List<(long[] Codes, int Frames, int Groups)> Codes { get; set; } = [];

        /// <summary>
        /// Hidden states for each batch element: (hidden array, frame count, hidden dimension).
        /// </summary>
        public List<(float[] Hidden, int Frames, int HidDim)> Hidden { get; set; } = [];
    }

    /// <summary>
    /// Output from the streaming generation core: per-batch code chunks plus complete result on
    /// final yield.
    /// </summary>
    internal class StreamingCoreOutput
    {
        /// <summary>
        /// Per-batch-element code chunks for frames generated since last yield. Index corresponds
        /// to batch element index.
        /// </summary>
        public CodeChunk[] Chunks { get; set; } = [];

        /// <summary>
        /// The complete generation result on the final yield. This equals the result returned by
        /// non-streaming <see cref="GenerationResult"/>.
        /// </summary>
        public GenerationResult? Result { get; set; }
    }

    /// <summary>
    /// Talker (decoder) model for generating codec codes from text embeddings and speaker
    /// embeddings. It performs autoregressive generation with prefill and streaming decode steps.
    /// It supports streaming and non-streaming generation and pre-allocates buffers.
    /// </summary>
    internal class Talker : IQwen3Talker
    {
        private readonly Qwen3TTSConfig.TalkerConfig _config;
        private readonly OrtSession _prefill;
        private readonly OrtSession _decode;
        private readonly OrtSession _codePredictor;
        private readonly TalkerEmbeddings _embeddings;
        private readonly Random _rng;
        private readonly RunOptions _runOpts = new RunOptions();

        private readonly string[] _decodePastNames;
        private readonly string[] _decodeKvOutNames;
        private readonly bool _gpuAvailable;

        private OrtIoBinding? _ioBinding;

        private OrtValue[]? _kvCache;

        // Set while a generation owns the buffers and bindings above.
        private bool _generating;
        private OrtMemoryInfo? _gpuMem;
        private OrtMemoryInfo? _cpuMem;

        // Decode inputs are overwritten per call and reuse the dictionary.
        private readonly Dictionary<string, OrtValue> _decodeInputs;

        private readonly Dictionary<string, OrtValue> _prefillInputs = new(2);
        private readonly Dictionary<string, OrtValue> _cpInputs = new(2);

        // Reuses embedding sequence buffers across generation steps.
        private EmbedSeqScratch? _embedSeqScratch;

        private OrtValue? _genStepOrt;       // [batch] int64, reused for each group
        private long[]? _subcodeIds;         // [batch * (numGroups-1)], reused each step

        // Pre-allocated decode-step output buffers
        private OrtValue? _preLogits;        // [batch, 1, V], reused decode logits

        private OrtValue? _preHidden;        // [batch, 1, D], reused decode hidden
        private OrtValue? _lastHidOrt;       // [batch, 1, D], reused for WriteSlot(0)
        private OrtValue? _nextIds2D;        // [batch, 1] long, reused for codec embed input
        private OrtValue? _subNextIds2D;     // [batch, 1] long, reused for code predictor embed input
        private readonly string[] _cpOutputNames;

        /// <summary>
        /// Gets the embeddings instance for text/codec projection.
        /// </summary>
        public TalkerEmbeddings Embeddings => _embeddings;

        /// <inheritdoc/>
        ITalkerEmbeddings IQwen3Talker.Embeddings => _embeddings;

        /// <inheritdoc/>
        public bool SupportsBatch => true;

        /// <summary>
        /// Initializes the Talker model with ONNX sessions.
        /// </summary>
        /// <param name="config">Talker configuration.</param>
        /// <param name="onnxDir">
        /// Directory containing talker_prefill.onnx, talker_decode.onnx, and code_predictor.onnx.
        /// </param>
        /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
        public Talker(Qwen3TTSConfig.TalkerConfig config, string onnxDir, OnnxRuntimeOptions? runtimeOptions = null)
        {
            _config = config;
            var prov = Qwen3Runtime.Resolve(runtimeOptions);
            _rng = new Random();
            try
            {
                _prefill = new OrtSession($"{onnxDir}/talker_prefill.onnx", prov);
                _decode = new OrtSession($"{onnxDir}/talker_decode.onnx", prov);
                _codePredictor = new OrtSession($"{onnxDir}/code_predictor.onnx", prov);
                _embeddings = new TalkerEmbeddings(onnxDir, prov);

                _decodePastNames = _decode.InputNames.Length > 2 ? [.. _decode.InputNames.Skip(2)] : [];
                _decodeKvOutNames = _decode.OutputNames.Length > 2 ? [.. _decode.OutputNames.Skip(2)] : [];
                // The session may have fallen back to CPU, so this checks where it actually runs.
                _gpuAvailable = OnnxSessionFactory.RunsOnCuda(_decode.Session);
            }
            catch
            {
                // Dispose tolerates the fields that were never assigned.
                Dispose();
                throw;
            }

            _decodeInputs = new Dictionary<string, OrtValue>(_decodePastNames.Length + 2);
            _cpOutputNames = ["logits"];
        }

        /// <summary>
        /// Non-streaming generation: runs the full autoregressive loop and returns the complete
        /// result. Delegates to the streaming core and collects all chunks.
        /// </summary>
        public GenerationResult GenerateCodes(
            OrtValue inputsEmbeds,
            OrtValue attentionMask,
            OrtValue trailingTextHidden,
            OrtValue ttsPadEmbed,
            int maxNewTokens,
            bool doSample, int topK, float topP, float temperature,
            float repetitionPenalty,
            int eosTokenId, int[] suppressTokens,
            bool subDoSample, int subTopK, float subTopP, float subTemperature,
            int? seed = null,
            CancellationToken cancellationToken = default,
            IReadOnlyList<TalkerSampling>? rowSampling = null)
        {
            // Request the maximum chunk size so the loop receives only the final result.
            GenerationResult? result = null;
            foreach (var chunk in GenerateCodesCore(
                inputsEmbeds, attentionMask, trailingTextHidden, ttsPadEmbed,
                maxNewTokens, doSample, topK, topP, temperature,
                repetitionPenalty, eosTokenId, suppressTokens,
                subDoSample, subTopK, subTopP, subTemperature,
                chunkSizeFrames: int.MaxValue, seed, cancellationToken, rowSampling))
            {
                result = chunk.Result;
            }
            return result ?? new GenerationResult
            {
                Codes = [],
                Hidden = []
            };
        }

        /// <summary>
        /// Streaming generation: yields <see cref="CodeChunk"/> every <paramref
        /// name="chunkSizeFrames"/> frames. Each chunk contains per-batch-element codes for the
        /// frames generated since the last yield. The final chunk has <see
        /// cref="StreamingCoreOutput.Result"/> populated with the complete <see
        /// cref="GenerationResult"/> (identical to what <see cref="GenerateCodes"/> returns).
        /// </summary>
        public IEnumerable<StreamingCoreOutput> GenerateCodesStreaming(
            OrtValue inputsEmbeds,
            OrtValue attentionMask,
            OrtValue trailingTextHidden,
            OrtValue ttsPadEmbed,
            int maxNewTokens,
            bool doSample, int topK, float topP, float temperature,
            float repetitionPenalty,
            int eosTokenId, int[] suppressTokens,
            bool subDoSample, int subTopK, float subTopP, float subTemperature,
            int chunkSizeFrames,
            int? seed = null,
            CancellationToken cancellationToken = default)
        {
            return GenerateCodesCore(
                inputsEmbeds, attentionMask, trailingTextHidden, ttsPadEmbed,
                maxNewTokens, doSample, topK, topP, temperature,
                repetitionPenalty, eosTokenId, suppressTokens,
                subDoSample, subTopK, subTopP, subTemperature,
                chunkSizeFrames, seed, cancellationToken, rowSampling: null);
        }

        /// <summary>
        /// Core autoregressive loop that yields intermediate code chunks for streaming and produces
        /// the complete <see cref="GenerationResult"/> on the final yield.
        /// </summary>
        /// <exception cref="InvalidOperationException">
        /// Another generation on this instance has not finished. Its buffers are shared.
        /// </exception>
        private IEnumerable<StreamingCoreOutput> GenerateCodesCore(
            OrtValue inputsEmbeds,
            OrtValue attentionMask,
            OrtValue trailingTextHidden,
            OrtValue ttsPadEmbed,
            int maxNewTokens,
            bool doSample, int topK, float topP, float temperature,
            float repetitionPenalty,
            int eosTokenId, int[] suppressTokens,
            bool subDoSample, int subTopK, float subTopP, float subTemperature,
            int chunkSizeFrames,
            int? seed,
            CancellationToken cancellationToken,
            IReadOnlyList<TalkerSampling>? rowSampling)
        {
            if (_generating)
                throw new InvalidOperationException(
                    "Another generation on this instance is still running. Finish or dispose its stream first.");

            var embedInfo = inputsEmbeds.GetTensorTypeAndShape();
            int batch = (int)embedInfo.Shape[0];

            if (rowSampling is not null && rowSampling.Count != batch)
                throw new ArgumentException($"Expected {batch} sampling entries, got {rowSampling.Count}.", nameof(rowSampling));

            // Each row of a batch keeps its own settings and random source.
            var shared = new TalkerSampling(
                doSample, topK, topP, temperature, repetitionPenalty,
                subDoSample, subTopK, subTopP, subTemperature, seed);
            var sharedRng = seed.HasValue ? new Random(seed.Value) : _rng;
            var sampling = new TalkerSampling[batch];
            var rngs = new Random[batch];
            var penalize = false;
            for (int b = 0; b < batch; b++)
            {
                sampling[b] = rowSampling?[b] ?? shared;
                rngs[b] = rowSampling is null ? sharedRng
                    : sampling[b].Seed is { } rowSeed ? new Random(rowSeed) : _rng;
                penalize |= sampling[b].RepetitionPenalty != 1f;
            }
            var nextIds = new long[batch];
            var subNext = new long[batch];
            int hidDim = (int)embedInfo.Shape[2];
            int numGroups = _config.NumCodeGroups;

            var trailInfo = trailingTextHidden.GetTensorTypeAndShape();
            int trailLen = (int)trailInfo.Shape[1];

            OrtValue? curEmbeds = OrtTensor.CloneFloat(inputsEmbeds);
            var mask = new GrowableMask(attentionMask, maxNewTokens);
            GrowableEmbeds? growEmbeds = null;

            int talkerV = _config.VocabSize;
            var mainScratch = new SamplingScratch(talkerV, batch);
            var codecSumOrt = OrtTensor.AllocFloat([batch, 1, hidDim]);

            OrtValue? histOrt = null;
            int histCapT = 0, histCurrentT = 0;

            var allCodesFlat = new long[batch * maxNewTokens * numGroups];
            var allHiddenFlat = new float[batch * maxNewTokens * hidDim];
            int stepsFilled = 0;

            int lastChunkEnd = 0; // stepsFilled at the time of last yield

            var finished = new bool[batch];

            // Reserve numGroups + 1 scratch slots: the hidden state, first embedding, and sub-embeddings.
            _embedSeqScratch ??= new EmbedSeqScratch(batch, hidDim, numGroups + 1);
            _embedSeqScratch.EnsureCapacity(batch, hidDim, numGroups + 1);

            _genStepOrt ??= OrtTensor.AllocLong([batch]);

            int subIdLen = batch * (numGroups - 1);
            if (_subcodeIds == null || _subcodeIds.Length < subIdLen)
                _subcodeIds = new long[subIdLen];

            OrtValue? logitsOrt = null, hiddenOrt = null;
            KvOutputs? pastKvs = null;
            SamplingScratch? subScratch = null;
            bool useIoBinding = false;

            _generating = true;
            try
            {
                var initMask = mask.CreateView();
                (logitsOrt, hiddenOrt, pastKvs) = RunPrefill(curEmbeds, initMask);
                initMask.Dispose();

                var lif = logitsOrt.GetTensorTypeAndShape();
                talkerV = (int)lif.Shape[2];
                mainScratch.EnsureCapacity(batch, talkerV);

                // Pre-allocate reusable decode-step buffers.
                EnsureDecodeBuffers(batch, talkerV, hidDim);

                if (_gpuAvailable && _decodePastNames.Length > 0)
                {
                    try { InitIoBinding(); useIoBinding = true; }
                    catch (Exception ex)
                    {
                        Trace.TraceWarning(
                            $"Qwen3 talker IO binding failed. The KV cache is copied through host memory each step: {ex.Message}");
                        CleanupIoBinding();
                    }
                }

                // Initialize hot-loop embed buffers. Use IO binding on GPU and pre-allocated output on CPU.
                // Callers mutate the ID buffers in place during each step.
                _embeddings.InitHotLoop(batch, hidDim, _gpuAvailable, _nextIds2D, _subNextIds2D);

                for (int step = 0; step < maxNewTokens; step++)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    var ls = logitsOrt.GetTensorTypeAndShape();
                    int S = (int)ls.Shape[1];
                    int V = (int)ls.Shape[2];

                    var logitsSpan = logitsOrt.GetTensorDataAsSpan<float>();
                    for (int b = 0; b < batch; b++)
                    {
                        ReadOnlySpan<long> history = histOrt is null
                            ? default
                            : histOrt.GetTensorDataAsSpan<long>().Slice(b * histCapT, histCurrentT);
                        var row = sampling[b];
                        nextIds[b] = SamplingUtils.SampleSingle(
                            logitsSpan.Slice((b * S + S - 1) * V, V), history,
                            row.RepetitionPenalty, suppressTokens,
                            row.DoSample, row.TopK, row.TopP, row.Temperature,
                            mainScratch, rngs[b]);
                    }

                    if (penalize)
                    {
                        if (histOrt == null)
                        {
                            int initCap = Math.Min(32, maxNewTokens);
                            histOrt = OrtTensor.AllocLong([batch, initCap]);
                            histCapT = initCap;
                        }
                        else if (histCurrentT >= histCapT)
                        {
                            int newCap = histCapT * 2;
                            var newHist = OrtTensor.AllocLong([batch, newCap]);
                            var src = histOrt.GetTensorDataAsSpan<long>();
                            var dst = newHist.GetTensorMutableDataAsSpan<long>();
                            for (int b = 0; b < batch; b++)
                                src.Slice(b * histCapT, histCurrentT)
                                   .CopyTo(dst.Slice(b * newCap, histCurrentT));
                            histOrt.Dispose();
                            histOrt = newHist;
                            histCapT = newCap;
                        }

                        var histSpan = histOrt.GetTensorMutableDataAsSpan<long>();
                        for (int b = 0; b < batch; b++)
                            histSpan[b * histCapT + histCurrentT] = nextIds[b];
                        histCurrentT++;
                    }

                    for (int b = 0; b < batch; b++)
                        if (finished[b]) nextIds[b] = eosTokenId;
                    for (int b = 0; b < batch; b++)
                        if (nextIds[b] == eosTokenId) finished[b] = true;

                    if (logitsOrt != _preLogits) logitsOrt.Dispose();
                    logitsOrt = null;

                    nextIds.AsSpan(0, batch).CopyTo(_nextIds2D.GetTensorMutableDataAsSpan<long>());
                    // Use the hot embedding path and pre-allocated output buffer.
                    var firstEmb = _embeddings.CodecEmbedHot();

                    ExtractLastFrameInto(hiddenOrt, batch, hidDim, allHiddenFlat, stepsFilled * batch * hidDim);
                    if (hiddenOrt != _preHidden) hiddenOrt.Dispose();
                    hiddenOrt = null;

                    var sumSpan = codecSumOrt.GetTensorMutableDataAsSpan<float>();
                    firstEmb.GetTensorDataAsSpan<float>().CopyTo(sumSpan);

                    new ReadOnlySpan<float>(allHiddenFlat, stepsFilled * batch * hidDim, batch * hidDim)
                        .CopyTo(_lastHidOrt.GetTensorMutableDataAsSpan<float>());
                    _embedSeqScratch.WriteSlot(0, _lastHidOrt);
                    _embedSeqScratch.WriteSlot(1, firstEmb);

                    var subcodeSpan = _subcodeIds.AsSpan(0, subIdLen);

                    for (int g = 0; g < numGroups - 1; g++)
                    {
                        _genStepOrt.GetTensorMutableDataAsSpan<long>().Fill(g);

                        // Copy only the current prefix instead of rebuilding the embedding chain.
                        using var embedView = _embedSeqScratch.ViewUpTo(g + 2);

                        _cpInputs[_codePredictor.InputNames[0]] = embedView;
                        _cpInputs[_codePredictor.InputNames[1]] = _genStepOrt;
                        using var subRes = _codePredictor.Run(_runOpts, _cpInputs, _cpOutputNames);

                        var subShape = subRes[0].GetTensorTypeAndShape();
                        int subV = (int)subShape.Shape[^1];

                        subScratch ??= new SamplingScratch(subV, batch);
                        subScratch.EnsureCapacity(batch, subV);

                        var subLogits = subRes[0].GetTensorDataAsSpan<float>();
                        for (int b = 0; b < batch; b++)
                        {
                            var row = sampling[b];
                            subNext[b] = SamplingUtils.SampleSingle(
                                subLogits.Slice(b * subV, subV), default, 1f, null,
                                row.SubDoSample, row.SubTopK, row.SubTopP, row.SubTemperature,
                                subScratch, rngs[b]);
                        }

                        for (int b = 0; b < batch; b++)
                            subcodeSpan[b * (numGroups - 1) + g] = subNext[b];

                        // Reuse the [batch, 1] input and pre-allocated hot embedding output.
                        subNext.AsSpan(0, batch).CopyTo(_subNextIds2D.GetTensorMutableDataAsSpan<long>());
                        var subEmb = _embeddings.CodePredictorEmbedHot(g);

                        var subSpan = subEmb.GetTensorDataAsSpan<float>();
                        for (int i = 0; i < sumSpan.Length; i++) sumSpan[i] += subSpan[i];

                        _embedSeqScratch.WriteSlot(g + 2, subEmb);
                    }

                    var trailSrc = step < trailLen ? trailingTextHidden : ttsPadEmbed;
                    var tsi = trailSrc.GetTensorTypeAndShape();
                    int trailS = (int)tsi.Shape[1];
                    int frameIdx = step < trailLen ? step : 0;
                    var trailSpan = trailSrc.GetTensorDataAsSpan<float>();

                    for (int b = 0; b < batch; b++)
                    {
                        var frame = trailSpan.Slice((b * trailS + frameIdx) * hidDim, hidDim);
                        var dst = sumSpan.Slice(b * hidDim, hidDim);
                        for (int d = 0; d < hidDim; d++) dst[d] += frame[d];
                    }

                    int codeBase = stepsFilled * batch * numGroups;
                    for (int b = 0; b < batch; b++)
                    {
                        allCodesFlat[codeBase + b * numGroups] = nextIds[b];
                        for (int g = 0; g < numGroups - 1; g++)
                            allCodesFlat[codeBase + b * numGroups + g + 1] = subcodeSpan[b * (numGroups - 1) + g];
                    }
                    stepsFilled++;

                    bool allDone = AllFinished(finished);
                    bool isLastStep = allDone || step == maxNewTokens - 1;
                    int framesSinceLastChunk = stepsFilled - lastChunkEnd;

                    if (framesSinceLastChunk >= chunkSizeFrames || isLastStep)
                    {
                        var chunks = ExtractChunksForBatch(
                            allCodesFlat, batch, numGroups, lastChunkEnd, stepsFilled, eosTokenId, isLastStep);
                        lastChunkEnd = stepsFilled;

                        var output = new StreamingCoreOutput { Chunks = chunks };

                        if (isLastStep)
                        {
                            output.Result = BuildResult(
                                allCodesFlat, allHiddenFlat, stepsFilled, batch, numGroups, hidDim, eosTokenId);
                        }

                        yield return output;
                    }

                    // Check completion without allocating a LINQ delegate.
                    if (allDone) break;

                    bool hasKv = (pastKvs != null || _kvCache != null) && _decodePastNames.Length > 0;

                    mask.Append();

                    if (!hasKv)
                    {
                        if (growEmbeds == null)
                        {
                            // Release curEmbeds after growEmbeds takes ownership of the sequence.
                            var initialEmbeds = curEmbeds
                                ?? throw new InvalidOperationException("The prefill embeddings were already released.");
                            growEmbeds = new GrowableEmbeds(initialEmbeds, maxNewTokens);
                            initialEmbeds.Dispose();
                            curEmbeds = null;
                        }
                        growEmbeds.AppendFrame(codecSumOrt.GetTensorDataAsSpan<float>());
                        pastKvs?.Dispose(); pastKvs = null;
                        using var embedOrt = growEmbeds.CreateView();
                        using var maskOrt = mask.CreateView();
                        (logitsOrt, hiddenOrt, pastKvs) = RunPrefill(embedOrt, maskOrt);
                    }
                    else if (useIoBinding)
                    {
                        bool isFirst = _kvCache == null;
                        using var maskOrt = mask.CreateView();
                        RunDecodeStepBound(codecSumOrt, maskOrt, isFirst ? pastKvs : null,
                            out logitsOrt, out hiddenOrt);
                        if (isFirst) { pastKvs?.Dispose(); pastKvs = null; }
                    }
                    else
                    {
                        using var maskOrt = mask.CreateView();
                        _decodeInputs[_decode.InputNames[0]] = codecSumOrt;
                        _decodeInputs[_decode.InputNames[1]] = maskOrt;
                        if (pastKvs != null)
                            for (int i = 0; i < _decodePastNames.Length && i < pastKvs.Count; i++)
                                _decodeInputs[_decodePastNames[i]] = pastKvs[i];

                        // The new cache stays in the run's own outputs. The previous one is released.
                        var decRes = _decode.Run(_runOpts, _decodeInputs);
                        pastKvs?.Dispose();
                        pastKvs = new KvOutputs(decRes, 2);

                        // Copy logits and hidden states into the pre-allocated buffers.
                        decRes[0].GetTensorDataAsSpan<float>().CopyTo(_preLogits.GetTensorMutableDataAsSpan<float>());
                        decRes[1].GetTensorDataAsSpan<float>().CopyTo(_preHidden.GetTensorMutableDataAsSpan<float>());
                        logitsOrt = _preLogits;
                        hiddenOrt = _preHidden;
                    }
                }
            }
            finally
            {
                subScratch?.Dispose();
                histOrt?.Dispose();
                codecSumOrt.Dispose();
                mainScratch.Dispose();
                // Dispose these buffers only when they are not instance-owned pre-allocated buffers.
                if (logitsOrt != null && logitsOrt != _preLogits) logitsOrt.Dispose();
                if (hiddenOrt != null && hiddenOrt != _preHidden) hiddenOrt.Dispose();
                CleanupIoBinding();
                _embeddings.CleanupHotLoop();
                pastKvs?.Dispose();
                curEmbeds?.Dispose();
                _generating = false;
            }
        }

        private (OrtValue logitsOrt, OrtValue hiddenOrt, KvOutputs pastKvs)
            RunPrefill(OrtValue embeds, OrtValue mask)
        {
            _prefillInputs[_prefill.InputNames[0]] = embeds;
            _prefillInputs[_prefill.InputNames[1]] = mask;
            var res = _prefill.Run(_runOpts, _prefillInputs);
            try
            {
                return (OrtTensor.CloneFloat(res[0]), OrtTensor.CloneFloat(res[1]), new KvOutputs(res, 2));
            }
            catch
            {
                res.Dispose();
                throw;
            }
        }

        /// <summary>
        /// The KV cache outputs of one run, which start at output <paramref name="first"/>. Owns the
        /// run's results, so the cache is fed to the next step without being copied.
        /// </summary>
        private sealed class KvOutputs(IDisposableReadOnlyCollection<OrtValue> results, int first) : IDisposable
        {
            public int Count => Math.Max(0, results.Count - first);

            public OrtValue this[int index] => results[first + index];

            public void Dispose() => results.Dispose();
        }

        [MemberNotNull(nameof(_ioBinding), nameof(_gpuMem), nameof(_cpuMem))]
        private void InitIoBinding()
        {
            CleanupIoBinding();
            _ioBinding = _decode.CreateIoBinding();
            _gpuMem = OnnxSessionFactory.CreateDeviceMemoryInfo(_decode.Session);
            _cpuMem = new OrtMemoryInfo("Cpu", OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);
        }

        private void RunDecodeStepBound(
            OrtValue codecOrt, OrtValue maskOrt,
            KvOutputs? initialPast,
            out OrtValue logitsOrt, out OrtValue hiddenOrt)
        {
            if (_ioBinding == null || _cpuMem == null || _gpuMem == null)
                throw new InvalidOperationException("IO binding is not initialized.");
            if (_preLogits == null || _preHidden == null)
                throw new InvalidOperationException("Decode buffers are not allocated.");

            _ioBinding.ClearBoundInputs();
            _ioBinding.ClearBoundOutputs();

            _ioBinding.BindInput(_decode.InputNames[0], codecOrt);
            _ioBinding.BindInput(_decode.InputNames[1], maskOrt);

            if (_kvCache != null)
                for (int i = 0; i < _decodePastNames.Length && i < _kvCache.Length; i++)
                    _ioBinding.BindInput(_decodePastNames[i], _kvCache[i]);
            else if (initialPast != null)
                for (int i = 0; i < _decodePastNames.Length && i < initialPast.Count; i++)
                    _ioBinding.BindInput(_decodePastNames[i], initialPast[i]);

            // Copy CPU outputs into pre-allocated buffers.
            _ioBinding.BindOutputToDevice(_decode.OutputNames[0], _cpuMem);
            _ioBinding.BindOutputToDevice(_decode.OutputNames[1], _cpuMem);
            for (int i = 0; i < _decodeKvOutNames.Length; i++)
                _ioBinding.BindOutputToDevice(_decodeKvOutNames[i], _gpuMem);

            _ioBinding.SynchronizeBoundInputs();
            var results = _decode.RunWithBoundResults(_runOpts, _ioBinding);
            _ioBinding.SynchronizeBoundOutputs();

            results[0].GetTensorDataAsSpan<float>().CopyTo(_preLogits.GetTensorMutableDataAsSpan<float>());
            results[1].GetTensorDataAsSpan<float>().CopyTo(_preHidden.GetTensorMutableDataAsSpan<float>());
            logitsOrt = _preLogits;
            hiddenOrt = _preHidden;
            results[0].Dispose();
            results[1].Dispose();

            DisposeKvCache();
            int kvCount = Math.Min(_decodePastNames.Length, _decodeKvOutNames.Length);
            var kvCache = new OrtValue[kvCount];
            for (int i = 0; i < kvCount; i++)
                kvCache[i] = results[i + 2];
            _kvCache = kvCache;
        }

        private void DisposeKvCache()
        {
            if (_kvCache == null) return;
            foreach (var v in _kvCache) v?.Dispose();
            _kvCache = null;
        }

        private void CleanupIoBinding()
        {
            DisposeKvCache();
            _ioBinding?.Dispose(); _ioBinding = null;
            _gpuMem?.Dispose(); _gpuMem = null;
            _cpuMem?.Dispose(); _cpuMem = null;
        }

        private static void ExtractLastFrameInto(OrtValue hidden, int B, int D, float[] dest, int destOffset)
        {
            var info = hidden.GetTensorTypeAndShape();
            int S = (int)info.Shape[1];
            var src = hidden.GetTensorDataAsSpan<float>();
            for (int b = 0; b < B; b++)
                src.Slice((b * S + S - 1) * D, D)
                   .CopyTo(dest.AsSpan(destOffset + b * D, D));
        }

        // Avoid allocating a LINQ delegate while checking whether generation is finished.
        [System.Runtime.CompilerServices.MethodImpl(
            System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        private static bool AllFinished(bool[] arr)
        {
            foreach (var f in arr) if (!f) return false;
            return true;
        }

        /// <summary>
        /// Extracts per-batch code chunks from the flat code buffer for frames [chunkStart,
        /// chunkEnd). Strips EOS frames from each batch element.
        /// </summary>
        private static CodeChunk[] ExtractChunksForBatch(
            long[] allCodesFlat, int batch, int numGroups,
            int chunkStart, int chunkEnd, int eosTokenId, bool isLast)
        {
            var chunks = new CodeChunk[batch];
            for (int b = 0; b < batch; b++)
            {
                // Find effective frame count (stop before EOS)
                int eff = chunkEnd - chunkStart;
                for (int s = chunkStart; s < chunkEnd; s++)
                {
                    if (allCodesFlat[s * batch * numGroups + b * numGroups] == eosTokenId)
                    { eff = s - chunkStart; break; }
                }

                var codes = new long[eff * numGroups];
                for (int s = 0; s < eff; s++)
                    Array.Copy(allCodesFlat, (chunkStart + s) * batch * numGroups + b * numGroups,
                               codes, s * numGroups, numGroups);

                chunks[b] = new CodeChunk(codes, eff, numGroups, chunkEnd, isLast);
            }
            return chunks;
        }

        private static GenerationResult BuildResult(
            long[] allCodesFlat, float[] allHiddenFlat,
            int totalSteps, int batch, int numGroups, int hidDim, int eosTokenId)
        {
            var codesList = new List<(long[], int, int)>(batch);
            var hiddenList = new List<(float[], int, int)>(batch);

            for (int b = 0; b < batch; b++)
            {
                int eff = totalSteps;
                for (int s = 0; s < totalSteps; s++)
                    if (allCodesFlat[s * batch * numGroups + b * numGroups] == eosTokenId)
                    { eff = s; break; }

                var codes = new long[eff * numGroups];
                var hid = new float[eff * hidDim];

                for (int s = 0; s < eff; s++)
                {
                    Array.Copy(allCodesFlat, s * batch * numGroups + b * numGroups,
                               codes, s * numGroups, numGroups);
                    Array.Copy(allHiddenFlat, s * batch * hidDim + b * hidDim,
                               hid, s * hidDim, hidDim);
                }
                codesList.Add((codes, eff, numGroups));
                hiddenList.Add((hid, eff, hidDim));
            }

            return new GenerationResult { Codes = codesList, Hidden = hiddenList };
        }

        /// <summary>
        /// Ensures pre-allocated decode-step buffers match the required dimensions. Called once per
        /// GenerateCodes invocation after vocab size is known from prefill. Reuses existing buffers
        /// if shapes already match.
        /// </summary>
        [MemberNotNull(nameof(_preLogits), nameof(_preHidden), nameof(_nextIds2D), nameof(_lastHidOrt), nameof(_subNextIds2D))]
        private void EnsureDecodeBuffers(int batch, int vocabSize, int hidDim)
        {
            if (_preLogits != null && _preHidden != null && _nextIds2D != null && _lastHidOrt != null && _subNextIds2D != null)
            {
                var s = _preLogits.GetTensorTypeAndShape().Shape;
                var h = _preHidden.GetTensorTypeAndShape().Shape;
                if (s[0] == batch && s[2] == vocabSize && h[2] == hidDim)
                    return; // shapes match, reuse
            }
            _preLogits?.Dispose();
            _preHidden?.Dispose();
            _nextIds2D?.Dispose();
            _lastHidOrt?.Dispose();
            _subNextIds2D?.Dispose();
            _preLogits = OrtTensor.AllocFloat([batch, 1, vocabSize]);
            _preHidden = OrtTensor.AllocFloat([batch, 1, hidDim]);
            _nextIds2D = OrtTensor.AllocLong([batch, 1]);
            _lastHidOrt = OrtTensor.AllocFloat([batch, 1, hidDim]);
            _subNextIds2D = OrtTensor.AllocLong([batch, 1]);
        }

        public void Dispose()
        {
            CleanupIoBinding();
            _preLogits?.Dispose();
            _preHidden?.Dispose();
            _lastHidOrt?.Dispose();
            _nextIds2D?.Dispose();
            _subNextIds2D?.Dispose();
            _genStepOrt?.Dispose();
            _embedSeqScratch?.Dispose();
            _prefill?.Dispose();
            _decode?.Dispose();
            _codePredictor?.Dispose();
            _embeddings?.Dispose();
            _runOpts?.Dispose();
        }
    }
}