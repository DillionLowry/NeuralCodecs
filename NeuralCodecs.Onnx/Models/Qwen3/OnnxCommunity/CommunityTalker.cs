using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Sampling;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Generates code frames with the graphs listed in a <see cref="Qwen3ExportManifest"/>: the static
/// talker and frame predictor of a NeuralCodecs export, or the onnx-community KV-cache talker,
/// code predictor and residual embedding, with the mixed-precision replacements where present.
/// </summary>
internal sealed class CommunityTalker : IQwen3Talker
{
    private const string EmbedsInput = "inputs_embeds";
    private const string PositionInput = "position_ids";
    private const string MaskInput = "attention_mask";
    private const string PredictorHiddenInput = "talker_hidden";
    private const string CodesInput = "codec_ids";

    private readonly Qwen3TTSConfig.TalkerConfig _config;
    // Exactly one talker is loaded. A NeuralCodecs export always uses the static talker. In an
    // onnx-community folder, talker_static replaces talker_cache on CUDA where it is present.
    private readonly OrtSession? _talker;
    private readonly StaticTalker? _static;
    // Exactly one of these is loaded. code_frame replaces code_predictor where an export has it.
    private readonly OrtSession? _predictor;
    private readonly CodeFrame? _frame;
    private readonly CommunityEmbeddings _embeddings;
    private readonly RunOptions _runOptions = new();
    private readonly Random _random = new();
    private readonly string[] _pastNames = [];
    private readonly string[] _outputNames = [];
    private readonly bool _useGpu;

    public CommunityTalker(
        Qwen3TTSConfig.TalkerConfig config, string? modelType, Qwen3ExportManifest manifest,
        OnnxRuntimeOptions runtimeOptions)
    {
        _config = config;
        try
        {
            _static = StaticTalker.TryOpen(manifest, runtimeOptions, config.HiddenSize, config.VocabSize);
            if (_static is null && manifest.IsNative)
                throw new LoadException($"The export in {manifest.Directory} has no talker graph.", "Qwen3TTS", manifest.Directory);
            if (_static is null)
            {
                _talker = manifest.Open("talker_cache", runtimeOptions);
                _pastNames = [.. _talker.InputNames.Where(n => n is not (EmbedsInput or PositionInput or MaskInput))];
                _outputNames = _talker.OutputNames;
            }
            _embeddings = new CommunityEmbeddings(manifest, runtimeOptions);
            // The session may have fallen back to CPU, so this checks where it actually runs.
            _useGpu = _static?.RunsOnCuda ?? OnnxSessionFactory.RunsOnCuda(_talker!.Session);
            _frame = CodeFrame.TryOpen(manifest, runtimeOptions, _useGpu, config.HiddenSize, config.NumCodeGroups);
            if (_frame is null && manifest.IsNative)
                throw new LoadException($"The export in {manifest.Directory} has no code predictor graph.", "Qwen3TTS", manifest.Directory);
            if (_frame is null)
                _predictor = manifest.Open("code_predictor", runtimeOptions);
            else if (_talker?.InputMetadata[EmbedsInput].ElementDataType is { } type
                     && type != Microsoft.ML.OnnxRuntime.Tensors.TensorElementType.Float)
                throw new LoadException(
                    "code_frame needs a talker with fp32 input, as in the mixed-precision export.", "Qwen3TTS", manifest.Directory);
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned.
            Dispose();
            throw;
        }

        // talker_static takes fp32 input.
        if (_talker?.InputMetadata[EmbedsInput].ElementDataType == Microsoft.ML.OnnxRuntime.Tensors.TensorElementType.Float16
            && !IsVerifiedFp16(modelType, manifest.Device, _useGpu))
            Trace.TraceWarning(
                "This fp16 Qwen3 talker is not verified. Tested cuda_fp16 exports fail to reach the end token. " +
                "Use cuda_fp32 or a mixed-precision fp16 export on CUDA, or cpu_fp32 on CPU.");
    }

    /// <summary>
    /// Whether a talker with fp16 input is a tested, working combination. Only the CPU export of
    /// the VoiceDesign model, run on CPU, is. Mixed-precision fp16 exports take fp32 input and are
    /// not checked here.
    /// </summary>
    internal static bool IsVerifiedFp16(string? modelType, string? exportDevice, bool runsOnGpu) =>
        !runsOnGpu && modelType == "voice_design" && exportDevice == "cpu";

    /// <summary>
    /// Gets whether residual codes come from <c>code_frame</c> instead of 15 code predictor calls,
    /// and whether that graph replays a captured CUDA graph.
    /// </summary>
    internal (bool UsesCodeFrame, bool UsesCudaGraph) CodeFrameMode => (_frame is not null, _frame?.UsesCudaGraph == true);

    /// <summary>
    /// Gets whether the talker has a static cache instead of being <c>talker_cache</c>, and whether
    /// its decode steps replay a captured CUDA graph.
    /// </summary>
    internal (bool UsesStaticTalker, bool UsesCudaGraph) StaticTalkerMode => (_static is not null, _static?.UsesCudaGraph == true);

    /// <summary>Gets whether the talker has a static cache instead of being <c>talker_cache</c>.</summary>
    internal bool UsesStaticTalker => _static is not null;

    /// <inheritdoc/>
    public ITalkerEmbeddings Embeddings => _embeddings;

    /// <inheritdoc/>
    public bool SupportsBatch => false;

    /// <inheritdoc/>
    public GenerationResult GenerateCodes(
        OrtValue inputsEmbeds, OrtValue attentionMask, OrtValue trailingTextHidden, OrtValue ttsPadEmbed,
        int maxNewTokens,
        bool doSample, int topK, float topP, float temperature,
        float repetitionPenalty,
        int eosTokenId, int[] suppressTokens,
        bool subDoSample, int subTopK, float subTopP, float subTemperature,
        int? seed = null,
        CancellationToken cancellationToken = default,
        IReadOnlyList<TalkerSampling>? rowSampling = null)
    {
        if (rowSampling is not null)
            throw new NotSupportedException("The onnx-community talker generates one sequence at a time.");
        GenerationResult? result = null;
        foreach (var output in GenerateCodesStreaming(
            inputsEmbeds, attentionMask, trailingTextHidden, ttsPadEmbed, maxNewTokens,
            doSample, topK, topP, temperature, repetitionPenalty, eosTokenId, suppressTokens,
            subDoSample, subTopK, subTopP, subTemperature, int.MaxValue, seed, cancellationToken))
        {
            result = output.Result ?? result;
        }
        return result!;
    }

    /// <inheritdoc/>
    public IEnumerable<StreamingCoreOutput> GenerateCodesStreaming(
        OrtValue inputsEmbeds, OrtValue attentionMask, OrtValue trailingTextHidden, OrtValue ttsPadEmbed,
        int maxNewTokens,
        bool doSample, int topK, float topP, float temperature,
        float repetitionPenalty,
        int eosTokenId, int[] suppressTokens,
        bool subDoSample, int subTopK, float subTopP, float subTemperature,
        int chunkSizeFrames,
        int? seed = null,
        CancellationToken cancellationToken = default)
    {
        var shape = inputsEmbeds.GetTensorTypeAndShape().Shape;
        if (shape[0] != 1)
            throw new NotSupportedException("The onnx-community KV-cache talker processes one prompt at a time.");
        ArgumentOutOfRangeException.ThrowIfNegative(maxNewTokens);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunkSizeFrames);

        return Generate(
            inputsEmbeds, (int)shape[1], (int)shape[2], trailingTextHidden, ttsPadEmbed, maxNewTokens,
            doSample, topK, topP, temperature, repetitionPenalty, eosTokenId, suppressTokens,
            subDoSample, subTopK, subTopP, subTemperature, chunkSizeFrames,
            seed.HasValue ? new Random(seed.Value) : _random, cancellationToken);
    }

    private IEnumerable<StreamingCoreOutput> Generate(
        OrtValue inputsEmbeds, int prefillLength, int hiddenSize,
        OrtValue trailingTextHidden, OrtValue ttsPadEmbed, int maxNewTokens,
        bool doSample, int topK, float topP, float temperature,
        float repetitionPenalty,
        int eosTokenId, int[] suppressTokens,
        bool subDoSample, int subTopK, float subTopP, float subTemperature,
        int chunkSizeFrames, Random random, CancellationToken cancellationToken)
    {
        var groups = _config.NumCodeGroups;
        var vocabulary = _config.VocabSize;
        var trailingLength = (int)trailingTextHidden.GetTensorTypeAndShape().Shape[1];
        var trailing = trailingTextHidden.GetTensorDataAsSpanCopy();
        var padding = ttsPadEmbed.GetTensorDataAsSpanCopy();

        var allCodes = new long[maxNewTokens * groups];
        var allHidden = new float[maxNewTokens * hiddenSize];
        var hiddenFrame = new float[hiddenSize];
        var nextEmbedding = new float[hiddenSize];
        var residualFrame = new float[hiddenSize];
        var logitRow = new float[vocabulary];
        var frames = 0;
        var chunkStart = 0;

        using var mainScratch = new SamplingScratch(vocabulary, 1);
        using var mainLogits = OrtTensor.AllocFloat([1, 1, vocabulary]);
        using var history = OrtTensor.AllocLong([1, Math.Max(maxNewTokens, 1)]);
        using var predictorCodes = OrtTensor.AllocLong([1, groups]);
        using var stepPosition = OrtTensor.AllocLong([3, 1, 1]);

        // The 15-call code predictor path. code_frame needs none of these.
        var subVocabulary = _predictor is null ? 0 : _predictor.OutputMetadata[_predictor.OutputNames[0]].Dimensions[2];
        using var subScratch = _predictor is null ? null : new SamplingScratch(subVocabulary, 1);
        using var subLogits = _predictor is null ? null : OrtTensor.AllocFloat([1, 1, subVocabulary]);
        using var predictorHidden = _predictor is null ? null : CommunityTensors.AllocFor(_predictor, PredictorHiddenInput, [1, hiddenSize]);
        using var residualCodes = _predictor is null ? null : OrtTensor.AllocLong([1, groups]);
        using var stepEmbedding = _predictor is null ? null
            : _talker is null ? OrtTensor.AllocFloat([1, 1, hiddenSize])
            : CommunityTensors.AllocFor(_talker, EmbedsInput, [1, 1, hiddenSize]);
        var predictorFeeds = _predictor is null ? null : new Dictionary<string, OrtValue>(2)
        {
            [PredictorHiddenInput] = predictorHidden!,
            [CodesInput] = predictorCodes
        };
        var residualFeeds = _predictor is null ? null : new Dictionary<string, OrtValue>(1) { [CodesInput] = residualCodes! };
        _frame?.Configure(subDoSample, subTopK, subTopP, subTemperature);

        OrtIoBinding? binding = null;
        OrtMemoryInfo? cpuMemory = null;
        OrtMemoryInfo? gpuMemory = null;
        IDisposableReadOnlyCollection<OrtValue>? current = null;
        try
        {
            // Both talkers leave the last position's logits and hidden state in logitRow and hiddenFrame.
            if (_static is not null)
            {
                _static.Reserve(prefillLength + maxNewTokens);
                _static.Prefill(inputsEmbeds, prefillLength, logitRow, hiddenFrame);
            }
            else
            {
                current = RunPrefill(inputsEmbeds, prefillLength, hiddenSize);
                ReadLast(current, logitRow, hiddenFrame);
                if (_useGpu)
                    (binding, cpuMemory, gpuMemory) = CreateBinding();
            }

            for (var step = 0; step < maxNewTokens; step++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                CommunityTensors.Write(mainLogits, logitRow);
                var first = SamplingUtils.SampleNextToken(
                    mainLogits, 1, 1, vocabulary,
                    repetitionPenalty != 1f && frames > 0 ? history : null, frames,
                    repetitionPenalty, suppressTokens,
                    doSample, topK, topP, temperature, mainScratch, random)[0];
                if (first == eosTokenId)
                    break;

                history.GetTensorMutableDataAsSpan<long>()[frames] = first;
                hiddenFrame.CopyTo(allHidden, frames * hiddenSize);

                // The text part of the next talker input: trailing text, then the pad embedding.
                // Spans cannot cross the yield below, so this keeps the array and offset.
                var (contextSource, contextStart) = step < trailingLength ? (trailing, step * hiddenSize) : (padding, 0);
                var codeSpan = predictorCodes.GetTensorMutableDataAsSpan<long>();
                if (_frame is not null)
                {
                    _frame.Run(hiddenFrame, first, contextSource.AsSpan(contextStart, hiddenSize), random, codeSpan);
                }
                else
                {
                    CommunityTensors.Write(predictorHidden!, hiddenFrame);
                    codeSpan.Clear();
                    codeSpan[0] = first;
                    for (var group = 1; group < groups; group++)
                    {
                        using var predicted = _predictor!.Run(_runOptions, predictorFeeds!);
                        var row = subLogits!.GetTensorMutableDataAsSpan<float>();
                        CommunityTensors.Read(predicted[0], (group - 1) * row.Length, row);
                        codeSpan[group] = SamplingUtils.SampleNextToken(
                            subLogits, 1, 1, row.Length, null, 0, 1f, null,
                            subDoSample, subTopK, subTopP, subTemperature, subScratch!, random)[0];
                    }
                }

                codeSpan.CopyTo(allCodes.AsSpan(frames * groups, groups));
                frames++;

                if (frames - chunkStart >= chunkSizeFrames && step < maxNewTokens - 1)
                {
                    yield return new StreamingCoreOutput
                    {
                        Chunks = [CreateChunk(allCodes, chunkStart, frames, groups, isLast: false)]
                    };
                    chunkStart = frames;
                }

                if (step == maxNewTokens - 1)
                    break;

                OrtValue embedding;
                if (_frame is not null)
                {
                    embedding = _frame.NextEmbeds;
                }
                else
                {
                    allCodes.AsSpan((frames - 1) * groups, groups).CopyTo(residualCodes!.GetTensorMutableDataAsSpan<long>());
                    using (var residual = _embeddings.Residual.Run(_runOptions, residualFeeds!))
                        CommunityTensors.Read(residual[0], 0, residualFrame);
                    for (var i = 0; i < hiddenSize; i++)
                        nextEmbedding[i] = residualFrame[i] + contextSource[contextStart + i];
                    CommunityTensors.Write(stepEmbedding!, nextEmbedding);
                    embedding = stepEmbedding!;
                }

                var total = prefillLength + frames;
                if (_static is not null)
                {
                    _static.Step(embedding, total - 1, logitRow, hiddenFrame);
                    continue;
                }

                stepPosition.GetTensorMutableDataAsSpan<long>().Fill(total - 1);
                using var mask = OrtTensor.AllocLong([1, total]);
                mask.GetTensorMutableDataAsSpan<long>().Fill(1);

                var next = binding is null
                    ? RunStep(embedding, stepPosition, mask, current!)
                    : RunBoundStep(binding, cpuMemory!, gpuMemory!, embedding, stepPosition, mask, current!);
                current!.Dispose();
                current = next;
                ReadLast(current, logitRow, hiddenFrame);
            }

            yield return new StreamingCoreOutput
            {
                Chunks = [CreateChunk(allCodes, chunkStart, frames, groups, isLast: true)],
                Result = CreateResult(allCodes, allHidden, frames, groups, hiddenSize)
            };
        }
        finally
        {
            current?.Dispose();
            binding?.Dispose();
            cpuMemory?.Dispose();
            gpuMemory?.Dispose();
        }
    }

    /// <summary>Copies the last position's logits and hidden state from talker_cache outputs.</summary>
    private static void ReadLast(IDisposableReadOnlyCollection<OrtValue> outputs, float[] logits, float[] hidden)
    {
        var sequence = (int)outputs[0].GetTensorTypeAndShape().Shape[1];
        CommunityTensors.Read(outputs[0], (sequence - 1) * logits.Length, logits);
        CommunityTensors.Read(outputs[1], (sequence - 1) * hidden.Length, hidden);
    }

    private IDisposableReadOnlyCollection<OrtValue> RunPrefill(OrtValue embeddings, int length, int hiddenSize)
    {
        var talker = _talker!;
        var data = new float[length * hiddenSize];
        embeddings.GetTensorDataAsSpan<float>().CopyTo(data);
        using var typedEmbeddings = CommunityTensors.AllocFor(talker, EmbedsInput, [1, length, hiddenSize]);
        CommunityTensors.Write(typedEmbeddings, data);

        using var positions = OrtTensor.AllocLong([3, 1, length]);
        var positionSpan = positions.GetTensorMutableDataAsSpan<long>();
        for (var row = 0; row < 3; row++)
            for (var i = 0; i < length; i++)
                positionSpan[row * length + i] = i;

        using var mask = OrtTensor.AllocLong([1, length]);
        mask.GetTensorMutableDataAsSpan<long>().Fill(1);

        var empty = new OrtValue[_pastNames.Length];
        try
        {
            var feeds = new Dictionary<string, OrtValue>(_pastNames.Length + 3)
            {
                [EmbedsInput] = typedEmbeddings,
                [PositionInput] = positions,
                [MaskInput] = mask
            };
            for (var i = 0; i < empty.Length; i++)
            {
                empty[i] = CommunityTensors.AllocFor(
                    talker, _pastNames[i], [1, _config.NumKeyValueHeads, 0, _config.HeadDim]);
                feeds[_pastNames[i]] = empty[i];
            }
            return talker.Run(_runOptions, feeds);
        }
        finally
        {
            foreach (var value in empty)
                value?.Dispose();
        }
    }

    private IDisposableReadOnlyCollection<OrtValue> RunStep(
        OrtValue embedding, OrtValue position, OrtValue mask, IDisposableReadOnlyCollection<OrtValue> past)
    {
        var feeds = new Dictionary<string, OrtValue>(_pastNames.Length + 3)
        {
            [EmbedsInput] = embedding,
            [PositionInput] = position,
            [MaskInput] = mask
        };
        for (var i = 0; i < _pastNames.Length; i++)
            feeds[_pastNames[i]] = past[i + 2];
        return _talker!.Run(_runOptions, feeds);
    }

    private (OrtIoBinding, OrtMemoryInfo, OrtMemoryInfo) CreateBinding() => (
        _talker!.CreateIoBinding(),
        new OrtMemoryInfo("Cpu", OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default),
        OnnxSessionFactory.CreateDeviceMemoryInfo(_talker!.Session));

    /// <summary>
    /// Keeps the growing KV cache on the GPU and returns only logits and hidden states to the CPU.
    /// </summary>
    private IDisposableReadOnlyCollection<OrtValue> RunBoundStep(
        OrtIoBinding binding, OrtMemoryInfo cpuMemory, OrtMemoryInfo gpuMemory,
        OrtValue embedding, OrtValue position, OrtValue mask, IDisposableReadOnlyCollection<OrtValue> past)
    {
        binding.ClearBoundInputs();
        binding.ClearBoundOutputs();
        binding.BindInput(EmbedsInput, embedding);
        binding.BindInput(PositionInput, position);
        binding.BindInput(MaskInput, mask);
        for (var i = 0; i < _pastNames.Length; i++)
            binding.BindInput(_pastNames[i], past[i + 2]);

        binding.BindOutputToDevice(_outputNames[0], cpuMemory);
        binding.BindOutputToDevice(_outputNames[1], cpuMemory);
        for (var i = 2; i < _outputNames.Length; i++)
            binding.BindOutputToDevice(_outputNames[i], gpuMemory);

        binding.SynchronizeBoundInputs();
        var results = _talker!.RunWithBoundResults(_runOptions, binding);
        binding.SynchronizeBoundOutputs();
        return results;
    }

    private static CodeChunk CreateChunk(long[] codes, int start, int end, int groups, bool isLast)
    {
        var frames = end - start;
        var chunk = new long[frames * groups];
        Array.Copy(codes, start * groups, chunk, 0, chunk.Length);
        return new CodeChunk(chunk, frames, groups, end, isLast);
    }

    private static GenerationResult CreateResult(long[] codes, float[] hidden, int frames, int groups, int hiddenSize)
    {
        var finalCodes = new long[frames * groups];
        var finalHidden = new float[frames * hiddenSize];
        Array.Copy(codes, finalCodes, finalCodes.Length);
        Array.Copy(hidden, finalHidden, finalHidden.Length);
        return new GenerationResult
        {
            Codes = [(finalCodes, frames, groups)],
            Hidden = [(finalHidden, frames, hiddenSize)]
        };
    }

    public void Dispose()
    {
        _talker?.Dispose();
        _static?.Dispose();
        _predictor?.Dispose();
        _frame?.Dispose();
        _embeddings?.Dispose();
        _runOptions.Dispose();
    }
}

internal static class CommunityOrtValueExtensions
{
    /// <summary>
    /// Copies a float tensor to a managed array.
    /// </summary>
    public static float[] GetTensorDataAsSpanCopy(this OrtValue value) => value.GetTensorDataAsSpan<float>().ToArray();
}