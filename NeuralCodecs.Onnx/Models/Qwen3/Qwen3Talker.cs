using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using NeuralCodecs.Onnx.Sampling;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Generates code frames with the Qwen3 talker and code predictor graphs.
/// </summary>
/// <remarks>
/// Each frame takes one talker step and one code predictor call for all sequences together. The
/// first code of each frame is sampled on the host with repetition penalty and suppressed tokens,
/// and the code predictor samples the other codes in the graph. Each sequence draws from its own
/// <see cref="Random"/> in the same order as when it runs alone: the first code, then the code
/// predictor's uniforms. A sequence that reaches the end token or its frame limit stops producing
/// frames, and its rows keep running until every sequence is done. Prompts whose KV cache would
/// exceed one buffer (see <see cref="Qwen3StaticTalker.RowsThatFit"/>) run in consecutive groups.
/// </remarks>
internal sealed class Qwen3Talker : IDisposable
{
    private readonly Qwen3TTSConfig.TalkerConfig _config;
    private readonly Qwen3StaticTalker _talker;
    private readonly Qwen3CodePredictor _frame;
    private readonly Qwen3Embeddings _embeddings;
    private readonly Random _random = new();
    private readonly int[] _suppressTokens;

    /// <summary>Creates the talker, code predictor and embedding sessions.</summary>
    /// <param name="modelConfig">Model config with the ONNX graph settings read.</param>
    /// <param name="runtimeOptions">Resolved runtime options.</param>
    /// <exception cref="ArgumentException">The ONNX graph settings were not read.</exception>
    /// <exception cref="LoadException">A graph is not listed or its file is missing.</exception>
    public Qwen3Talker(Qwen3TTSConfig modelConfig, OnnxRuntimeOptions runtimeOptions)
    {
        var onnx = modelConfig.Onnx
            ?? throw new ArgumentException("The config has no ONNX graph settings.", nameof(modelConfig));
        var config = modelConfig.Talker;
        _config = config;
        _suppressTokens = BuildSuppressTokens(config.VocabSize, config.CodecEosTokenId);
        try
        {
            _talker = Qwen3StaticTalker.Open(
                modelConfig.RequireGraph(Qwen3TTSConfig.OnnxConfig.Talker), runtimeOptions,
                config.HiddenSize, config.VocabSize, onnx.MaxPositions, onnx.MaxBatch);
            _embeddings = new Qwen3Embeddings(modelConfig, runtimeOptions);
            // The talker session may have fallen back to CPU, so this checks where it actually runs.
            _frame = Qwen3CodePredictor.Open(
                modelConfig.RequireGraph(Qwen3TTSConfig.OnnxConfig.CodePredictor), runtimeOptions,
                _talker.RunsOnCuda, config.HiddenSize, config.NumCodeGroups);
        }
        catch
        {
            // Dispose tolerates the fields that were never assigned.
            Dispose();
            throw;
        }
        MaxBatch = Math.Min(_talker.MaxBatch, _frame.MaxBatch);
    }

    /// <summary>Gets whether the talker's decode steps and the code predictor replay captured CUDA graphs.</summary>
    internal (bool Talker, bool CodePredictor) UsesCudaGraphs => (_talker.UsesCudaGraph, _frame.UsesCudaGraph);

    /// <summary>Gets the embedding lookups.</summary>
    public Qwen3Embeddings Embeddings => _embeddings;

    /// <summary>Gets the largest number of prompts one <see cref="GenerateCodes"/> call accepts.</summary>
    public int MaxBatch { get; }

    /// <summary>
    /// Generates the codes of every prompt together, in one loop unless the KV cache of all
    /// prompts needs more than one buffer can hold. Each prompt keeps its own frame limit, sampling
    /// settings and seed, and the result holds one entry per prompt, in order.
    /// </summary>
    public GenerationResult GenerateCodes(IReadOnlyList<TalkerPrompt> prompts, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(prompts);
        if (prompts.Count == 0)
            throw new ArgumentException("At least one prompt is required.", nameof(prompts));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(prompts.Count, MaxBatch, nameof(prompts));
        for (var r = 0; r < prompts.Count; r++)
            CheckPrompt(prompts[r], r, nameof(prompts));

        // Consecutive prompts run together while the KV buffers can hold all of them.
        var codes = new List<(long[] Codes, int Frames, int Groups)>(prompts.Count);
        for (var start = 0; start < prompts.Count;)
        {
            var positions = Positions(prompts[start]);
            var end = start + 1;
            while (end < prompts.Count)
            {
                var needed = Math.Max(positions, Positions(prompts[end]));
                if (_talker.RowsThatFit(needed) <= end - start)
                    break;
                positions = needed;
                end++;
            }

            // Generate with chunkSizeFrames:0 always yields exactly one item whose Result is set.
            GenerationResult? result = null;
            foreach (var output in Generate([.. prompts.Skip(start).Take(end - start)], chunkSizeFrames: 0, cancellationToken))
                result = output.Result ?? result;
            codes.AddRange(result!.Codes);
            start = end;
        }
        return new GenerationResult { Codes = codes };
    }

    /// <summary>Returns the cache positions a prompt needs: its length plus its frame limit.</summary>
    private static int Positions(TalkerPrompt prompt) =>
        (int)prompt.InputsEmbeds.GetTensorTypeAndShape().Shape[1] + prompt.MaxNewTokens;

    /// <summary>
    /// Generates the codes of one prompt and yields them in chunks of <paramref name="chunkSizeFrames"/>.
    /// </summary>
    public IEnumerable<StreamingCoreOutput> GenerateCodesStreaming(
        TalkerPrompt prompt, int chunkSizeFrames, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(chunkSizeFrames);
        CheckPrompt(prompt, 0, nameof(prompt));
        return Generate([prompt], chunkSizeFrames, cancellationToken);
    }

    /// <summary>Checks the shape and frame limit of a prompt.</summary>
    private void CheckPrompt(TalkerPrompt prompt, int index, string parameter)
    {
        if (prompt is null)
            throw new ArgumentException($"Prompt {index} is null.", parameter);
        var shape = prompt.InputsEmbeds.GetTensorTypeAndShape().Shape;
        if (shape.Length != 3 || shape[0] != 1 || shape[1] < 1 || shape[2] != _config.HiddenSize)
            throw new ArgumentException($"Prompt {index} must have the shape [1, length, {_config.HiddenSize}].", parameter);
        if (prompt.MaxNewTokens < 0)
            throw new ArgumentOutOfRangeException(parameter, $"Prompt {index} has a negative frame limit.");
    }

    /// <summary>
    /// The generation loop for checked prompts that fit in the KV buffers together. With
    /// <paramref name="chunkSizeFrames"/> above 0 there is one prompt, and its codes are yielded in
    /// chunks. Otherwise only the final result is yielded.
    /// </summary>
    private IEnumerable<StreamingCoreOutput> Generate(
        IReadOnlyList<TalkerPrompt> prompts, int chunkSizeFrames, CancellationToken cancellationToken)
    {
        var rows = prompts.Count;
        var groups = _config.NumCodeGroups;
        var vocabulary = _config.VocabSize;
        var hiddenSize = _config.HiddenSize;
        var eos = _config.CodecEosTokenId;

        var sequences = new Sequence[rows];
        var zeros = new float[hiddenSize];
        var positions = prompts.Max(Positions);

        try
        {
            for (var r = 0; r < rows; r++)
                sequences[r] = new Sequence(prompts[r], groups, hiddenSize, _random);

            _talker.Reserve(rows, positions);
            _frame.Reserve(rows);
            for (var r = 0; r < rows; r++)
            {
                var sampling = prompts[r].Sampling;
                _frame.Configure(r, sampling.SubDoSample, sampling.SubTopK, sampling.SubTopP, sampling.SubTemperature);
                // Every row runs in every code predictor call, so give each finite inputs.
                _frame.SetRow(r, zeros, 0, zeros, null);
            }
            for (var r = 0; r < rows; r++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                _talker.Prefill(r, prompts[r].InputsEmbeds, sequences[r].PromptLength);
            }
        }
        catch
        {
            foreach (var sequence in sequences)
                sequence?.Dispose();
            throw;
        }

        using var scratch = new SamplingScratch(vocabulary, 1);
        using var logits = OrtTensor.AllocFloat([1, 1, vocabulary]);
        var chunkStart = 0;
        try
        {
            while (true)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var producing = 0;
                for (var r = 0; r < rows; r++)
                {
                    var sequence = sequences[r];
                    if (sequence.Done)
                        continue;
                    var sampling = sequence.Sampling;
                    _talker.Logits(r).CopyTo(logits.GetTensorMutableDataAsSpan<float>());
                    var first = SamplingUtils.SampleNextToken(
                        logits, 1, 1, vocabulary,
                        sampling.RepetitionPenalty != 1f && sequence.Frames > 0 ? sequence.History : null, sequence.Frames,
                        sampling.RepetitionPenalty, _suppressTokens,
                        sampling.DoSample, sampling.TopK, sampling.TopP, sampling.Temperature, scratch, sequence.Random)[0];
                    if (first == eos)
                    {
                        sequence.Done = true;
                        _frame.SetRow(r, zeros, 0, zeros, null);
                        continue;
                    }

                    sequence.History.GetTensorMutableDataAsSpan<long>()[sequence.Frames] = first;
                    // The text part of the next talker input: trailing text, then the pad embedding.
                    var text = sequence.Frames < sequence.TrailingLength
                        ? sequence.Trailing.AsSpan(sequence.Frames * hiddenSize, hiddenSize)
                        : sequence.Padding;
                    _frame.SetRow(r, _talker.Hidden(r), first, text, sequence.Random);
                    sequence.Producing = true;
                    producing++;
                }
                if (producing == 0)
                    break;

                var nextEmbeddings = _frame.Run(rows);
                var running = 0;
                for (var r = 0; r < rows; r++)
                {
                    var sequence = sequences[r];
                    if (!sequence.Producing)
                        continue;
                    sequence.Producing = false;
                    _frame.Codes(r).CopyTo(sequence.Codes.AsSpan(sequence.Frames * groups, groups));
                    sequence.Frames++;
                    if (sequence.Frames >= sequence.MaxNewTokens)
                    {
                        sequence.Done = true;
                        _frame.SetRow(r, zeros, 0, zeros, null);
                    }
                    else
                    {
                        running++;
                    }
                }

                if (chunkSizeFrames > 0 && !sequences[0].Done && sequences[0].Frames - chunkStart >= chunkSizeFrames)
                {
                    yield return new StreamingCoreOutput { Chunk = CreateChunk(sequences[0], chunkStart, isLast: false) };
                    chunkStart = sequences[0].Frames;
                }
                if (running == 0)
                    break;

                // A finished row rewrites its last cache position, which nothing reads again.
                var stepPositions = _talker.Positions;
                for (var r = 0; r < rows; r++)
                {
                    var sequence = sequences[r];
                    if (!sequence.Done)
                        sequence.Position++;
                    stepPositions[r] = sequence.Position;
                }
                _talker.Step(rows, nextEmbeddings);
            }

            yield return new StreamingCoreOutput
            {
                Chunk = chunkSizeFrames > 0 ? CreateChunk(sequences[0], chunkStart, isLast: true) : default,
                Result = new GenerationResult
                {
                    Codes = [.. sequences.Select(s => (s.Codes[..(s.Frames * groups)], s.Frames, groups))]
                }
            };
        }
        finally
        {
            foreach (var sequence in sequences)
                sequence.Dispose();
        }
    }

    private static CodeChunk CreateChunk(Sequence sequence, int start, bool isLast)
    {
        var groups = sequence.Groups;
        var chunk = sequence.Codes[(start * groups)..(sequence.Frames * groups)];
        return new CodeChunk(chunk, sequence.Frames - start, groups, sequence.Frames, isLast);
    }

    /// <summary>
    /// Builds the suppressed first-code tokens: the 1,024 control tokens at the end of the
    /// vocabulary, except the end token.
    /// </summary>
    private static int[] BuildSuppressTokens(int vocabSize, int eosId) =>
        [.. Enumerable.Range(vocabSize - 1024, 1024).Where(token => token != eosId)];

    public void Dispose()
    {
        _talker?.Dispose();
        _frame?.Dispose();
        _embeddings?.Dispose();
    }

    /// <summary>The state of one sequence during generation.</summary>
    private sealed class Sequence : IDisposable
    {
        public Sequence(TalkerPrompt prompt, int groups, int hiddenSize, Random shared)
        {
            Sampling = prompt.Sampling;
            MaxNewTokens = prompt.MaxNewTokens;
            Groups = groups;
            PromptLength = (int)prompt.InputsEmbeds.GetTensorTypeAndShape().Shape[1];
            Position = PromptLength - 1;
            TrailingLength = (int)prompt.TrailingTextHidden.GetTensorTypeAndShape().Shape[1];
            Trailing = prompt.TrailingTextHidden.GetTensorDataAsSpan<float>()[..(TrailingLength * hiddenSize)].ToArray();
            Padding = prompt.TtsPadEmbed.GetTensorDataAsSpan<float>()[..hiddenSize].ToArray();
            Random = Sampling.Seed is { } seed ? new Random(seed) : shared;
            Codes = new long[MaxNewTokens * groups];
            Done = MaxNewTokens == 0;
            History = OrtTensor.AllocLong([1, Math.Max(MaxNewTokens, 1)]);
        }

        public TalkerSampling Sampling { get; }
        public int MaxNewTokens { get; }
        public int Groups { get; }
        public int PromptLength { get; }
        public int TrailingLength { get; }
        public float[] Trailing { get; }
        public float[] Padding { get; }
        public Random Random { get; }
        public long[] Codes { get; }
        public OrtValue History { get; }

        /// <summary>Cache index of the last position written for this sequence.</summary>
        public int Position { get; set; }
        public int Frames { get; set; }
        public bool Done { get; set; }

        /// <summary>Whether the current code predictor call produces a frame for this sequence.</summary>
        public bool Producing { get; set; }

        public void Dispose() => History.Dispose();
    }
}
