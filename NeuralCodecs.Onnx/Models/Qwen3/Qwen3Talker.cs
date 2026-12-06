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
/// predictor's uniforms. A sequence that reaches the end token or its frame limit completes at
/// once, and its row keeps running until every sequence is done.
/// <para>
/// The KV cache and the captured CUDA graphs belong to the instance, so <see cref="Run"/> must not
/// be called concurrently. <see cref="Qwen3GenerationScheduler"/> calls it from one thread at a time.
/// </para>
/// </remarks>
internal sealed class Qwen3Talker : IDisposable
{
    private readonly Qwen3TTSConfig.TalkerConfig _config;
    private readonly Qwen3StaticTalker _talker;
    private readonly Qwen3CodePredictor _frame;
    private readonly Qwen3Embeddings _embeddings;
    private readonly int[] _suppressTokens;

    /// <summary>Creates the talker, code predictor and embedding sessions.</summary>
    /// <param name="modelConfig">Model config with the graph folder read.</param>
    /// <param name="runtimeOptions">Resolved runtime options.</param>
    /// <exception cref="ArgumentException">No graph folder was read.</exception>
    public Qwen3Talker(Qwen3TTSConfig modelConfig, OnnxRuntimeOptions runtimeOptions)
    {
        var config = modelConfig.Talker;
        _config = config;
        _suppressTokens = BuildSuppressTokens(config.VocabSize, config.CodecEosTokenId);
        try
        {
            _talker = Qwen3StaticTalker.Open(
                modelConfig.RequireModel(Qwen3TTSConfig.TalkerFile), runtimeOptions,
                config.HiddenSize, config.VocabSize, config.MaxPositionEmbeddings, modelConfig.MaxBatch);
            // The talker session may have fallen back to CPU, so this checks where it actually runs.
            _frame = Qwen3CodePredictor.Open(
                modelConfig.RequireModel(Qwen3TTSConfig.CodePredictorFile), runtimeOptions,
                _talker.RunsOnCuda, config.HiddenSize, config.NumCodeGroups);
            CaptureGate = new CudaGraphCaptureGate(_talker.UsesCudaGraph || _frame.UsesCudaGraph);
            _embeddings = new Qwen3Embeddings(modelConfig, runtimeOptions, CaptureGate);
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

    /// <summary>
    /// Gets the gate that the model's other GPU runs enter, so they stay off the device while a
    /// graph of this talker is captured.
    /// </summary>
    public CudaGraphCaptureGate CaptureGate { get; } = null!;

    /// <summary>Gets the embedding lookups.</summary>
    public Qwen3Embeddings Embeddings => _embeddings;

    /// <summary>Gets the largest number of sequences one <see cref="Run"/> call accepts.</summary>
    public int MaxBatch { get; }

    /// <summary>
    /// Returns how many sequences of <paramref name="positions"/> cache positions fit in one
    /// <see cref="Run"/> call.
    /// </summary>
    public int RowsThatFit(int positions) => Math.Min(MaxBatch, _talker.RowsThatFit(positions));

    /// <summary>Checks the shape, frame limit and length of a prompt.</summary>
    /// <exception cref="ArgumentException">The prompt has the wrong shape.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The frame limit is negative.</exception>
    /// <exception cref="NotSupportedException">The prompt and frame limit need more positions than the talker has.</exception>
    public void CheckPrompt(TalkerPrompt prompt)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        var shape = prompt.InputsEmbeds.GetTensorTypeAndShape().Shape;
        if (shape.Length != 3 || shape[0] != 1 || shape[1] < 1 || shape[2] != _config.HiddenSize)
            throw new ArgumentException($"The prompt must have the shape [1, length, {_config.HiddenSize}].", nameof(prompt));
        if (prompt.MaxNewTokens < 0)
            throw new ArgumentOutOfRangeException(nameof(prompt), "The prompt has a negative frame limit.");
        if (prompt.Positions > _talker.MaxPositions)
        {
            throw new NotSupportedException(
                $"The prompt and frame limit need {prompt.Positions} positions, but this talker supports {_talker.MaxPositions}.");
        }
    }

    /// <summary>
    /// Generates the codes of checked jobs that fit in the KV buffers together, in one loop. Each
    /// job completes when its sequence ends or its token is canceled. A failure of the loop throws,
    /// and the caller fails the jobs that have not completed.
    /// </summary>
    /// <param name="jobs">The jobs, at most <see cref="RowsThatFit"/> for the largest of them.</param>
    /// <param name="shutdown">Stops the whole loop at the next step.</param>
    public void Run(IReadOnlyList<TalkerJob> jobs, CancellationToken shutdown)
    {
        var rows = jobs.Count;
        var groups = _config.NumCodeGroups;
        var vocabulary = _config.VocabSize;
        var hiddenSize = _config.HiddenSize;
        var eos = _config.CodecEosTokenId;

        var sequences = new Sequence[rows];
        var zeros = new float[hiddenSize];
        var positions = jobs.Max(job => job.Prompt.Positions);

        try
        {
            for (var r = 0; r < rows; r++)
                sequences[r] = new Sequence(jobs[r], groups, hiddenSize);

            _talker.Reserve(rows, positions);
            _frame.Reserve(rows);
            for (var r = 0; r < rows; r++)
            {
                var sampling = jobs[r].Prompt.Sampling;
                _frame.Configure(r, sampling.SubDoSample, sampling.SubTopK, sampling.SubTopP, sampling.SubTemperature);
                // Every row runs in every code predictor call, so give each finite inputs.
                _frame.SetRow(r, zeros, 0, zeros, null);
            }
            for (var r = 0; r < rows; r++)
            {
                shutdown.ThrowIfCancellationRequested();
                _talker.Prefill(r, jobs[r].Prompt.InputsEmbeds, sequences[r].PromptLength);
            }

            // A frame limit of 0 ends a sequence before its first frame.
            for (var r = 0; r < rows; r++)
            {
                if (sequences[r].MaxNewTokens == 0)
                    Finish(sequences[r]);
            }

            using var scratch = new SamplingScratch(vocabulary, 1);
            using var logits = OrtTensor.AllocFloat([1, 1, vocabulary]);
            while (true)
            {
                shutdown.ThrowIfCancellationRequested();
                var producing = 0;
                for (var r = 0; r < rows; r++)
                {
                    var sequence = sequences[r];
                    if (sequence.Done)
                        continue;
                    if (sequence.Job.CancellationToken.IsCancellationRequested)
                    {
                        sequence.Done = true;
                        _frame.SetRow(r, zeros, 0, zeros, null);
                        sequence.Job.Cancel();
                        continue;
                    }

                    var sampling = sequence.Sampling;
                    _talker.Logits(r).CopyTo(logits.GetTensorMutableDataAsSpan<float>());
                    var first = SamplingUtils.SampleNextToken(
                        logits, 1, 1, vocabulary,
                        sampling.RepetitionPenalty != 1f && sequence.Frames > 0 ? sequence.History : null, sequence.Frames,
                        sampling.RepetitionPenalty, _suppressTokens,
                        sampling.DoSample, sampling.TopK, sampling.TopP, sampling.Temperature, scratch, sequence.Random)[0];
                    if (first == eos)
                    {
                        _frame.SetRow(r, zeros, 0, zeros, null);
                        Finish(sequence);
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

                var nextEmbeddings = _frame.Run(rows, CaptureGate);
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
                        _frame.SetRow(r, zeros, 0, zeros, null);
                        Finish(sequence);
                        continue;
                    }

                    running++;
                    var chunkSize = sequence.Job.ChunkSizeFrames;
                    if (chunkSize > 0 && sequence.Frames - sequence.ChunkStart >= chunkSize)
                    {
                        Emit(sequence, isLast: false);
                        if (sequence.Done)
                            _frame.SetRow(r, zeros, 0, zeros, null);
                    }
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
                _talker.Step(rows, nextEmbeddings, CaptureGate);
            }

            // Every sequence ends with the end token, its frame limit or a cancellation, which all
            // complete the job. This covers the rows of a loop that stopped with none producing.
            foreach (var sequence in sequences)
            {
                if (!sequence.Done)
                    Finish(sequence);
            }
        }
        finally
        {
            foreach (var sequence in sequences)
                sequence?.Dispose();
        }
    }

    /// <summary>Ends a sequence: sends its last chunk when it streams, then completes its job.</summary>
    private static void Finish(Sequence sequence)
    {
        if (sequence.Job.ChunkSizeFrames > 0)
            Emit(sequence, isLast: true);
        sequence.Done = true;
        sequence.Job.Succeed((sequence.Codes[..(sequence.Frames * sequence.Groups)], sequence.Frames, sequence.Groups));
    }

    /// <summary>
    /// Sends the frames since the last chunk. A chunk handler that throws fails only its own job,
    /// and the sequence then stops.
    /// </summary>
    private static void Emit(Sequence sequence, bool isLast)
    {
        var groups = sequence.Groups;
        var codes = sequence.Codes[(sequence.ChunkStart * groups)..(sequence.Frames * groups)];
        var chunk = new CodeChunk(codes, sequence.Frames - sequence.ChunkStart, groups, sequence.Frames, isLast);
        sequence.ChunkStart = sequence.Frames;
        try
        {
            sequence.Job.OnChunk!(chunk);
        }
        catch (Exception ex)
        {
            sequence.Done = true;
            sequence.Job.Fail(ex);
        }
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
        CaptureGate?.Dispose();
    }

    /// <summary>The state of one sequence during generation.</summary>
    private sealed class Sequence : IDisposable
    {
        public Sequence(TalkerJob job, int groups, int hiddenSize)
        {
            var prompt = job.Prompt;
            Job = job;
            Sampling = prompt.Sampling;
            MaxNewTokens = prompt.MaxNewTokens;
            Groups = groups;
            PromptLength = prompt.Length;
            Position = PromptLength - 1;
            TrailingLength = (int)prompt.TrailingTextHidden.GetTensorTypeAndShape().Shape[1];
            Trailing = prompt.TrailingTextHidden.GetTensorDataAsSpan<float>()[..(TrailingLength * hiddenSize)].ToArray();
            Padding = prompt.TtsPadEmbed.GetTensorDataAsSpan<float>()[..hiddenSize].ToArray();
            Random = Sampling.Seed is { } seed ? new Random(seed) : new Random();
            Codes = new long[MaxNewTokens * groups];
            History = OrtTensor.AllocLong([1, Math.Max(MaxNewTokens, 1)]);
        }

        public TalkerJob Job { get; }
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

        /// <summary>First frame of the next streamed chunk.</summary>
        public int ChunkStart { get; set; }

        /// <summary>Whether the current code predictor call produces a frame for this sequence.</summary>
        public bool Producing { get; set; }

        public void Dispose() => History.Dispose();
    }
}
