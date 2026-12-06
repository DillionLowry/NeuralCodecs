using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// The sampling settings and seed of one sequence. The Sub values apply to the residual codes.
/// </summary>
internal readonly record struct TalkerSampling(
    bool DoSample, int TopK, float TopP, float Temperature, float RepetitionPenalty,
    bool SubDoSample, int SubTopK, float SubTopP, float SubTemperature, int? Seed);

/// <summary>
/// One sequence to generate. The caller owns the tensors.
/// </summary>
/// <param name="InputsEmbeds">Prompt embeddings [1,S,D].</param>
/// <param name="TrailingTextHidden">Text embeddings [1,T,D] added to the first T generated frames.</param>
/// <param name="TtsPadEmbed">Embedding [1,1,D] added to every later frame.</param>
/// <param name="MaxNewTokens">Frame limit.</param>
/// <param name="Sampling">Sampling settings and seed.</param>
internal sealed record TalkerPrompt(
    OrtValue InputsEmbeds, OrtValue TrailingTextHidden, OrtValue TtsPadEmbed, int MaxNewTokens, TalkerSampling Sampling)
{
    /// <summary>Gets the prompt length in positions.</summary>
    public int Length => (int)InputsEmbeds.GetTensorTypeAndShape().Shape[1];

    /// <summary>Gets the cache positions the sequence needs: its prompt length plus its frame limit.</summary>
    public int Positions => Length + MaxNewTokens;
}

/// <summary>
/// One sequence submitted to <see cref="Qwen3GenerationScheduler"/>, with its own completion, code
/// chunks and cancellation.
/// </summary>
/// <remarks>
/// The prompt tensors must stay valid until <see cref="Completion"/> has completed, so callers wait
/// for it before they release them, also after a cancellation.
/// </remarks>
internal sealed class TalkerJob
{
    private readonly TaskCompletionSource<(long[] Codes, int Frames, int Groups)> _completion =
        new(TaskCreationOptions.RunContinuationsAsynchronously);

    /// <summary>Creates a job.</summary>
    /// <param name="prompt">The sequence to generate.</param>
    /// <param name="chunkSizeFrames">Frames per chunk passed to <paramref name="onChunk"/>, or 0 for none.</param>
    /// <param name="onChunk">
    /// Receives the chunks on the generation thread. It must return quickly and not throw. The last
    /// chunk, which may be empty, has <see cref="CodeChunk.IsLast"/> set and comes before the completion.
    /// </param>
    /// <param name="cancellationToken">Stops this sequence at the next step without affecting the others.</param>
    public TalkerJob(TalkerPrompt prompt, int chunkSizeFrames, Action<CodeChunk>? onChunk, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentOutOfRangeException.ThrowIfNegative(chunkSizeFrames);
        if (chunkSizeFrames > 0)
            ArgumentNullException.ThrowIfNull(onChunk);
        Prompt = prompt;
        ChunkSizeFrames = chunkSizeFrames;
        OnChunk = onChunk;
        CancellationToken = cancellationToken;
    }

    public TalkerPrompt Prompt { get; }
    public int ChunkSizeFrames { get; }
    public Action<CodeChunk>? OnChunk { get; }
    public CancellationToken CancellationToken { get; }

    /// <summary>
    /// Completes with the frame-major codes, frame count and codes per frame, or faults with the
    /// error that stopped the sequence. A canceled sequence faults with <see cref="OperationCanceledException"/>.
    /// </summary>
    public Task<(long[] Codes, int Frames, int Groups)> Completion => _completion.Task;

    /// <summary>Blocks until the job completes and returns its codes or throws its error.</summary>
    public (long[] Codes, int Frames, int Groups) Wait() => _completion.Task.GetAwaiter().GetResult();

    /// <summary>Blocks until the job completes, ignoring its outcome.</summary>
    public void WaitQuietly()
    {
        try
        {
            _completion.Task.Wait(CancellationToken.None);
        }
        catch (AggregateException)
        {
            // The caller reports its own error or has already observed this one.
        }
    }

    internal void Succeed((long[] Codes, int Frames, int Groups) codes) => _completion.TrySetResult(codes);

    // A faulted task rethrows the exception itself, so callers see OperationCanceledException as before.
    internal void Cancel() => _completion.TrySetException(new OperationCanceledException(CancellationToken));

    internal void Fail(Exception error) => _completion.TrySetException(error);
}
