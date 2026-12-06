using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Creates the ONNX Runtime environment with one intra-op and one inter-op thread pool that every
/// session with <see cref="Config.OnnxRuntimeOptions.UseGlobalThreadPool"/> shares.
/// </summary>
/// <remarks>
/// By default each session starts its own thread pools, sized to the machine. Concurrent CPU runs
/// on several sessions, or on one session from several threads, then start more threads than there
/// are cores. A shared pool keeps the thread count fixed. The alternative is to keep per-session
/// pools and lower <see cref="Config.OnnxRuntimeOptions.IntraOpNumThreads"/> so that the number of
/// parallel callers times the thread count stays near the core count.
/// The pool belongs to the process-wide environment, so <see cref="Initialize"/> must run before
/// any other ONNX Runtime call. GenAI models create their own sessions and do not use it.
/// </remarks>
public static class OrtGlobalThreadPool
{
    private static readonly Lock Gate = new();
    private static OrtThreadingOptions? _threading;
    private static (int IntraOp, int InterOp, bool Spinning) _settings;

    /// <summary>Gets whether <see cref="Initialize"/> has created the shared pools.</summary>
    public static bool IsInitialized
    {
        get
        {
            lock (Gate)
                return _threading is not null;
        }
    }

    /// <summary>
    /// Creates the ONNX Runtime environment with shared thread pools. Calling it again with the
    /// same settings has no effect.
    /// </summary>
    /// <param name="intraOpThreads">Threads that run operators in parallel. 0 lets ONNX Runtime choose one per physical core.</param>
    /// <param name="interOpThreads">Threads that run independent graph nodes in parallel. 0 lets ONNX Runtime choose.</param>
    /// <param name="allowSpinning">Lets idle pool threads busy-wait for new work.</param>
    /// <exception cref="ArgumentOutOfRangeException">A thread count is negative.</exception>
    /// <exception cref="InvalidOperationException">
    /// The environment already exists, created by an earlier ONNX Runtime call or by
    /// <see cref="Initialize"/> with other settings.
    /// </exception>
    public static void Initialize(int intraOpThreads, int interOpThreads = 1, bool allowSpinning = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(intraOpThreads);
        ArgumentOutOfRangeException.ThrowIfNegative(interOpThreads);
        var settings = (intraOpThreads, interOpThreads, allowSpinning);
        lock (Gate)
        {
            if (_threading is not null)
            {
                if (_settings == settings)
                    return;
                throw new InvalidOperationException(
                    $"The global thread pool already exists with {_settings.IntraOp} intra-op and {_settings.InterOp} inter-op threads.");
            }
            if (OrtEnv.IsCreated)
            {
                throw new InvalidOperationException(
                    "The ONNX Runtime environment already exists. Call OrtGlobalThreadPool.Initialize before loading any model.");
            }

            var threading = new OrtThreadingOptions
            {
                GlobalIntraOpNumThreads = intraOpThreads,
                GlobalInterOpNumThreads = interOpThreads,
                GlobalSpinControl = allowSpinning
            };
            try
            {
                var environment = new EnvironmentCreationOptions
                {
                    logLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING,
                    threadOptions = threading
                };
                OrtEnv.CreateInstanceWithOptions(ref environment);
            }
            catch
            {
                threading.Dispose();
                throw;
            }
            // Kept for the life of the process, like the environment that was created from them.
            _threading = threading;
            _settings = settings;
        }
    }
}
