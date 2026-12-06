using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Per-instance ONNX Runtime settings shared by every model.
/// </summary>
/// <remarks>
/// A null property inherits the model's tuned default. For GenAI models, that default is the value
/// in genai_config.json. A CUDA request falls back to CPU when CUDA cannot be used.
/// </remarks>
public sealed record OnnxRuntimeOptions
{
    /// <summary>
    /// Execution device.
    /// </summary>
    public DeviceConfiguration? Device { get; init; }

    /// <summary>
    /// Threads used within an operator. 0 lets ONNX Runtime choose.
    /// </summary>
    /// <remarks>
    /// Each session has its own pool of this size, and ONNX Runtime's default uses every physical
    /// core. When several threads call CPU models at once, set it to about the core count divided by
    /// the number of callers, or use <see cref="UseGlobalThreadPool"/>.
    /// </remarks>
    public int? IntraOpNumThreads { get; init; }

    /// <summary>
    /// Threads used across operators in parallel execution. 0 lets ONNX Runtime choose.
    /// </summary>
    public int? InterOpNumThreads { get; init; }

    /// <summary>
    /// Sequential or parallel graph execution. GenAI models do not support this setting.
    /// </summary>
    public ExecutionMode? ExecutionMode { get; init; }

    /// <summary>
    /// Graph optimization level.
    /// </summary>
    public GraphOptimizationLevel? OptimizationLevel { get; init; }

    /// <summary>
    /// Enables memory pattern optimization.
    /// </summary>
    public bool? EnableMemoryPattern { get; init; }

    /// <summary>
    /// Enables the CPU memory arena.
    /// </summary>
    public bool? EnableCpuMemArena { get; init; }

    /// <summary>
    /// Lets idle intra-op and inter-op threads busy-wait for new work. Null or false disables
    /// spinning for sessions created by <see
    /// cref="global::NeuralCodecs.Onnx.Runtime.OnnxSessionFactory"/>, unlike ONNX Runtime's own
    /// default. For GenAI models, null keeps the genai_config.json value.
    /// </summary>
    /// <remarks>
    /// Every session has its own thread pool, and spinning threads keep cores busy after each run.
    /// In a model with several sessions they slow the next session down. Measured with spinning
    /// disabled: Chatterbox on CUDA ran 5x faster (38 s to 7.7 s), and Supertonic on CPU 24x faster
    /// (4.2 s to 0.17 s). Enable it only for a single CPU session where wake-up latency matters.
    /// </remarks>
    public bool? AllowSpinning { get; init; }

    /// <summary>
    /// Runs CPU work on the shared pools of <see cref="Runtime.OrtGlobalThreadPool"/> instead of
    /// per-session pools. <see cref="IntraOpNumThreads"/> and <see cref="InterOpNumThreads"/> are
    /// then ignored. Requires <see cref="Runtime.OrtGlobalThreadPool.Initialize"/> before the model
    /// loads. GenAI models do not support it.
    /// </summary>
    /// <remarks>
    /// Use it when several threads call CPU models at once, so the total thread count stays at the
    /// pool size. With per-session pools, lower <see cref="IntraOpNumThreads"/> instead.
    /// </remarks>
    public bool? UseGlobalThreadPool { get; init; }

    /// <summary>
    /// ONNX Runtime log severity.
    /// </summary>
    public OrtLoggingLevel? LogSeverityLevel { get; init; }

    /// <summary>
    /// Saves the optimized graph to this path. Valid only for a model that creates one session, and
    /// not supported by GenAI models.
    /// </summary>
    public string? OptimizedModelFilePath { get; init; }

    /// <summary>
    /// Raw entries passed to <see cref="SessionOptions.AddSessionConfigEntry"/>.
    /// </summary>
    public IReadOnlyDictionary<string, string>? SessionConfigEntries { get; init; }

    /// <summary>
    /// Named execution provider, such as <c>DML</c> or <c>OpenVINO</c>. When set, it replaces <see
    /// cref="Device"/> and does not fall back to CPU. Use <see cref="Device"/> for CUDA. GenAI
    /// models do not support this setting.
    /// </summary>
    public string? ExecutionProviderName { get; init; }

    /// <summary>
    /// Raw options for the CUDA provider, such as <c>enable_cuda_graph</c>, or for <see
    /// cref="ExecutionProviderName"/> when it is set.
    /// </summary>
    public IReadOnlyDictionary<string, string>? ProviderOptions { get; init; }

    /// <summary>
    /// Runs on CPU.
    /// </summary>
    public static OnnxRuntimeOptions Cpu => new() { Device = DeviceConfiguration.CPU };

    /// <summary>
    /// Runs on the specified CUDA device, or CPU if CUDA cannot be used.
    /// </summary>
    public static OnnxRuntimeOptions Cuda(int deviceIndex = 0) =>
        new() { Device = DeviceConfiguration.CUDA(deviceIndex) };

    /// <summary>
    /// Uses all logical processors with parallel graph execution.
    /// </summary>
    public static OnnxRuntimeOptions HighPerformanceCpu => new()
    {
        Device = DeviceConfiguration.CPU,
        IntraOpNumThreads = Environment.ProcessorCount,
        InterOpNumThreads = Math.Max(1, Environment.ProcessorCount / 4),
        ExecutionMode = Microsoft.ML.OnnxRuntime.ExecutionMode.ORT_PARALLEL,
        OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        EnableMemoryPattern = true,
        EnableCpuMemArena = true
    };

    /// <summary>
    /// Uses single-threaded execution for low latency.
    /// </summary>
    public static OnnxRuntimeOptions LowLatency => new()
    {
        IntraOpNumThreads = 1,
        InterOpNumThreads = 1,
        OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        EnableMemoryPattern = true,
        EnableCpuMemArena = false
    };

    /// <summary>
    /// Returns these options with unset values taken from <paramref name="defaults"/>.
    /// </summary>
    public OnnxRuntimeOptions WithDefaults(OnnxRuntimeOptions defaults)
    {
        ArgumentNullException.ThrowIfNull(defaults);

        return new OnnxRuntimeOptions
        {
            Device = Device ?? defaults.Device,
            IntraOpNumThreads = IntraOpNumThreads ?? defaults.IntraOpNumThreads,
            InterOpNumThreads = InterOpNumThreads ?? defaults.InterOpNumThreads,
            ExecutionMode = ExecutionMode ?? defaults.ExecutionMode,
            OptimizationLevel = OptimizationLevel ?? defaults.OptimizationLevel,
            EnableMemoryPattern = EnableMemoryPattern ?? defaults.EnableMemoryPattern,
            EnableCpuMemArena = EnableCpuMemArena ?? defaults.EnableCpuMemArena,
            AllowSpinning = AllowSpinning ?? defaults.AllowSpinning,
            UseGlobalThreadPool = UseGlobalThreadPool ?? defaults.UseGlobalThreadPool,
            LogSeverityLevel = LogSeverityLevel ?? defaults.LogSeverityLevel,
            OptimizedModelFilePath = OptimizedModelFilePath ?? defaults.OptimizedModelFilePath,
            ExecutionProviderName = ExecutionProviderName ?? defaults.ExecutionProviderName,
            SessionConfigEntries = Merge(defaults.SessionConfigEntries, SessionConfigEntries),
            ProviderOptions = Merge(defaults.ProviderOptions, ProviderOptions)
        };
    }

    /// <summary>
    /// Resolves caller options against a model's defaults.
    /// </summary>
    public static OnnxRuntimeOptions Resolve(OnnxRuntimeOptions? options, OnnxRuntimeOptions defaults) =>
        (options ?? new OnnxRuntimeOptions()).WithDefaults(defaults);

    private static IReadOnlyDictionary<string, string>? Merge(
        IReadOnlyDictionary<string, string>? defaults,
        IReadOnlyDictionary<string, string>? overrides)
    {
        if (defaults is null)
            return overrides;
        if (overrides is null)
            return defaults;

        var merged = new Dictionary<string, string>(defaults.Count + overrides.Count);
        foreach (var (key, value) in defaults)
            merged[key] = value;
        foreach (var (key, value) in overrides)
            merged[key] = value;
        return merged;
    }
}