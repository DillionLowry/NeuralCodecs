using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Config;
using System.Diagnostics;
using System.Runtime.CompilerServices;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Creates inference sessions from <see cref="OnnxRuntimeOptions"/>, falling back to CPU when CUDA cannot be used.
/// </summary>
public static class OnnxSessionFactory
{
    private const string CudaProvider = "CUDAExecutionProvider";

    /// <summary>Session config keys that control thread-pool spinning.</summary>
    internal static readonly string[] SpinningKeys = ["session.intra_op.allow_spinning", "session.inter_op.allow_spinning"];

    // The device each session actually runs on, after any CPU fallback. Sessions from a named
    // provider are not recorded.
    private static readonly ConditionalWeakTable<InferenceSession, DeviceConfiguration> SessionDevices = [];

    /// <summary>Gets whether the loaded ONNX Runtime includes the CUDA provider.</summary>
    public static bool IsCudaAvailable => OrtEnv.Instance().GetAvailableProviders().Contains(CudaProvider);

    /// <summary>
    /// Raised when a session that was asked to run on CUDA runs on CPU instead, either when it is
    /// created or, for the Qwen3 codec decoders, after the GPU runs out of memory. The sender is
    /// null. Handlers run on the thread that creates or runs the session.
    /// </summary>
    /// <remarks>
    /// A trace warning is written as well. An exception thrown by a handler is traced and swallowed. Sessions created by ONNX Runtime GenAI do not raise it.
    /// </remarks>
    public static event EventHandler<CpuFallbackEventArgs>? CpuFallback;

    internal static void RaiseCpuFallback(string modelPath, DeviceConfiguration requestedDevice, CpuFallbackReason reason, string message)
    {
        Trace.TraceWarning(message);
        var handlers = CpuFallback;
        if (handlers is null) return;

        var args = new CpuFallbackEventArgs(modelPath, requestedDevice, reason, message);
        foreach (var handler in handlers.GetInvocationList().Cast<EventHandler<CpuFallbackEventArgs>>())
        {
            try
            {
                handler(null, args);
            }
            catch (Exception ex)
            {
                Trace.TraceWarning($"A CpuFallback handler threw {ex.GetType().Name}: {ex.Message}");
            }
        }
    }

    /// <summary>Creates a session using fully resolved options.</summary>
    /// <param name="modelPath">Path to the ONNX model.</param>
    /// <param name="options">Resolved runtime options.</param>
    public static InferenceSession Create(string modelPath, OnnxRuntimeOptions options)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        ArgumentNullException.ThrowIfNull(options);

        if (!string.IsNullOrEmpty(options.ExecutionProviderName))
        {
            var providerName = options.ExecutionProviderName;

            // ONNX Runtime's by-name API does not register CUDA.
            if (providerName.Equals("CUDA", StringComparison.OrdinalIgnoreCase) ||
                providerName.Equals(CudaProvider, StringComparison.OrdinalIgnoreCase))
            {
                throw new ConfigurationException(
                    $"{nameof(OnnxRuntimeOptions.ExecutionProviderName)} cannot select CUDA. Use {nameof(OnnxRuntimeOptions.Device)} instead.");
            }

            using var namedOptions = BuildSessionOptions(options, useCuda: false);
            namedOptions.AppendExecutionProvider(
                providerName,
                options.ProviderOptions is null ? null : new Dictionary<string, string>(options.ProviderOptions));
            return new InferenceSession(modelPath, namedOptions);
        }

        if (options.Device?.Type == DeviceType.CUDA)
        {
            ValidateCudaDeviceId(options.ProviderOptions, options.Device.Index);

            if (IsCudaAvailable)
            {
                try
                {
                    using var cudaOptions = BuildSessionOptions(options, useCuda: true);
                    return Record(new InferenceSession(modelPath, cudaOptions), options.Device);
                }
                catch (OnnxRuntimeException ex)
                {
                    RaiseCpuFallback(modelPath, options.Device, CpuFallbackReason.CudaSessionFailed,
                        $"CUDA session failed for '{modelPath}', falling back to CPU: {ex.Message}");
                }
            }
            else
            {
                RaiseCpuFallback(modelPath, options.Device, CpuFallbackReason.CudaUnavailable,
                    $"{CudaProvider} is unavailable, running '{modelPath}' on CPU.");
            }
        }

        using var cpuOptions = BuildSessionOptions(options, useCuda: false);
        return Record(new InferenceSession(modelPath, cpuOptions), DeviceConfiguration.CPU);
    }

    /// <summary>
    /// Gets the device a session created by this factory runs on. This is CPU when a CUDA request
    /// fell back, so I/O-bound outputs should be placed with it rather than with the requested device.
    /// </summary>
    /// <returns>The device, or null for a session that uses <see cref="OnnxRuntimeOptions.ExecutionProviderName"/>
    /// or was not created by this factory. Bind outputs of such sessions to CPU memory.</returns>
    public static DeviceConfiguration? GetDevice(InferenceSession session)
    {
        ArgumentNullException.ThrowIfNull(session);
        return SessionDevices.TryGetValue(session, out var device) ? device : null;
    }

    /// <summary>Gets whether a session created by this factory runs on CUDA.</summary>
    public static bool RunsOnCuda(InferenceSession session) => GetDevice(session)?.Type == DeviceType.CUDA;

    /// <summary>
    /// Creates memory info for the device a session runs on: CUDA device memory on the session's
    /// device index for a CUDA session, and CPU memory otherwise.
    /// </summary>
    public static OrtMemoryInfo CreateDeviceMemoryInfo(InferenceSession session) =>
        GetDevice(session) is { Type: DeviceType.CUDA } device
            ? new OrtMemoryInfo("Cuda", OrtAllocatorType.DeviceAllocator, device.Index, OrtMemType.Default)
            : new OrtMemoryInfo("Cpu", OrtAllocatorType.DeviceAllocator, 0, OrtMemType.Default);

    private static InferenceSession Record(InferenceSession session, DeviceConfiguration device)
    {
        SessionDevices.AddOrUpdate(session, device);
        return session;
    }

    private static SessionOptions BuildSessionOptions(OnnxRuntimeOptions options, bool useCuda)
    {
        var sessionOptions = new SessionOptions();
        try
        {
            if (options.OptimizationLevel is { } optimizationLevel)
                sessionOptions.GraphOptimizationLevel = optimizationLevel;
            if (options.ExecutionMode is { } executionMode)
                sessionOptions.ExecutionMode = executionMode;
            if (options.UseGlobalThreadPool == true)
            {
                if (!OrtGlobalThreadPool.IsInitialized)
                {
                    throw new ConfigurationException(
                        "UseGlobalThreadPool needs OrtGlobalThreadPool.Initialize to run before the model loads.");
                }
                sessionOptions.DisablePerSessionThreads();
            }
            else
            {
                if (options.IntraOpNumThreads is { } intraOpThreads)
                    sessionOptions.IntraOpNumThreads = intraOpThreads;
                if (options.InterOpNumThreads is { } interOpThreads)
                    sessionOptions.InterOpNumThreads = interOpThreads;
            }
            if (options.EnableMemoryPattern is { } enableMemoryPattern)
                sessionOptions.EnableMemoryPattern = enableMemoryPattern;
            if (options.EnableCpuMemArena is { } enableCpuMemArena)
                sessionOptions.EnableCpuMemArena = enableCpuMemArena;
            if (options.LogSeverityLevel is { } logSeverityLevel)
                sessionOptions.LogSeverityLevel = logSeverityLevel;
            if (!string.IsNullOrEmpty(options.OptimizedModelFilePath))
                sessionOptions.OptimizedModelFilePath = options.OptimizedModelFilePath;

            if (options.SessionConfigEntries is not null)
            {
                foreach (var (key, value) in options.SessionConfigEntries)
                    sessionOptions.AddSessionConfigEntry(key, value);
            }

            // Raw entries win over AllowSpinning.
            var spinning = options.AllowSpinning == true ? "1" : "0";
            foreach (var key in SpinningKeys)
            {
                if (options.SessionConfigEntries?.ContainsKey(key) != true)
                    sessionOptions.AddSessionConfigEntry(key, spinning);
            }

            if (useCuda)
                AppendCuda(sessionOptions, options);

            return sessionOptions;
        }
        catch
        {
            sessionOptions.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Rejects a CUDA <c>device_id</c> provider option that differs from <see cref="OnnxRuntimeOptions.Device"/>.
    /// The factory records <see cref="OnnxRuntimeOptions.Device"/> as the session's device, so a conflicting
    /// <c>device_id</c> would place the session on one GPU and its I/O bindings on another.
    /// </summary>
    internal static void ValidateCudaDeviceId(IReadOnlyDictionary<string, string>? providerOptions, int index)
    {
        if (providerOptions is null || !providerOptions.TryGetValue("device_id", out var deviceId))
            return;

        if (!int.TryParse(deviceId, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var parsed)
            || parsed != index)
        {
            throw new ConfigurationException(
                $"{nameof(OnnxRuntimeOptions.ProviderOptions)} sets device_id={deviceId}, which conflicts with " +
                $"{nameof(OnnxRuntimeOptions.Device)} index {index}. Select the GPU with {nameof(OnnxRuntimeOptions.Device)} " +
                "and remove device_id from the provider options.");
        }
    }

    private static void AppendCuda(SessionOptions sessionOptions, OnnxRuntimeOptions options)
    {
        var providerOptions = new Dictionary<string, string>
        {
            ["device_id"] = options.Device!.Index.ToString(System.Globalization.CultureInfo.InvariantCulture)
        };

        if (options.ProviderOptions is not null)
        {
            foreach (var (key, value) in options.ProviderOptions)
                providerOptions[key] = value;
        }

        using var cudaOptions = new OrtCUDAProviderOptions();
        cudaOptions.UpdateOptions(providerOptions);
        sessionOptions.AppendExecutionProvider_CUDA(cudaOptions);
    }
}
