using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A session that reopens its model on CPU, for the rest of its lifetime, the first time a run on
/// the GPU fails because the GPU is out of memory. The Qwen3 codec decoder uses it because its
/// memory use grows with the length of the audio.
/// </summary>
/// <remarks>Safe for concurrent runs. Concurrent failures create the CPU session once.</remarks>
internal sealed class CpuFallbackSession : IDisposable
{
    private readonly string _path;
    private readonly string _description;
    private readonly OnnxRuntimeOptions _runtimeOptions;
    private readonly bool _onGpu;
    private readonly OrtSession _session;
    private readonly Lock _fallbackLock = new();
    private volatile OrtSession? _cpuSession;

    /// <summary>Creates the primary session. The CPU session is created only if needed.</summary>
    /// <param name="path">Model file.</param>
    /// <param name="runtimeOptions">Resolved runtime options for the GPU session.</param>
    /// <param name="description">Model name used in the fallback warning, such as "Qwen3 decoder".</param>
    public CpuFallbackSession(string path, OnnxRuntimeOptions runtimeOptions, string description)
    {
        _path = path;
        _description = description;
        _runtimeOptions = runtimeOptions;
        _session = new OrtSession(path, runtimeOptions);
        _onGpu = OnnxSessionFactory.RunsOnCuda(_session.Session);
    }

    /// <summary>Gets the input metadata of the model.</summary>
    public IReadOnlyDictionary<string, NodeMetadata> InputMetadata => _session.InputMetadata;

    /// <summary>
    /// Runs the model and returns every output, moving to CPU first if the GPU is out of memory.
    /// </summary>
    public IDisposableReadOnlyCollection<OrtValue> Run(RunOptions runOptions, IReadOnlyDictionary<string, OrtValue> feeds)
    {
        var cpu = _cpuSession;
        if (cpu is not null)
            return cpu.Run(runOptions, feeds);

        try
        {
            return _session.Run(runOptions, feeds);
        }
        catch (OnnxRuntimeException ex) when (_onGpu && IsOutOfMemory(ex))
        {
            return GetCpuSession().Run(runOptions, feeds);
        }
    }

    private OrtSession GetCpuSession()
    {
        lock (_fallbackLock)
        {
            if (_cpuSession is null)
            {
                OnnxSessionFactory.RaiseCpuFallback(
                    _path, _runtimeOptions.Device!, CpuFallbackReason.GpuOutOfMemory,
                    $"{_description} ran out of GPU memory. Decoding on CPU for this model instance.");
                _cpuSession = new OrtSession(_path, _runtimeOptions with { Device = DeviceConfiguration.CPU });
            }
            return _cpuSession;
        }
    }

    // The CUDA arena reports a failed allocation from BFCArena; other CUDA paths say "out of memory".
    private static bool IsOutOfMemory(OnnxRuntimeException ex) =>
        ex.Message.Contains("BFCArena::AllocateRawInternal", StringComparison.Ordinal)
        || ex.Message.Contains("out of memory", StringComparison.OrdinalIgnoreCase);

    public void Dispose()
    {
        _session.Dispose();
        _cpuSession?.Dispose();
    }
}
