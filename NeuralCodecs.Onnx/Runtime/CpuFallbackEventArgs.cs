using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>Why a session that was asked to run on CUDA runs on CPU.</summary>
public enum CpuFallbackReason
{
    /// <summary>The loaded ONNX Runtime has no CUDA provider.</summary>
    CudaUnavailable,

    /// <summary>Creating the CUDA session failed, for example because of a missing CUDA or cuDNN library.</summary>
    CudaSessionFailed,

    /// <summary>A run on the GPU ran out of memory, and the session was reopened on CPU for the
    /// rest of its life.</summary>
    GpuOutOfMemory
}

/// <summary>Data of <see cref="OnnxSessionFactory.CpuFallback"/>.</summary>
public sealed class CpuFallbackEventArgs : EventArgs
{
    internal CpuFallbackEventArgs(string modelPath, DeviceConfiguration requestedDevice, CpuFallbackReason reason, string message)
    {
        ModelPath = modelPath;
        RequestedDevice = requestedDevice;
        Reason = reason;
        Message = message;
    }

    /// <summary>The model file of the session.</summary>
    public string ModelPath { get; }

    /// <summary>The device the session was asked to run on.</summary>
    public DeviceConfiguration RequestedDevice { get; }

    /// <summary>Why the session runs on CPU.</summary>
    public CpuFallbackReason Reason { get; }

    /// <summary>The message also written as a trace warning.</summary>
    public string Message { get; }
}