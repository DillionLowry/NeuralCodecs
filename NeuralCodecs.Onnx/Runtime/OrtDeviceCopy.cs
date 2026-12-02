using Microsoft.ML.OnnxRuntime;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Copies tensors between host and CUDA memory with <see cref="OrtEnv.CopyTensors"/>.
/// </summary>
/// <remarks>
/// <see cref="OrtEnv.CopyTensors"/> needs the CUDA provider library registered with the
/// environment, which <see cref="IsAvailable"/> does once per process. Registering it does not
/// change sessions that add the CUDA provider through session options.
/// </remarks>
internal static class OrtDeviceCopy
{
    private const string RegistrationName = "NeuralCodecs.CudaDataTransfer";
    private static readonly Lazy<bool> Registered = new(Register);

    /// <summary>Gets whether host and CUDA tensors can be copied in this process.</summary>
    public static bool IsAvailable => Registered.Value;

    /// <summary>Copies each source tensor into the destination tensor at the same index.</summary>
    public static void Copy(IReadOnlyList<OrtValue> sources, IReadOnlyList<OrtValue> destinations) =>
        OrtEnv.Instance().CopyTensors(sources, destinations, null);

    private static bool Register()
    {
        var path = FindCudaProvider();
        if (path is null)
        {
            Trace.TraceWarning("The ONNX Runtime CUDA provider library was not found, so tensors cannot be copied to the GPU.");
            return false;
        }

        try
        {
            OrtEnv.Instance().RegisterExecutionProviderLibrary(RegistrationName, path);
            return true;
        }
        catch (OnnxRuntimeException ex)
        {
            Trace.TraceWarning($"Registering {path} for GPU tensor copies failed: {ex.Message}");
            return false;
        }
    }

    private static string? FindCudaProvider()
    {
        var file = OperatingSystem.IsWindows() ? "onnxruntime_providers_cuda.dll" : "libonnxruntime_providers_cuda.so";
        var root = AppContext.BaseDirectory;
        string[] candidates =
        [
            Path.Combine(root, file),
            Path.Combine(root, "runtimes", RuntimeInformation.RuntimeIdentifier, "native", file),
            Path.Combine(root, "runtimes",
                $"{(OperatingSystem.IsWindows() ? "win" : "linux")}-{RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant()}",
                "native", file)
        ];
        return candidates.FirstOrDefault(File.Exists);
    }
}
