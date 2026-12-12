using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>Disables ONNX Runtime and ONNX Runtime GenAI telemetry unless the host has already
/// chosen a value.</summary>
internal static class NativeTelemetry
{
    private const string VariableName = "ORT_DISABLE_TELEMETRY";

    // Both native libraries read this once during initialization, so it must be set before their
    // first use.
#pragma warning disable CA2255 // A library initializer is required to run before any ONNX Runtime call.

    [ModuleInitializer]
    internal static void DisableByDefault()
#pragma warning restore CA2255
    {
        if (Environment.GetEnvironmentVariable(VariableName) is not null)
            return;

        Environment.SetEnvironmentVariable(VariableName, "1");

        // On Unix, .NET keeps its own environment copy that native getenv calls cannot see.
        if (OperatingSystem.IsWindows())
            return;

        try
        {
            _ = setenv(VariableName, "1", 0);
        }
        catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException)
        {
            // An initializer failure would prevent the whole assembly from loading.
        }
    }

    [DllImport("libc", CharSet = CharSet.Ansi, BestFitMapping = false, ThrowOnUnmappableChar = true)]
    private static extern int setenv(string name, string value, int overwrite);
}