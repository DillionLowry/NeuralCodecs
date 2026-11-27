using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Tracks OrtValues created while building a multi-step result, so a failure part-way through can
/// release them all.
/// </summary>
/// <remarks>
/// Values are still disposed by the normal code path or handed to the caller on success. On failure,
/// call <see cref="DisposeAll"/>; disposing an <see cref="OrtValue"/> twice is a no-op, so values the
/// code already released are safe to include.
/// </remarks>
internal sealed class OrtValueScope
{
    private readonly List<OrtValue> _values = [];

    /// <summary>
    /// Records <paramref name="value"/> and returns it.
    /// </summary>
    public OrtValue Own(OrtValue value)
    {
        _values.Add(value);
        return value;
    }

    /// <summary>
    /// Disposes every recorded value. Exceptions from individual disposals are not expected, since
    /// OrtValue disposal only releases native handles.
    /// </summary>
    public void DisposeAll()
    {
        foreach (var value in _values)
            value.Dispose();
        _values.Clear();
    }
}
