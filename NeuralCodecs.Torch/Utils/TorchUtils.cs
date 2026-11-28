using NeuralCodecs.Core.Configuration;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;
using DeviceType = NeuralCodecs.Core.Configuration.DeviceType;

namespace NeuralCodecs.Torch.Utils;

public static class TorchUtils
{
    /// <summary>
    /// Create activation function from name and parameters
    /// </summary>
    public static Module<Tensor, Tensor> GetActivation(
        string name, Dictionary<string, object> parameters)
    {
        // Handle common activation functions
        switch (name.ToUpperInvariant())
        {
            case "RELU":
                return ReLU();

            case "GELU":
                return GELU();

            case "ELU":
                var alpha = parameters.TryGetValue("alpha", out var alphaObj)
                    ? Convert.ToSingle(alphaObj)
                    : 1.0f;
                return ELU(alpha);

            case "LEAKYRELU":
                var negativeSlope = parameters.TryGetValue("negative_slope", out var nsObj)
                    ? Convert.ToSingle(nsObj)
                    : 0.01f;
                return LeakyReLU(negativeSlope);

            case "TANH":
                return Tanh();

            case "SIGMOID":
                return Sigmoid();

            default:
                throw new ArgumentException($"Unsupported activation function: {name}");
        }
    }

    /// <summary>
    /// Performs interpolation on tensors.
    /// </summary>
    /// <param name="x">Input tensor for interpolation points</param>
    /// <param name="xp">Known data points</param>
    /// <param name="fp">Function values at known data points</param>
    /// <param name="dim">Dimension along which to interpolate</param>
    /// <param name="linear">Whether to use linear interpolation</param>
    /// <returns>Interpolated values</returns>
    public static Tensor Interp(Tensor x, Tensor xp, Tensor fp, long dim = -1, bool linear = true)
    {
        using var scope = torch.NewDisposeScope();
        // Move the interpolation dimension to the last axis
        x = x.movedim([dim], [-1]);
        xp = xp.movedim([dim], [-1]);
        fp = fp.movedim([dim], [-1]);
        var offset = torch.diff(fp) / torch.diff(xp);
        var slope = fp[TensorIndex.Ellipsis, ..^1] - (offset * xp[TensorIndex.Ellipsis, ..^1]);
        var indices = torch.searchsorted(xp, x, right: false);

        if (linear)
        {
            indices = torch.clamp(indices - 1, 0, offset.shape[^1] - 1);
        }
        else // constant
        {
            // Pad m and b to get constant values outside of xp range
            offset = torch.cat([torch.zeros_like(offset)[TensorIndex.Ellipsis, ..1], offset, torch.zeros_like(offset)[TensorIndex.Ellipsis, ..1]], dim: -1);
            slope = torch.cat([fp[TensorIndex.Ellipsis, ..1], slope, fp[TensorIndex.Ellipsis, ^1..]], dim: -1);
        }

        var values = (offset.gather(-1, indices) * x) + slope.gather(-1, indices);
        return values.movedim([-1], [dim]).MoveToOuterDisposeScope();
    }

    /// <summary>
    /// Copies samples into a float32 tensor shaped [1, channels, samples / channels] on <paramref name="device"/>.
    /// </summary>
    /// <param name="audio">Samples, channel-major (all of channel 0, then channel 1) when <paramref name="channels"/> is above 1.</param>
    /// <param name="device">Device for the tensor.</param>
    /// <param name="channels">Number of channels.</param>
    /// <exception cref="ArgumentException"><paramref name="audio"/> is empty or not a whole number of frames.</exception>
    public static Tensor AudioToTensor(ReadOnlyMemory<float> audio, Device device, int channels = 1)
    {
        if (audio.IsEmpty)
            throw new ArgumentException("Audio must contain at least one sample.", nameof(audio));
        if (audio.Length % channels != 0)
            throw new ArgumentException($"Audio has {audio.Length} samples, which is not a multiple of {channels} channels.", nameof(audio));

        return tensor(audio.ToArray(), dtype: float32).reshape(1, channels, -1).to(device);
    }

    /// <summary>
    /// Gets the torch device based on the provided device configuration.
    /// </summary>
    /// <param name="device">The device configuration.</param>
    /// <returns>The torch device.</returns>
    /// <exception cref="InvalidOperationException">Thrown when CUDA is requested but not available.</exception>
    public static Device GetDevice(DeviceConfiguration device)
    {
        return device?.Type switch

        {
            DeviceType.CPU => CPU,

            DeviceType.CUDA when cuda.is_available() => new Device("CUDA", device.Index),

            DeviceType.CUDA => throw new InvalidOperationException("CUDA requested but not available"),

            _ => CPU
        };
    }
}