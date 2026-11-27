namespace NeuralCodecs.Onnx.Config;

/// <summary>
/// Range checks for option values. Each throws <see cref="ArgumentOutOfRangeException"/> naming
/// the option.
/// </summary>
internal static class OptionChecks
{
    /// <summary>Requires a finite value greater than 0.</summary>
    public static void Positive(double value, string name)
    {
        if (!double.IsFinite(value) || value <= 0)
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be a finite number greater than 0.");
    }

    /// <summary>Requires a finite value of 0 or more.</summary>
    public static void NonNegative(double value, string name)
    {
        if (!double.IsFinite(value) || value < 0)
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be a finite number of 0 or more.");
    }

    /// <summary>Requires a finite value.</summary>
    public static void Finite(double value, string name)
    {
        if (!double.IsFinite(value))
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be a finite number.");
    }

    /// <summary>Requires a finite value between <paramref name="min"/> and <paramref name="max"/>, inclusive.</summary>
    public static void InRange(double value, double min, double max, string name)
    {
        if (!(value >= min && value <= max))
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be between {min} and {max}.");
    }

    /// <summary>Requires a value greater than 0.</summary>
    public static void Positive(int value, string name)
    {
        if (value <= 0)
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be greater than 0.");
    }

    /// <summary>Requires a value of 0 or more.</summary>
    public static void NonNegative(int value, string name)
    {
        if (value < 0)
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be 0 or more.");
    }

    /// <summary>
    /// Checks a temperature, top-k and top-p triple: the temperature must be greater than 0 when
    /// sampling (finite and 0 or more otherwise), top-k 0 or more (0 turns it off), and top-p
    /// greater than 0 and at most 1.
    /// </summary>
    public static void Sampling(bool doSample, float temperature, int topK, float topP, string prefix = "")
    {
        if (doSample)
            Positive(temperature, prefix + "Temperature");
        else
            NonNegative(temperature, prefix + "Temperature");
        NonNegative(topK, prefix + "TopK");
        if (!(topP > 0 && topP <= 1))
            throw new ArgumentOutOfRangeException(prefix + "TopP", topP, $"{prefix}TopP must be greater than 0 and at most 1.");
    }
}
