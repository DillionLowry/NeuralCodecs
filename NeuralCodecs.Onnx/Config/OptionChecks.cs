using System.Runtime.CompilerServices;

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
    /// Checks the set token counts: MaxNewTokens greater than 0, MinNewTokens 0 or more, and
    /// MinNewTokens at most MaxNewTokens when both are set.
    /// </summary>
    public static void NewTokens(int? maxNewTokens, int? minNewTokens)
    {
        if (maxNewTokens is { } max)
            Positive(max, "MaxNewTokens");
        if (minNewTokens is { } min)
        {
            NonNegative(min, "MinNewTokens");
            if (maxNewTokens is { } limit && min > limit)
            {
                throw new ArgumentOutOfRangeException("MinNewTokens", min,
                    $"MinNewTokens must be at most MaxNewTokens ({limit}).");
            }
        }
    }

    /// <summary>
    /// Checks a temperature, top-k and top-p triple: the temperature must be greater than 0 when
    /// sampling (finite and 0 or more otherwise), top-k 0 or more (0 turns it off), and top-p
    /// greater than 0 and at most 1.
    /// </summary>
    public static void Sampling(bool? doSample, float? temperature, int? topK, float? topP, string prefix = "")
    {
        if (temperature is { } t)
        {
            if (doSample == false)
                NonNegative(t, prefix + "Temperature");
            else
                Positive(t, prefix + "Temperature");
        }
        if (topK is { } k)
            NonNegative(k, prefix + "TopK");
        if (topP is { } p && !(p > 0 && p <= 1))
            throw new ArgumentOutOfRangeException(prefix + "TopP", p, $"{prefix}TopP must be greater than 0 and at most 1.");
    }

    /// <summary>
    /// Returns <paramref name="value"/>. Null means a model's default options leave the value unset,
    /// which is a bug in the model, not in the caller's options. Read merged options through this.
    /// <paramref name="name"/> defaults to the argument expression.
    /// </summary>
    public static T Required<T>(T? value, [CallerArgumentExpression(nameof(value))] string name = "") where T : struct =>
        value ?? throw new InvalidOperationException($"{name} has no value after the model defaults were applied.");

    /// <inheritdoc cref="Required{T}(T?, string)"/>
    public static T Required<T>(T? value, [CallerArgumentExpression(nameof(value))] string name = "") where T : class =>
        value ?? throw new InvalidOperationException($"{name} has no value after the model defaults were applied.");
}
