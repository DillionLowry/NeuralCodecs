namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A Supertonic voice: the text-to-latent (TTL) and duration predictor (DP) style embeddings of one
/// or more speakers. Load one with <see cref="Supertonic.LoadVoiceStyle"/>.
/// </summary>
public sealed class SupertonicVoiceStyle
{
    /// <summary>
    /// Creates a voice style from flat embeddings and their [batch, dim1, dim2] shapes. <see
    /// cref="Validate"/> checks that they match.
    /// </summary>
    public SupertonicVoiceStyle(float[] ttl, long[] ttlShape, float[] dp, long[] dpShape)
    {
        Ttl = ttl;
        TtlShape = ttlShape;
        Dp = dp;
        DpShape = dpShape;
    }

    /// <summary>Text-to-latent style embedding.</summary>
    public float[] Ttl { get; }

    /// <summary>Shape of <see cref="Ttl"/>: [batch, dim1, dim2].</summary>
    public long[] TtlShape { get; }

    /// <summary>Duration predictor style embedding.</summary>
    public float[] Dp { get; }

    /// <summary>Shape of <see cref="Dp"/>: [batch, dim1, dim2].</summary>
    public long[] DpShape { get; }

    /// <summary>
    /// Checks that both shapes are [batch, dim1, dim2] with positive sizes, that each array holds
    /// exactly that many values, and that both have the same batch size. Supertonic calls this
    /// before every generation and also checks dim1 and dim2 against the loaded model.
    /// </summary>
    /// <exception cref="ArgumentException">The style is not usable.</exception>
    public void Validate()
    {
        CheckTensor(Ttl, TtlShape, nameof(Ttl));
        CheckTensor(Dp, DpShape, nameof(Dp));
        if (TtlShape[0] != DpShape[0])
            throw new ArgumentException($"TtlShape has batch size {TtlShape[0]}, but DpShape has {DpShape[0]}.");
    }

    private static void CheckTensor(float[] data, long[] shape, string name)
    {
        if (data is null || shape is null)
            throw new ArgumentException($"{name} and {name}Shape must be set.");
        if (shape.Length != 3 || shape.Any(size => size <= 0 || size > int.MaxValue))
            throw new ArgumentException($"{name}Shape [{string.Join(", ", shape)}] must be [batch, dim1, dim2] with positive sizes.");

        // Divided rather than multiplied, so that large sizes cannot overflow.
        if (data.Length % shape[2] != 0 || data.Length / shape[2] % shape[1] != 0 || data.Length / shape[2] / shape[1] != shape[0])
            throw new ArgumentException($"{name} has {data.Length} values, which does not match {name}Shape [{string.Join(", ", shape)}].");
    }
}
