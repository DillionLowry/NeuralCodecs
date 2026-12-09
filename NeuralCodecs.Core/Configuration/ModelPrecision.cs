namespace NeuralCodecs.Core.Configuration;

/// <summary>
/// Numeric precision of a model export's weights. Models that ship several exports use it to pick
/// one. A model that has no export of the requested precision throws.
/// </summary>
public enum ModelPrecision
{
    /// <summary>
    /// 32-bit floating point weights.
    /// </summary>
    Fp32,

    /// <summary>
    /// 16-bit floating point weights.
    /// </summary>
    Fp16,

    /// <summary>
    /// 8-bit integer quantized weights.
    /// </summary>
    Int8
}