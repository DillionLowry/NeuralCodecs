using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A neural audio codec that runs on ONNX Runtime.
/// </summary>
/// <remarks>
/// File I/O helpers (<c>LoadAudioAsync</c>, <c>SaveAudioAsync</c>, <c>ProcessAudioFileAsync</c>)
/// are available as extension methods on <see cref="OnnxCodecExtensions"/> and can be called on
/// any concrete type that implements this interface.
/// </remarks>
public interface IOnnxCodec : INeuralCodec
{
    /// <summary>
    /// Encodes mono audio at <see cref="INeuralCodec.SampleRate"/>. On CUDA the codes stay in
    /// device memory and can be passed straight to <see cref="Decode"/>.
    /// </summary>
    /// <param name="audio">Mono samples at <see cref="INeuralCodec.SampleRate"/>.</param>
    /// <returns>The encoder outputs in the order <see cref="Decode"/> takes them. The caller disposes them.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="audio"/> is null.</exception>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    IDisposableReadOnlyCollection<OrtValue> Encode(float[] audio);

    /// <summary>
    /// Decodes the outputs of <see cref="Encode"/>, in host or device memory.
    /// </summary>
    /// <param name="codes">The values <see cref="Encode"/> returned. They are not disposed.</param>
    /// <returns>The decoded samples at <see cref="INeuralCodec.SampleRate"/>.</returns>
    /// <exception cref="ArgumentException"><paramref name="codes"/> is null or does not have the number of values the decoder takes.</exception>
    float[] Decode(IReadOnlyCollection<OrtValue> codes);

    /// <summary>
    /// Gets the ONNX metadata of the loaded models, keyed "encoder" (when loaded) and "decoder".
    /// </summary>
    IReadOnlyDictionary<string, OnnxSessionManager.ModelMetadataInfo> GetModelMetadata();
}
