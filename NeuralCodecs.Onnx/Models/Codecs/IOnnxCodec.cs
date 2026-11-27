using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Audio;
using NeuralCodecs.Onnx.Runtime;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A neural audio codec that runs on ONNX Runtime.
/// </summary>
/// <remarks>
/// <see cref="LoadAudioAsync"/>, <see cref="SaveAudioAsync"/> and <see cref="ProcessAudioFileAsync"/>
/// have default implementations, which C# exposes only through the interface: call them on an
/// <see cref="IOnnxCodec"/> reference, for example <c>IOnnxCodec codec = new DAC(...)</c>.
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

    /// <summary>
    /// Loads an audio file as mono samples at <see cref="INeuralCodec.SampleRate"/>.
    /// </summary>
    /// <param name="filePath">Path to the audio file.</param>
    /// <param name="cancellationToken">Cancels the load before it starts.</param>
    /// <returns>Mono samples at <see cref="INeuralCodec.SampleRate"/>.</returns>
    Task<float[]> LoadAudioAsync(string filePath, CancellationToken cancellationToken = default) =>
        AudioFile.LoadAsync(filePath, SampleRate, cancellationToken);

    /// <summary>
    /// Writes mono samples at <see cref="INeuralCodec.SampleRate"/> to a 32-bit float WAV file.
    /// </summary>
    /// <param name="filePath">Output path. An existing file is replaced.</param>
    /// <param name="audio">Mono samples at <see cref="INeuralCodec.SampleRate"/>.</param>
    /// <param name="cancellationToken">Cancels the write before it starts.</param>
    Task SaveAudioAsync(string filePath, float[] audio, CancellationToken cancellationToken = default) =>
        AudioFile.WriteWavAsync(filePath, audio, SampleRate, WavSampleFormat.Float32, cancellationToken: cancellationToken);

    /// <summary>
    /// Loads an audio file at <see cref="INeuralCodec.SampleRate"/>, runs it through <see cref="INeuralCodec.Run"/>,
    /// and writes the result to <paramref name="outputPath"/>.
    /// </summary>
    /// <param name="inputPath">Path to the input audio file.</param>
    /// <param name="outputPath">Path of the WAV file to write.</param>
    /// <param name="cancellationToken">Checked before each of the three steps.</param>
    /// <returns>The reconstructed samples.</returns>
    /// <exception cref="ArgumentException">A path is null or empty.</exception>
    /// <exception cref="FileNotFoundException"><paramref name="inputPath"/> does not exist.</exception>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    async Task<float[]> ProcessAudioFileAsync(string inputPath, string outputPath, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(inputPath);
        ArgumentException.ThrowIfNullOrEmpty(outputPath);
        if (!File.Exists(inputPath))
            throw new FileNotFoundException($"Input audio file not found: {inputPath}", inputPath);

        var audio = await LoadAudioAsync(inputPath, cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        var reconstructed = Run(audio);
        await SaveAudioAsync(outputPath, reconstructed, cancellationToken).ConfigureAwait(false);
        return reconstructed;
    }
}
