using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Audio;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// File I/O convenience methods for <see cref="IOnnxCodec"/>.
/// </summary>
public static class OnnxCodecExtensions
{
    /// <summary>
    /// Loads an audio file as mono samples at <see cref="Core.INeuralCodec.SampleRate"/>.
    /// </summary>
    /// <param name="codec">The codec.</param>
    /// <param name="filePath">Path to the audio file.</param>
    /// <param name="cancellationToken">Cancels the load before it starts.</param>
    /// <returns>Mono samples at <see cref="Core.INeuralCodec.SampleRate"/>.</returns>
    public static Task<float[]> LoadAudioAsync(this IOnnxCodec codec, string filePath, CancellationToken cancellationToken = default) =>
        AudioFile.LoadAsync(filePath, codec.SampleRate, cancellationToken);

    /// <summary>
    /// Writes mono samples at <see cref="Core.INeuralCodec.SampleRate"/> to a 32-bit float WAV file.
    /// </summary>
    /// <param name="codec">The codec.</param>
    /// <param name="filePath">Output path. An existing file is replaced.</param>
    /// <param name="audio">Mono samples at <see cref="Core.INeuralCodec.SampleRate"/>.</param>
    /// <param name="cancellationToken">Cancels the write before it starts.</param>
    public static Task SaveAudioAsync(this IOnnxCodec codec, string filePath, float[] audio, CancellationToken cancellationToken = default) =>
        AudioFile.WriteWavAsync(filePath, audio, codec.SampleRate, WavSampleFormat.Float32, cancellationToken: cancellationToken);

    /// <summary>
    /// Loads an audio file at <see cref="Core.INeuralCodec.SampleRate"/>, runs it through
    /// <see cref="Core.INeuralCodec.Run"/>, and writes the result to <paramref name="outputPath"/>.
    /// </summary>
    /// <param name="codec">The codec.</param>
    /// <param name="inputPath">Path to the input audio file.</param>
    /// <param name="outputPath">Path of the WAV file to write.</param>
    /// <param name="cancellationToken">Checked before each of the three steps.</param>
    /// <returns>The reconstructed samples.</returns>
    /// <exception cref="ArgumentException">A path is null or empty.</exception>
    /// <exception cref="FileNotFoundException"><paramref name="inputPath"/> does not exist.</exception>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    public static async Task<float[]> ProcessAudioFileAsync(this IOnnxCodec codec, string inputPath, string outputPath, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(inputPath);
        ArgumentException.ThrowIfNullOrEmpty(outputPath);
        if (!File.Exists(inputPath))
            throw new FileNotFoundException($"Input audio file not found: {inputPath}", inputPath);

        var audio = await codec.LoadAudioAsync(inputPath, cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        var reconstructed = codec.Run(audio);
        await codec.SaveAudioAsync(outputPath, reconstructed, cancellationToken).ConfigureAwait(false);
        return reconstructed;
    }
}
