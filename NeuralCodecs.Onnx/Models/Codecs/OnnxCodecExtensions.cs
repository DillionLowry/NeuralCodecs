using NeuralCodecs.Core;
using NeuralCodecs.Core.Exceptions;
using NeuralCodecs.Onnx.Audio;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// File I/O convenience methods for <see cref="INeuralCodec"/>.
/// </summary>
public static class OnnxCodecExtensions
{
    /// <summary>
    /// Loads an audio file as mono samples at <see cref="INeuralCodec.InputSampleRate"/>.
    /// </summary>
    /// <param name="codec">The codec.</param>
    /// <param name="filePath">Path to the audio file.</param>
    /// <param name="cancellationToken">Cancels the load before it starts.</param>
    /// <returns>Mono samples at <see cref="INeuralCodec.InputSampleRate"/>.</returns>
    public static Task<float[]> LoadAudioAsync(this INeuralCodec codec, string filePath, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codec);
        return AudioFile.LoadAsync(filePath, codec.InputSampleRate, cancellationToken);
    }

    /// <summary>
    /// Writes mono audio to a 32-bit float WAV file at the audio's own sample rate.
    /// </summary>
    /// <param name="codec">The codec.</param>
    /// <param name="filePath">Output path. An existing file is replaced.</param>
    /// <param name="audio">Mono audio, usually from <see cref="INeuralCodec.Run"/> or a decode.</param>
    /// <param name="cancellationToken">Cancels the write before it starts.</param>
    public static Task SaveAudioAsync(this INeuralCodec codec, string filePath, AudioResult audio, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codec);
        return AudioFile.WriteWavAsync(filePath, audio.ToArray(), audio.SampleRate, WavSampleFormat.Float32, cancellationToken: cancellationToken);
    }

    /// <summary>
    /// Writes mono samples at <see cref="INeuralCodec.OutputSampleRate"/> to a 32-bit float WAV file.
    /// </summary>
    /// <param name="codec">The codec.</param>
    /// <param name="filePath">Output path. An existing file is replaced.</param>
    /// <param name="audio">Mono samples at <see cref="INeuralCodec.OutputSampleRate"/>.</param>
    /// <param name="cancellationToken">Cancels the write before it starts.</param>
    public static Task SaveAudioAsync(this INeuralCodec codec, string filePath, float[] audio, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codec);
        return AudioFile.WriteWavAsync(filePath, audio, codec.OutputSampleRate, WavSampleFormat.Float32, cancellationToken: cancellationToken);
    }

    /// <summary>
    /// Loads an audio file at <see cref="INeuralCodec.InputSampleRate"/>, runs it through
    /// <see cref="INeuralCodec.Run"/>, and writes the result to <paramref name="outputPath"/>.
    /// </summary>
    /// <param name="codec">The codec.</param>
    /// <param name="inputPath">Path to the input audio file.</param>
    /// <param name="outputPath">Path of the WAV file to write.</param>
    /// <param name="cancellationToken">Checked before each of the three steps.</param>
    /// <returns>The reconstructed audio at <see cref="INeuralCodec.OutputSampleRate"/>.</returns>
    /// <exception cref="ArgumentException">A path is null or empty.</exception>
    /// <exception cref="FileNotFoundException"><paramref name="inputPath"/> does not exist.</exception>
    /// <exception cref="CodecException">The codec was created without an encoder.</exception>
    public static async Task<AudioResult> ProcessAudioFileAsync(this INeuralCodec codec, string inputPath, string outputPath, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codec);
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
