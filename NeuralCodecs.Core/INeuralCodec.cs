namespace NeuralCodecs.Core
{
    /// <summary>
    /// A neural audio codec. The encoder turns mono audio into discrete codes and the decoder turns
    /// codes back into audio.
    /// </summary>
    /// <remarks>
    /// This interface holds what a caller can use without knowing the code layout. Encoding and
    /// decoding are on <see cref="INeuralCodec{TCodes}"/>. Most codecs take and return audio at the
    /// same rate, but some do not (NeuCodec encodes 16 kHz and decodes to 24 kHz), so the two rates
    /// are separate.
    /// </remarks>
    public interface INeuralCodec : IDisposable
    {
        /// <summary>
        /// Gets the sample rate in Hz of the audio the encoder takes.
        /// </summary>
        int InputSampleRate { get; }

        /// <summary>
        /// Gets the sample rate in Hz of the audio the decoder produces.
        /// </summary>
        int OutputSampleRate { get; }

        /// <summary>
        /// Gets whether an encoder is loaded. A decoder-only instance decodes codes but cannot
        /// encode or run <see cref="Run"/>.
        /// </summary>
        bool CanEncode { get; }

        /// <summary>
        /// Encodes mono audio at <see cref="InputSampleRate"/> and decodes the codes back to audio.
        /// </summary>
        /// <param name="audio">Mono samples at <see cref="InputSampleRate"/>.</param>
        /// <returns>
        /// The reconstruction at <see cref="OutputSampleRate"/>. A codec that pads the input to whole
        /// frames drops the reconstruction of that padding, so the result is no longer than the input
        /// when both rates are equal.
        /// </returns>
        /// <exception cref="ArgumentException"><paramref name="audio"/> is empty or too short for the codec.</exception>
        /// <exception cref="Exceptions.CodecException">The codec was created without an encoder.</exception>
        /// <exception cref="ObjectDisposedException">The codec is disposed.</exception>
        AudioResult Run(ReadOnlyMemory<float> audio);
    }

    /// <summary>
    /// A neural audio codec with its code type.
    /// </summary>
    /// <typeparam name="TCodes">
    /// The codes the encoder produces. Codecs with one [codebooks, frames] grid use
    /// <see cref="AudioCodes"/>. Codecs with another layout, such as multi-scale levels, use their own type.
    /// </typeparam>
    public interface INeuralCodec<TCodes> : INeuralCodec
    {
        /// <summary>
        /// Encodes mono audio at <see cref="INeuralCodec.InputSampleRate"/>.
        /// </summary>
        /// <param name="audio">Mono samples at <see cref="INeuralCodec.InputSampleRate"/>.</param>
        /// <returns>The codes, in host memory and owned by the caller.</returns>
        /// <exception cref="ArgumentException"><paramref name="audio"/> is empty or too short for the codec.</exception>
        /// <exception cref="Exceptions.CodecException">The codec was created without an encoder.</exception>
        /// <exception cref="ObjectDisposedException">The codec is disposed.</exception>
        TCodes Encode(ReadOnlyMemory<float> audio);

        /// <summary>
        /// Decodes codes to mono audio at <see cref="INeuralCodec.OutputSampleRate"/>.
        /// </summary>
        /// <param name="codes">Codes in the layout <see cref="Encode"/> produces.</param>
        /// <returns>
        /// The decoded audio. Its length follows the decoder, so it can include the reconstruction of
        /// padding the encoder added, or end a few samples short of whole frames.
        /// </returns>
        /// <exception cref="ArgumentNullException"><paramref name="codes"/> is null.</exception>
        /// <exception cref="ArgumentException"><paramref name="codes"/> does not match the codec's layout.</exception>
        /// <exception cref="ObjectDisposedException">The codec is disposed.</exception>
        AudioResult Decode(TCodes codes);
    }
}
