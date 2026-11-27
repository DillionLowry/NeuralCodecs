using NeuralCodecs.Core.Configuration;
using NeuralCodecs.Core.Loading;

namespace NeuralCodecs.Core
{
    /// <summary>
    /// A neural audio codec. The encoder turns audio into discrete codes and the decoder turns codes
    /// back into audio.
    /// </summary>
    /// <remarks>
    /// The code layout differs between codecs (one tensor, several levels, or tokens plus a length),
    /// so encoding and decoding are defined by each backend and model.
    /// </remarks>
    public interface INeuralCodec : IDisposable
    {
        /// <summary>
        /// Gets the configuration settings for the neural codec model.
        /// </summary>
        IModelConfig Config { get; }

        /// <summary>
        /// Gets the sample rate in Hz of the audio the codec takes and returns.
        /// </summary>
        int SampleRate { get; }

        /// <summary>
        /// Gets whether an encoder is loaded. A decoder-only instance decodes codes but cannot run
        /// <see cref="Run"/>.
        /// </summary>
        bool CanEncode { get; }

        /// <summary>
        /// Encodes mono audio at <see cref="SampleRate"/> and decodes the codes back to audio.
        /// </summary>
        /// <param name="audio">Mono samples at <see cref="SampleRate"/>.</param>
        /// <returns>
        /// The reconstructed samples. A codec that pads the input to whole frames drops the
        /// reconstruction of that padding, so the result is no longer than <paramref name="audio"/>.
        /// </returns>
        float[] Run(float[] audio);
    }

    /// <summary>
    /// A model whose weights are loaded from a file after construction.
    /// </summary>
    public interface IWeightLoadable
    {
        /// <summary>
        /// Loads the model weights from the specified file path with optional loading options.
        /// </summary>
        /// <param name="path">The file path to the weights file or directory containing sharded checkpoint.</param>
        /// <param name="options">Optional loading options for sharded checkpoints and other parameters.</param>
        void LoadWeights(string path, ModelLoadOptions? options);
    }
}
