using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Core
{
    /// <summary>
    /// Represents a neural codec model implementation that can be used for audio processing.
    /// </summary>
    public interface INeuralCodec : IDisposable
    {
        /// <summary>
        /// Gets the configuration settings for the neural codec model.
        /// </summary>
        IModelConfig Config { get; }
        
        /// <summary>
        /// Loads the model weights from the specified file path.
        /// </summary>
        /// <param name="path">The file path containing the model weights.</param>
        void LoadWeights(string path);
    }
    
    /// <summary>
    /// Represents a text-to-speech model implementation.
    /// </summary>
    public interface ITTSModel : INeuralCodec
    {
        /// <summary>
        /// Generates speech audio from the specified text.
        /// </summary>
        /// <param name="text">The input text to synthesize.</param>
        /// <returns>A float array containing the synthesized audio waveform.</returns>
        float[] GenerateSpeech(string text);
        
        /// <summary>
        /// Asynchronously generates speech audio from the specified text.
        /// </summary>
        /// <param name="text">The input text to synthesize.</param>
        /// <returns>A task that represents the asynchronous operation. The value of the TResult parameter contains the synthesized audio waveform.</returns>
        Task<float[]> GenerateSpeechAsync(string text);
        
        /// <summary>
        /// Generates speech in a streaming fashion from the specified text.
        /// </summary>
        /// <param name="text">The input text to synthesize.</param>
        /// <returns>An enumerable of audio chunks that can be processed as they are generated.</returns>
        IAsyncEnumerable<float[]> GenerateSpeechStreaming(string text);
    }
    
    /// <summary>
    /// Represents an audio encoder-decoder model implementation.
    /// </summary>
    public interface IAudioCodec : INeuralCodec
    {
        /// <summary>
        /// Encodes audio waveform to a compressed latent representation.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <returns>The encoded latent representation.</returns>
        object Encode(float[] audio);
        
        /// <summary>
        /// Decodes a compressed latent representation back to audio waveform.
        /// </summary>
        /// <param name="latent">The latent representation to decode.</param>
        /// <returns>The decoded audio waveform.</returns>
        float[] Decode(object latent);
        
        /// <summary>
        /// Asynchronously encodes audio waveform to a compressed latent representation.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <returns>A task that represents the asynchronous operation. The value of the TResult parameter contains the encoded latent representation.</returns>
        Task<object> EncodeAsync(float[] audio);
        
        /// <summary>
        /// Asynchronously decodes a compressed latent representation back to audio waveform.
        /// </summary>
        /// <param name="latent">The latent representation to decode.</param>
        /// <returns>A task that represents the asynchronous operation. The value of the TResult parameter contains the decoded audio waveform.</returns>
        Task<float[]> DecodeAsync(object latent);
    }
}