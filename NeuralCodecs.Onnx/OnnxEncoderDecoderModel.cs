using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Core;
using NeuralCodecs.Core.Configuration;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Provides a base implementation for ONNX-based encoder-decoder models like DAC.
    /// Supports models that are split into separate encoder and decoder ONNX files.
    /// </summary>
    public abstract class OnnxEncoderDecoderModel : OnnxModelBase, IAudioCodec
    {
        private InferenceSession? _encoderSession;
        private InferenceSession? _decoderSession;
        private string? _encoderInputName;
        private string? _encoderOutputName;
        private string? _decoderInputName;
        private string? _decoderOutputName;

        /// <summary>
        /// Initializes a new instance of the <see cref="OnnxEncoderDecoderModel"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        protected OnnxEncoderDecoderModel(IModelConfig config) 
            : base(config)
        {
        }

        /// <summary>
        /// Gets the encoder inference session.
        /// </summary>
        protected InferenceSession EncoderSession => _encoderSession ?? throw new InvalidOperationException("Encoder not loaded.");

        /// <summary>
        /// Gets the decoder inference session.
        /// </summary>
        protected InferenceSession DecoderSession => _decoderSession ?? throw new InvalidOperationException("Decoder not loaded.");

        /// <summary>
        /// Gets the name of the encoder input tensor.
        /// </summary>
        protected string EncoderInputName => _encoderInputName ?? throw new InvalidOperationException("Encoder input name not set.");

        /// <summary>
        /// Gets the name of the encoder output tensor.
        /// </summary>
        protected string EncoderOutputName => _encoderOutputName ?? throw new InvalidOperationException("Encoder output name not set.");

        /// <summary>
        /// Gets the name of the decoder input tensor.
        /// </summary>
        protected string DecoderInputName => _decoderInputName ?? throw new InvalidOperationException("Decoder input name not set.");

        /// <summary>
        /// Gets the name of the decoder output tensor.
        /// </summary>
        protected string DecoderOutputName => _decoderOutputName ?? throw new InvalidOperationException("Decoder output name not set.");

        /// <summary>
        /// Loads separate encoder and decoder ONNX models.
        /// </summary>
        /// <param name="encoderPath">The path to the encoder ONNX model.</param>
        /// <param name="decoderPath">The path to the decoder ONNX model.</param>
        /// <param name="options">Optional session options.</param>
        public virtual void LoadEncoderDecoder(string encoderPath, string decoderPath, SessionOptions? options = null)
        {
            if (!File.Exists(encoderPath))
                throw new FileNotFoundException($"Encoder model not found: {encoderPath}");
            
            if (!File.Exists(decoderPath))
                throw new FileNotFoundException($"Decoder model not found: {decoderPath}");

            // Dispose existing sessions
            _encoderSession?.Dispose();
            _decoderSession?.Dispose();

            // Load encoder
            _encoderSession = new InferenceSession(encoderPath, options ?? new SessionOptions());
            _encoderInputName = _encoderSession.InputMetadata.Keys.First();
            _encoderOutputName = _encoderSession.OutputMetadata.Keys.First();

            // Load decoder
            _decoderSession = new InferenceSession(decoderPath, options ?? new SessionOptions());
            _decoderInputName = _decoderSession.InputMetadata.Keys.First();
            _decoderOutputName = _decoderSession.OutputMetadata.Keys.First();

            OnEncoderDecoderLoaded();
        }

        /// <summary>
        /// Loads encoder and decoder from a directory containing both models.
        /// Expects files named "encoder.onnx" and "decoder.onnx".
        /// </summary>
        /// <param name="modelDirectory">The directory containing encoder and decoder models.</param>
        /// <param name="options">Optional session options.</param>
        public virtual void LoadFromDirectory(string modelDirectory, SessionOptions? options = null)
        {
            var encoderPath = Path.Combine(modelDirectory, "encoder.onnx");
            var decoderPath = Path.Combine(modelDirectory, "decoder.onnx");
            
            LoadEncoderDecoder(encoderPath, decoderPath, options);
        }

        /// <summary>
        /// Loads encoder and decoder with custom filenames.
        /// </summary>
        /// <param name="modelDirectory">The directory containing the models.</param>
        /// <param name="encoderFilename">The encoder model filename.</param>
        /// <param name="decoderFilename">The decoder model filename.</param>
        /// <param name="options">Optional session options.</param>
        public virtual void LoadFromDirectory(string modelDirectory, string encoderFilename, string decoderFilename, SessionOptions? options = null)
        {
            var encoderPath = Path.Combine(modelDirectory, encoderFilename);
            var decoderPath = Path.Combine(modelDirectory, decoderFilename);
            
            LoadEncoderDecoder(encoderPath, decoderPath, options);
        }

        /// <summary>
        /// Called when both encoder and decoder models are loaded.
        /// </summary>
        protected virtual void OnEncoderDecoderLoaded()
        {
            OnModelLoaded();
        }

        /// <summary>
        /// Encodes audio waveform to a compressed latent representation.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <returns>The encoded latent representation as a float array.</returns>
        public virtual object Encode(float[] audio)
        {
            var audioShape = GetEncoderInputShape(audio.Length);
            var inputs = new[]
            {
                OnnxTensorConverter.ToNamedOnnxValue(EncoderInputName, audio, audioShape)
            };

            using var results = EncoderSession.Run(inputs);
            var output = results.First(r => r.Name == EncoderOutputName);
            return OnnxTensorConverter.FromOnnxValue(output.Value);
        }

        /// <summary>
        /// Decodes a compressed latent representation back to audio waveform.
        /// </summary>
        /// <param name="latent">The latent representation to decode.</param>
        /// <returns>The decoded audio waveform.</returns>
        public virtual float[] Decode(object latent)
        {
            if (latent is not float[] latentArray)
                throw new ArgumentException("Latent representation must be a float array.", nameof(latent));

            var latentShape = GetDecoderInputShape(latentArray.Length);
            var inputs = new[]
            {
                OnnxTensorConverter.ToNamedOnnxValue(DecoderInputName, latentArray, latentShape)
            };

            using var results = DecoderSession.Run(inputs);
            var output = results.First(r => r.Name == DecoderOutputName);
            return OnnxTensorConverter.FromOnnxValue(output.Value);
        }

        /// <summary>
        /// Asynchronously encodes audio waveform to a compressed latent representation.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <returns>A task that represents the asynchronous operation.</returns>
        public virtual async Task<object> EncodeAsync(float[] audio)
        {
            return await Task.Run(() => Encode(audio));
        }

        /// <summary>
        /// Asynchronously decodes a compressed latent representation back to audio waveform.
        /// </summary>
        /// <param name="latent">The latent representation to decode.</param>
        /// <returns>A task that represents the asynchronous operation.</returns>
        public virtual async Task<float[]> DecodeAsync(object latent)
        {
            return await Task.Run(() => Decode(latent));
        }

        /// <summary>
        /// Gets the expected input shape for the encoder given the audio length.
        /// Default implementation assumes [batch_size, channels, length] format.
        /// Override in derived classes for different shapes.
        /// </summary>
        /// <param name="audioLength">The length of the audio input.</param>
        /// <returns>The expected input shape array.</returns>
        protected virtual int[] GetEncoderInputShape(int audioLength)
        {
            // Default: [batch_size=1, channels=1, length]
            return new int[] { 1, 1, audioLength };
        }

        /// <summary>
        /// Gets the expected input shape for the decoder given the latent length.
        /// Default implementation assumes [batch_size, latent_dim, time_steps] format.
        /// Override in derived classes for different shapes.
        /// </summary>
        /// <param name="latentLength">The length of the latent input.</param>
        /// <returns>The expected input shape array.</returns>
        protected virtual int[] GetDecoderInputShape(int latentLength)
        {
            // This is model-specific and should be overridden
            // Default: assume flattened latent
            return new int[] { 1, latentLength };
        }

        /// <summary>
        /// Performs a full encode-decode cycle for testing purposes.
        /// </summary>
        /// <param name="audio">The input audio waveform.</param>
        /// <returns>The reconstructed audio waveform.</returns>
        public virtual float[] EncodeDecodeRoundTrip(float[] audio)
        {
            var latent = Encode(audio);
            return Decode(latent);
        }

        /// <summary>
        /// Validates that both encoder and decoder are loaded and compatible.
        /// </summary>
        /// <returns>True if both models are loaded and appear compatible.</returns>
        public virtual bool ValidateEncoderDecoder()
        {
            try
            {
                if (_encoderSession == null || _decoderSession == null)
                    return false;

                // Check that encoder output can feed into decoder input
                var encoderOutputMeta = _encoderSession.OutputMetadata[EncoderOutputName];
                var decoderInputMeta = _decoderSession.InputMetadata[DecoderInputName];

                // Basic compatibility check - element types should match
                return encoderOutputMeta.ElementType == decoderInputMeta.ElementType;
            }
            catch
            {
                return false;
            }
        }

        /// <summary>
        /// Gets metadata about the encoder model.
        /// </summary>
        /// <returns>Metadata about the encoder model.</returns>
        public OnnxModelMetadata GetEncoderMetadata()
        {
            if (_encoderSession == null)
                throw new InvalidOperationException("Encoder not loaded.");
            
            return OnnxModelMetadata.FromSession(_encoderSession);
        }

        /// <summary>
        /// Gets metadata about the decoder model.
        /// </summary>
        /// <returns>Metadata about the decoder model.</returns>
        public OnnxModelMetadata GetDecoderMetadata()
        {
            if (_decoderSession == null)
                throw new InvalidOperationException("Decoder not loaded.");
            
            return OnnxModelMetadata.FromSession(_decoderSession);
        }

        /// <inheritdoc />
        public override void LoadWeights(string path)
        {
            // Assume path is a directory containing encoder.onnx and decoder.onnx
            if (Directory.Exists(path))
            {
                LoadFromDirectory(path);
            }
            else
            {
                throw new ArgumentException($"Path must be a directory containing encoder and decoder models: {path}");
            }
        }

        /// <inheritdoc />
        public override void Dispose()
        {
            _encoderSession?.Dispose();
            _decoderSession?.Dispose();
            _encoderSession = null;
            _decoderSession = null;
            base.Dispose();
        }
    }

    /// <summary>
    /// A concrete implementation of OnnxEncoderDecoderModel for general-purpose audio codecs.
    /// </summary>
    public class GenericOnnxAudioCodec : OnnxEncoderDecoderModel
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="GenericOnnxAudioCodec"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        public GenericOnnxAudioCodec(IModelConfig config) : base(config)
        {
        }

        /// <summary>
        /// Factory method for creating a generic ONNX audio codec.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        /// <returns>A new GenericOnnxAudioCodec instance.</returns>
        public static GenericOnnxAudioCodec Create(IModelConfig config)
        {
            return new GenericOnnxAudioCodec(config);
        }
    }

    /// <summary>
    /// A specialized implementation for DAC (Descript Audio Codec) models.
    /// </summary>
    public class DacOnnxModel : OnnxEncoderDecoderModel
    {
        /// <summary>
        /// Initializes a new instance of the <see cref="DacOnnxModel"/> class.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        public DacOnnxModel(IModelConfig config) : base(config)
        {
        }

        /// <summary>
        /// Gets the encoder input shape for DAC models.
        /// DAC expects [batch_size, channels, samples] format.
        /// </summary>
        /// <param name="audioLength">The length of the audio input.</param>
        /// <returns>The expected input shape array.</returns>
        protected override int[] GetEncoderInputShape(int audioLength)
        {
            return new int[] { 1, 1, audioLength };
        }

        /// <summary>
        /// Gets the decoder input shape for DAC models.
        /// DAC latents are typically [batch_size, latent_dim, time_steps].
        /// </summary>
        /// <param name="latentLength">The length of the latent input.</param>
        /// <returns>The expected input shape array.</returns>
        protected override int[] GetDecoderInputShape(int latentLength)
        {
            // DAC typically uses a compression ratio, so we need to infer the shape
            // This is a simplified assumption - actual DAC models may vary
            var timeSteps = latentLength / 1024; // Assuming 1024 latent dimensions
            return new int[] { 1, 1024, Math.Max(1, timeSteps) };
        }

        /// <summary>
        /// Factory method for creating a DAC ONNX model.
        /// </summary>
        /// <param name="config">The model configuration.</param>
        /// <returns>A new DacOnnxModel instance.</returns>
        public static DacOnnxModel Create(IModelConfig config)
        {
            return new DacOnnxModel(config);
        }
    }
}
