using NeuralCodecs.Core.Tts;

namespace NeuralCodecs.Onnx.Models.Qwen3;

/// <summary>
/// Qwen3-TTS generation methods beyond <see cref="ITextToSpeech"/>, with
/// results that include the codec codes.
/// </summary>
public interface IQwenTTS
{
    /// <summary>
    /// Generates audio for <see cref="SynthesisOptions.Text"/> with the voice and sampling settings
    /// in <paramref name="options"/>.
    /// </summary>
    SynthesisResult Generate(SynthesisOptions options);

    /// <summary>
    /// Generates audio for <paramref name="text"/> with the default voice and sampling settings.
    /// </summary>
    SynthesisResult Generate(string text, int maxNewTokens = 1024, int? seed = null);

    /// <summary>
    /// Generates audio in the voice of a reference WAV file. <paramref name="referenceText"/> is
    /// the transcript, or a path to a text file that holds it. With <paramref name="xVectorOnly"/>,
    /// only the speaker embedding is used and no transcript is needed.
    /// </summary>
    SynthesisResult GenerateWithVoiceClone(
        string text,
        string referenceAudioPath,
        string? referenceText = null,
        string language = "auto",
        bool xVectorOnly = false,
        int maxNewTokens = 1024,
        int? seed = null);


    /// <summary>
    /// Yields audio chunks as they are generated, enabling low-latency playback. Arguments are
    /// checked when this is called. The enumerator must be fully consumed or disposed to release
    /// ONNX resources.
    /// </summary>
    IEnumerable<StreamingChunk> GenerateStreaming(StreamingOptions options, CancellationToken cancellationToken = default);

    /// <summary>
    /// Streaming generation with voice cloning from a reference audio file.
    /// </summary>
    IEnumerable<StreamingChunk> GenerateStreamingWithVoiceClone(
        string text,
        string referenceAudioPath,
        string? referenceText = null,
        string language = "auto",
        bool xVectorOnly = false,
        int maxNewTokens = 1024,
        int chunkSizeFrames = 10,
        bool decodeChunks = true,
        int overlapFrames = 3,
        int? seed = null);

    /// <summary>
    /// Synthesizes multiple texts in a single batched forward pass through the model. More
    /// efficient than calling <see cref="Generate(SynthesisOptions)"/> in a loop.
    /// </summary>
    List<SynthesisResult> GenerateBatch(BatchSynthesisOptions options);

    /// <summary>
    /// Batch generation convenience overload for multiple plain texts.
    /// </summary>
    List<SynthesisResult> GenerateBatch(IReadOnlyList<string> texts, int maxNewTokens = 1024, int? seed = null);

    /// <summary>
    /// Computes the speaker embedding of mono audio. Requires a Base model.
    /// </summary>
    float[] ComputeSpeakerEmbedding(float[] wav, int sampleRate);

    /// <summary>
    /// Encodes mono audio to codec codes, stored frame by frame with <c>Groups</c> codes per frame.
    /// </summary>
    (long[] Codes, int Frames, int Groups) EncodeAudio(float[] wav, int sampleRate);

    /// <summary>
    /// Decodes codec codes from <see cref="EncodeAudio"/> or generation back to audio.
    /// </summary>
    (float[] Audio, int SampleRate) DecodeAudio((long[] Codes, int Frames, int Groups) codes);
}