using NeuralCodecs.Core.Tts;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Qwen3-TTS generation methods beyond <see cref="ITextToSpeech"/>, with
/// results that include the codec codes.
/// </summary>
internal interface IQwenTTS
{
    /// <summary>
    /// Generates audio for <see cref="SynthesisOptions.Text"/> with the voice and sampling settings
    /// in <paramref name="options"/>.
    /// </summary>
    Qwen3TTS.SynthesisResult Generate(SynthesisOptions options, CancellationToken cancellationToken = default);

    /// <summary>
    /// Generates audio for <paramref name="text"/> with the default voice and sampling settings.
    /// </summary>
    Qwen3TTS.SynthesisResult Generate(string text, int maxNewTokens = 1024, int? seed = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Generates audio in the voice of a reference recording. The transcript comes from
    /// <paramref name="referenceText"/> or the file at <paramref name="referenceTextPath"/>. With
    /// <paramref name="xVectorOnly"/>, only the speaker embedding is used and no transcript is needed.
    /// </summary>
    Qwen3TTS.SynthesisResult GenerateWithVoiceClone(
        string text,
        string referenceAudioPath,
        string? referenceText = null,
        string language = "auto",
        bool xVectorOnly = false,
        int maxNewTokens = 1024,
        int? seed = null,
        string? referenceTextPath = null,
        CancellationToken cancellationToken = default);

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
        int? seed = null,
        string? referenceTextPath = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Synthesizes multiple texts in a single batched forward pass through the model. More
    /// efficient than calling <see cref="Generate(SynthesisOptions, CancellationToken)"/> in a loop.
    /// </summary>
    List<Qwen3TTS.SynthesisResult> GenerateBatch(BatchSynthesisOptions options, CancellationToken cancellationToken = default);

    /// <summary>
    /// Batch generation convenience overload for multiple plain texts.
    /// </summary>
    List<Qwen3TTS.SynthesisResult> GenerateBatch(IReadOnlyList<string> texts, int maxNewTokens = 1024, int? seed = null, CancellationToken cancellationToken = default);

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