namespace NeuralCodecs.Onnx.Models.Qwen3;

public interface IQwenTTS
{
    // --- Non-streaming single-item generation ---

    SynthesisResult Generate(SynthesisOptions options);
    SynthesisResult Generate(string text, int maxNewTokens = 1024, int? seed = null);
    SynthesisResult GenerateWithVoiceClone(
        string text,
        string referenceAudioPath,
        string? referenceText = null,
        string language = "auto",
        bool xVectorOnly = false,
        int maxNewTokens = 1024,
        int? seed = null);

    // --- Streaming generation ---

    /// <summary>
    /// Yields audio chunks as they are generated, enabling low-latency playback.
    /// The enumerator must be fully consumed or disposed to release ONNX resources.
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
        int overlapFrames = 1,
        int? seed = null);

    // --- Batch generation ---

    /// <summary>
    /// Synthesizes multiple texts in a single batched forward pass through the model.
    /// More efficient than calling <see cref="Generate(SynthesisOptions)"/> in a loop.
    /// </summary>
    List<SynthesisResult> GenerateBatch(BatchSynthesisOptions options);

    /// <summary>
    /// Batch generation convenience overload for multiple plain texts.
    /// </summary>
    List<SynthesisResult> GenerateBatch(IReadOnlyList<string> texts, int maxNewTokens = 1024, int? seed = null);

    // --- Utilities ---

    float[] ComputeSpeakerEmbedding(float[] wav, int sampleRate);
    (long[] Codes, int Frames, int Groups) EncodeAudio(float[] wav, int sampleRate);
    (float[] Audio, int SampleRate) DecodeAudio((long[] Codes, int Frames, int Groups) codes);
}