using NeuralCodecs.Core;
using NeuralCodecs.Core.Tts;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Qwen3-TTS generation methods beyond <see cref="ITextToSpeech{TOptions}"/>, with results that
/// include the codec codes.
/// </summary>
internal interface IQwenTTS
{
    /// <summary>
    /// Generates speech for <paramref name="text"/> and returns the audio with the codec codes.
    /// </summary>
    SpeechGenerationResult GenerateDetailed(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Creates a voice to clone from a reference recording and its transcript.
    /// </summary>
    Qwen3Voice CreateVoice(string referenceAudioPath, string? referenceText = null, bool xVectorOnly = false, string? referenceTextPath = null);

    /// <summary>
    /// Yields chunks as they are generated, enabling low-latency playback. Arguments are checked
    /// when this is called. The enumerator must be fully consumed or disposed to release ONNX
    /// resources.
    /// </summary>
    IEnumerable<Qwen3StreamingChunk> GenerateStreaming(string text, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Generates several texts, each with its own options.
    /// </summary>
    IReadOnlyList<SpeechGenerationResult> GenerateBatch(IReadOnlyList<Qwen3Request> requests, int? maxNewTokens = null, CancellationToken cancellationToken = default);

    /// <summary>
    /// Generates several texts with the same options.
    /// </summary>
    IReadOnlyList<SpeechGenerationResult> GenerateBatch(IReadOnlyList<string> texts, Qwen3GenerationOptions? options = null, CancellationToken cancellationToken = default);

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

    /// <summary>
    /// Decodes a [codebooks, frames] grid back to audio.
    /// </summary>
    (float[] Audio, int SampleRate) DecodeAudio(AudioCodes codes);
}
