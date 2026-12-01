using NeuralCodecs.Onnx.Audio;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Audio processing of <c>DacInterface</c> in outetts 0.4.4: loudness normalization of encoder
/// input and decoder output, and the fades applied to each decoded piece.
/// </summary>
internal static class OuteTTSAudio
{
    /// <summary>Sample rate of the DAC speech codec.</summary>
    public const int SampleRate = 24000;

    /// <summary>Codec frames decoded at once, upstream's <c>dac_decoding_chunk</c>.</summary>
    public const int DecodingChunkFrames = 2048;

    private const double FadeSeconds = 0.015;
    private const double TargetLufs = -18.0;
    private const double PeakLimitDb = -1.0;

    // pyloudnorm's block size. Shorter audio is measured with zeros appended.
    private const double LoudnessBlockSeconds = 0.4;

    /// <summary>
    /// Copies the audio normalized to -18 LUFS, then scales it to a -1 dBFS peak if it exceeds
    /// that, as <c>process_audio_tensor</c> does.
    /// </summary>
    public static float[] Normalize(ReadOnlySpan<float> audio)
    {
        var buffer = new float[Math.Max(audio.Length, (int)(LoudnessBlockSeconds * SampleRate))];
        audio.CopyTo(buffer);
        Loudness.Normalize(buffer, SampleRate, TargetLufs);

        var peak = 0f;
        foreach (var sample in buffer)
            peak = Math.Max(peak, Math.Abs(sample));

        var limit = (float)Math.Pow(10.0, PeakLimitDb / 20.0);
        if (peak > limit)
        {
            var gain = limit / peak;
            for (int i = 0; i < buffer.Length; i++)
                buffer[i] *= gain;
        }
        return buffer.Length == audio.Length ? buffer : buffer[..audio.Length];
    }

    /// <summary>
    /// Fades the first and last 15 ms in and out linearly, each at most half the audio, as
    /// <c>apply_fade</c> does. The ramps run from 0 to 1 inclusive, like <c>torch.linspace</c>.
    /// </summary>
    public static void ApplyFade(Span<float> audio)
    {
        int length = Math.Min((int)(SampleRate * FadeSeconds), audio.Length / 2);
        if (length == 0)
            return;

        var tail = audio[(audio.Length - length)..];
        for (int i = 0; i < length; i++)
        {
            float ramp = length == 1 ? 0f : i / (float)(length - 1);
            audio[i] *= ramp;
            tail[i] *= 1f - ramp;
        }
    }
}
