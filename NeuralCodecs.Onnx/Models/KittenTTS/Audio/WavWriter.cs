namespace NeuralCodecs.Onnx.Models.KittenTTS.Audio;

public static class WavWriter
{
    /// <summary>Writes 32-bit float PCM WAV, matching numpy float32 output from soundfile.write.</summary>
    public static void Write(string path, ReadOnlySpan<float> samples, int sampleRate, int channels = 1)
    {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var bw = new BinaryWriter(fs);

        int byteRate = sampleRate * channels * sizeof(float);
        int blockAlign = channels * sizeof(float);
        int dataSize = samples.Length * sizeof(float);

        bw.Write("RIFF"u8.ToArray());
        bw.Write(36 + dataSize);
        bw.Write("WAVE"u8.ToArray());

        bw.Write("fmt "u8.ToArray());
        bw.Write(16);
        bw.Write((short)3); // WAVE_FORMAT_IEEE_FLOAT
        bw.Write((short)channels);
        bw.Write(sampleRate);
        bw.Write(byteRate);
        bw.Write((short)blockAlign);
        bw.Write((short)32);

        bw.Write("data"u8.ToArray());
        bw.Write(dataSize);
        foreach (float s in samples) bw.Write(s);
    }
}
