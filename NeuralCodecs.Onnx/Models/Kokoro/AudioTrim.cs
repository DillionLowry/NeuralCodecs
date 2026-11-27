using System.Linq;

namespace NeuralCodecs.Onnx.Models.Kokoro;

internal static class AudioTrim
{
    public static (float[] Trimmed, int Start, int End) Trim(
        float[] y,
        float topDb = 60f,
        int frameLength = 2048,
        int hopLength = 512)
    {
        var rms = ComputeRms(y, frameLength, hopLength);

        var refValue = 0f;
        foreach (var v in rms.Where(v => v > refValue))
        {
            refValue = v;
        }

        const float amin = 1e-5f;
        var refDb = 20f * MathF.Log10(MathF.Max(amin, refValue));

        int firstIndex = -1, lastIndex = -1;
        for (var i = 0; i < rms.Length; i++)
        {
            var db = 20f * MathF.Log10(MathF.Max(amin, rms[i])) - refDb;
            if (db <= -topDb) continue;
            if (firstIndex < 0) firstIndex = i;
            lastIndex = i;
        }

        int start, end;
        if (firstIndex < 0)
        {
            start = 0;
            end = 0;
        }
        else
        {
            start = firstIndex * hopLength;
            end = Math.Min(y.Length, (lastIndex + 1) * hopLength);
        }

        var trimmed = new float[Math.Max(0, end - start)];
        if (trimmed.Length > 0)
            Array.Copy(y, start, trimmed, 0, trimmed.Length);

        return (trimmed, start, end);
    }

    private static float[] ComputeRms(float[] y, int frameLength, int hopLength)
    {
        var pad = frameLength / 2;
        var padded = new float[y.Length + 2 * pad];
        Array.Copy(y, 0, padded, pad, y.Length);

        var frameCount = 1 + (padded.Length - frameLength) / hopLength;
        var rms = new float[frameCount];

        for (var f = 0; f < frameCount; f++)
        {
            var offset = f * hopLength;
            double sumSquares = 0;
            for (var i = 0; i < frameLength; i++)
            {
                var sample = (double)padded[offset + i];
                sumSquares += sample * sample;
            }
            rms[f] = (float)Math.Sqrt(sumSquares / frameLength);
        }

        return rms;
    }
}