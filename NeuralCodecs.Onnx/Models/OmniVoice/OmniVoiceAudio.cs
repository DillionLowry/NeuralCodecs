namespace NeuralCodecs.Onnx.Models.OmniVoice;

/// <summary>
/// Mono audio processing matching omnivoice.utils.audio, including the pydub silence rules. Loading
/// and resampling are in <see cref="global::NeuralCodecs.Onnx.Audio.AudioFile"/> and <see cref="global::NeuralCodecs.Onnx.Audio.AudioResampler"/>.
/// </summary>
internal static class OmniVoiceAudio
{
    private const double MaxAmplitude = 32768.0;
    private const int EdgeChunkMs = 10;
    private const int SeekStepMs = 10;

    /// <summary>
    /// Removes middle silences longer than midSil ms and trims edge silences.
    /// </summary>
    public static float[] RemoveSilence(float[] audio, int sampleRate, int midSil, int leadSil, int trailSil)
    {
        const double thresholdDb = -50;
        var wave = ToPcm(audio);

        if (midSil > 0)
        {
            var ranges = DetectNonsilent(wave, sampleRate, midSil, thresholdDb);
            for (var i = 0; i < ranges.Count; i++)
                ranges[i] = (ranges[i].Start - midSil, ranges[i].End + midSil);
            for (var i = 0; i + 1 < ranges.Count; i++)
            {
                if (ranges[i + 1].Start < ranges[i].End)
                {
                    var middle = FloorDivideByTwo(ranges[i].End + ranges[i + 1].Start);
                    ranges[i] = (ranges[i].Start, middle);
                    ranges[i + 1] = (middle, ranges[i + 1].End);
                }
            }

            var length = LengthMs(wave, sampleRate);
            var joined = new List<short>(wave.Length);
            foreach (var (start, end) in ranges)
                joined.AddRange(Slice(wave, sampleRate, Math.Max(start, 0), Math.Min(end, length)));
            wave = [.. joined];
        }

        var lead = Math.Max(0, DetectLeadingSilence(wave, sampleRate, thresholdDb) - leadSil);
        wave = Slice(wave, sampleRate, lead, LengthMs(wave, sampleRate));
        Array.Reverse(wave);
        var trail = Math.Max(0, DetectLeadingSilence(wave, sampleRate, thresholdDb) - trailSil);
        wave = Slice(wave, sampleRate, trail, LengthMs(wave, sampleRate));
        Array.Reverse(wave);
        return FromPcm(wave);
    }

    /// <summary>
    /// Trims audio over trimThreshold seconds at a silence near maxDuration.
    /// </summary>
    public static float[] TrimLongAudio(
        float[] audio, int sampleRate, double maxDuration = 15.0, double minDuration = 3.0, double trimThreshold = 20.0)
    {
        if (audio.Length / (double)sampleRate <= trimThreshold)
            return audio;

        var wave = ToPcm(audio);
        var nonsilent = DetectNonsilent(wave, sampleRate, 100, -40);
        if (nonsilent.Count == 0)
            return audio;

        var maxMs = (int)(maxDuration * 1000);
        var minMs = (int)(minDuration * 1000);
        var split = 0;
        foreach (var (start, end) in nonsilent)
        {
            if (start > split && start <= maxMs)
                split = start;
            if (end > maxMs)
                break;
        }

        var length = LengthMs(wave, sampleRate);
        if (split < minMs)
            split = Math.Min(maxMs, length);
        return FromPcm(Slice(wave, sampleRate, 0, Math.Min(split, length)));
    }

    public static float[] FadeAndPad(float[] audio, double padDuration, double fadeDuration, int sampleRate)
    {
        if (audio.Length == 0)
            return audio;

        var fadeSamples = (int)(fadeDuration * sampleRate);
        var padSamples = (int)(padDuration * sampleRate);
        var processed = (float[])audio.Clone();
        if (fadeSamples > 0)
        {
            var k = Math.Min(fadeSamples, processed.Length / 2);
            for (var i = 0; i < k; i++)
            {
                var ramp = k == 1 ? 0f : i / (float)(k - 1);
                processed[i] *= ramp;
                processed[processed.Length - k + i] *= k == 1 ? 1f : 1f - ramp;
            }
        }

        if (padSamples <= 0)
            return processed;
        var padded = new float[processed.Length + 2 * padSamples];
        Array.Copy(processed, 0, padded, padSamples, processed.Length);
        return padded;
    }

    /// <summary>
    /// Joins chunks with a fade-out, a silence gap, and a fade-in.
    /// </summary>
    public static float[] CrossFadeChunks(IReadOnlyList<float[]> chunks, int sampleRate, double silenceDuration = 0.3)
    {
        if (chunks.Count == 1)
            return chunks[0];

        var fade = (int)(silenceDuration * sampleRate) / 3;
        var merged = (float[])chunks[0].Clone();
        foreach (var chunk in chunks.Skip(1))
        {
            var fadeOut = Math.Min(fade, merged.Length);
            for (var i = 0; i < fadeOut; i++)
                merged[merged.Length - fadeOut + i] *= fadeOut == 1 ? 1f : 1f - i / (float)(fadeOut - 1);

            var fadedIn = (float[])chunk.Clone();
            var fadeIn = Math.Min(fade, fadedIn.Length);
            for (var i = 0; i < fadeIn; i++)
                fadedIn[i] *= fadeIn == 1 ? 0f : i / (float)(fadeIn - 1);

            var next = new float[merged.Length + fade + fadedIn.Length];
            Array.Copy(merged, next, merged.Length);
            Array.Copy(fadedIn, 0, next, merged.Length + fade, fadedIn.Length);
            merged = next;
        }
        return merged;
    }

    private static short[] ToPcm(float[] audio)
    {
        var pcm = new short[audio.Length];
        for (var i = 0; i < audio.Length; i++)
            pcm[i] = (short)Math.Clamp(audio[i] * 32768f, -32768f, 32767f);
        return pcm;
    }

    private static float[] FromPcm(short[] pcm)
    {
        var audio = new float[pcm.Length];
        for (var i = 0; i < pcm.Length; i++)
            audio[i] = pcm[i] / 32768f;
        return audio;
    }

    private static int LengthMs(short[] wave, int sampleRate) =>
        (int)Math.Round(1000 * (wave.Length / (double)sampleRate), MidpointRounding.ToEven);

    private static int FrameAt(int milliseconds, int sampleRate) => (int)(milliseconds * (sampleRate / 1000.0));

    private static int FloorDivideByTwo(int value) => (int)Math.Floor(value / 2.0);

    private static short[] Slice(short[] wave, int sampleRate, int startMs, int endMs)
    {
        var start = Math.Min(FrameAt(startMs, sampleRate), wave.Length);
        var end = FrameAt(endMs, sampleRate);
        if (end <= start)
            return [];

        // pydub pads a slice that rounds past the end of the audio with silence.
        var slice = new short[end - start];
        Array.Copy(wave, start, slice, 0, Math.Min(end, wave.Length) - start);
        return slice;
    }

    private static long[] SquaredPrefix(short[] wave)
    {
        var prefix = new long[wave.Length + 1];
        for (var i = 0; i < wave.Length; i++)
            prefix[i + 1] = prefix[i] + wave[i] * (long)wave[i];
        return prefix;
    }

    private static int WindowRms(long[] prefix, int sampleRate, int startMs, int endMs)
    {
        var start = Math.Min(FrameAt(startMs, sampleRate), prefix.Length - 1);
        var end = FrameAt(endMs, sampleRate);
        var count = end - start;
        if (count <= 0)
            return 0;
        var energy = prefix[Math.Min(end, prefix.Length - 1)] - prefix[start];
        return (int)Math.Sqrt(energy / (double)count);
    }

    private static List<(int Start, int End)> DetectSilence(short[] wave, int sampleRate, int minLength, double thresholdDb)
    {
        var length = LengthMs(wave, sampleRate);
        var ranges = new List<(int Start, int End)>();
        if (length < minLength)
            return ranges;

        var threshold = Math.Pow(10, thresholdDb / 20) * MaxAmplitude;
        var prefix = SquaredPrefix(wave);
        var lastStart = length - minLength;
        var starts = new List<int>();
        for (var i = 0; i <= lastStart; i += SeekStepMs)
        {
            if (WindowRms(prefix, sampleRate, i, i + minLength) <= threshold)
                starts.Add(i);
        }

        if (lastStart % SeekStepMs != 0 && WindowRms(prefix, sampleRate, lastStart, lastStart + minLength) <= threshold)
            starts.Add(lastStart);
        if (starts.Count == 0)
            return ranges;

        var previous = starts[0];
        var rangeStart = previous;
        foreach (var start in starts.Skip(1))
        {
            var continuous = start == previous + SeekStepMs;
            var hasGap = start > previous + minLength;
            if (!continuous && hasGap)
            {
                ranges.Add((rangeStart, previous + minLength));
                rangeStart = start;
            }
            previous = start;
        }
        ranges.Add((rangeStart, previous + minLength));
        return ranges;
    }

    private static List<(int Start, int End)> DetectNonsilent(short[] wave, int sampleRate, int minLength, double thresholdDb)
    {
        var silent = DetectSilence(wave, sampleRate, minLength, thresholdDb);
        var length = LengthMs(wave, sampleRate);
        if (silent.Count == 0)
            return [(0, length)];
        if (silent[0].Start == 0 && silent[0].End == length)
            return [];

        var nonsilent = new List<(int Start, int End)>();
        var previousEnd = 0;
        foreach (var (start, end) in silent)
        {
            nonsilent.Add((previousEnd, start));
            previousEnd = end;
        }

        if (silent[^1].End != length)
            nonsilent.Add((previousEnd, length));
        if (nonsilent[0] == (0, 0))
            nonsilent.RemoveAt(0);
        return nonsilent;
    }

    private static int DetectLeadingSilence(short[] wave, int sampleRate, double thresholdDb)
    {
        var length = LengthMs(wave, sampleRate);
        var prefix = SquaredPrefix(wave);
        var trim = 0;
        while (trim < length)
        {
            var rms = WindowRms(prefix, sampleRate, trim, Math.Min(trim + EdgeChunkMs, length));
            var db = rms == 0 ? double.NegativeInfinity : 20 * Math.Log10(rms / MaxAmplitude);
            if (db >= thresholdDb)
                break;
            trim += EdgeChunkMs;
        }
        return Math.Min(trim, length);
    }
}