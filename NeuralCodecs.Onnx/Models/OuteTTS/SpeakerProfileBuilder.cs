using NeuralCodecs.Core;
using NeuralCodecs.Onnx.Audio;
using System.Diagnostics;

namespace NeuralCodecs.Onnx.Models.OuteTTS;

/// <summary>
/// A word of a reference recording and where it is spoken, used to create a speaker profile.
/// </summary>
/// <param name="Word">The word as written in the transcript, with any punctuation.</param>
/// <param name="Start">Start time in seconds.</param>
/// <param name="End">End time in seconds.</param>
public sealed record SpeakerWord(string Word, double Start, double End);

/// <summary>
/// Builds a speaker profile from reference audio and word timings, following
/// <c>AudioProcessor.create_speaker_from_dict</c> and <c>DacInterface.encode</c> of outetts 0.4.4.
/// </summary>
internal static class SpeakerProfileBuilder
{
    /// <summary>
    /// Sample rate of the DAC speech codec.
    /// </summary>
    public const int SampleRate = 24000;

    private const int FramesPerSecond = 75;

    // Frames added before the first word and after the last one.
    private const int EdgeFrames = 20;

    // 5 s windows, a whole number of 320-sample codec frames.
    private const int EncodeWindow = 5 * SampleRate;

    private const double MaxSeconds = 20;
    private const double RecommendedSeconds = 15;
    private const double TargetLufs = -18.0;
    private const double PeakLimitDb = -1.0;

    /// <param name="audio">Mono audio at <see cref="SampleRate"/>.</param>
    /// <param name="words">Words in the order they are spoken.</param>
    /// <param name="transcript">Transcript of the audio. Null joins the words with spaces.</param>
    /// <param name="encode">Encodes one window of audio with the DAC speech encoder.</param>
    /// <param name="cancellationToken">Checked between encoder windows and words.</param>
    public static SpeakerProfile Build(
        ReadOnlyMemory<float> audio,
        IReadOnlyList<SpeakerWord> words,
        string? transcript,
        Func<ReadOnlyMemory<float>, AudioCodes> encode,
        CancellationToken cancellationToken)
    {
        CheckInput(audio.Length, words);
        transcript = PromptFormatter.NormalizeText(transcript ?? string.Join(' ', words.Select(w => w.Word.Trim())));
        if (transcript.Length == 0)
            throw new ArgumentException("The transcript is empty.", nameof(transcript));

        var prepared = PrepareForEncoding(audio.Span);
        var c1 = new List<int>();
        var c2 = new List<int>();
        for (int start = 0; start < prepared.Length; start += EncodeWindow)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var codes = encode(prepared.AsMemory(start, Math.Min(EncodeWindow, prepared.Length - start)));
            if (codes.Codebooks != 2)
                throw new InvalidOperationException($"The DAC encoder returned {codes.Codebooks} codebooks. OuteTTS needs 2.");
            for (int frame = 0; frame < codes.Frames; frame++)
            {
                c1.Add(checked((int)codes[0, frame]));
                c2.Add(checked((int)codes[1, frame]));
            }
        }

        var profile = new SpeakerProfile
        {
            Text = transcript,
            // Features come from the audio as given, not the loudness-normalized copy.
            GlobalFeatures = AudioFeatureExtractor.ExtractFeatures(audio.Span, SampleRate)
        };

        int? next = null;
        for (int i = 0; i < words.Count; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var word = words[i];

            // Each word takes the frames from the end of the previous word to its own end.
            var start = next ?? Math.Max(0, (int)(word.Start * FramesPerSecond) - EdgeFrames);
            var end = i == words.Count - 1
                ? Math.Min(c1.Count, (int)(word.End * FramesPerSecond) + EdgeFrames)
                : (int)(word.End * FramesPerSecond);

            var first = Math.Min(start, c1.Count);
            var count = Math.Max(0, Math.Min(end, c1.Count) - first);

            var from = (int)Math.Min(word.Start * SampleRate, audio.Length);
            var to = (int)Math.Min(word.End * SampleRate, audio.Length);

            profile.Words.Add(new WordInfo
            {
                Word = word.Word.Trim(),
                Duration = Math.Round(count / (double)FramesPerSecond, 2),
                C1 = c1.GetRange(first, count),
                C2 = c2.GetRange(first, count),
                Features = AudioFeatureExtractor.ExtractFeatures(audio.Span[from..to], SampleRate)
            });
            next = end;
        }

        profile.Validate();
        return profile;
    }

    /// <summary>
    /// Checks the audio length and the word timings.
    /// </summary>
    internal static void CheckInput(int samples, IReadOnlyList<SpeakerWord> words)
    {
        if (samples == 0)
            throw new ArgumentException("The audio is empty.", "audio");

        var seconds = samples / (double)SampleRate;
        if (seconds > MaxSeconds)
            throw new ArgumentException(
                $"The audio is {seconds:F1} s long. Speaker audio must be at most {MaxSeconds} s.", "audio");
        if (seconds > RecommendedSeconds)
            Trace.TraceWarning($"Speaker audio is {seconds:F1} s long. Up to {RecommendedSeconds} s works best.");

        ArgumentNullException.ThrowIfNull(words);
        if (words.Count == 0)
            throw new ArgumentException("At least one word is needed.", nameof(words));

        double previousStart = 0;
        for (int i = 0; i < words.Count; i++)
        {
            var word = words[i];
            if (word is null || string.IsNullOrWhiteSpace(word.Word))
                throw new ArgumentException($"Word {i} has no text.", nameof(words));
            if (!double.IsFinite(word.Start) || !double.IsFinite(word.End) || word.Start < 0 || word.End < word.Start)
                throw new ArgumentException($"Word {i} has an invalid time range {word.Start} to {word.End}.", nameof(words));
            if (word.Start < previousStart)
                throw new ArgumentException($"Word {i} starts before word {i - 1}. Words must be in spoken order.", nameof(words));
            if (word.Start >= seconds)
                throw new ArgumentException($"Word {i} starts at {word.Start} s, after the {seconds:F2} s of audio.", nameof(words));
            previousStart = word.Start;
        }
    }

    /// <summary>
    /// Copies the audio normalized to -18 LUFS, then scales it to a -1 dBFS peak if it exceeds that.
    /// </summary>
    internal static float[] PrepareForEncoding(ReadOnlySpan<float> audio)
    {
        // Loudness needs one 400 ms block, so shorter audio is measured with zeros appended.
        var buffer = new float[Math.Max(audio.Length, (int)(0.4 * SampleRate))];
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
}
