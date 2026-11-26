using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models.Parakeet;

/// <summary>
/// CTC decoding for Parakeet: greedy and prefix beam search, frame alignment, token and word
/// timing, and confidence scores.
/// </summary>
internal static class ParakeetCtcDecoder
{
    /// <summary>
    /// Decoding strategy name for greedy (best path) decoding.
    /// </summary>
    public const string Greedy = "greedy";

    /// <summary>
    /// Decoding strategy name for CTC prefix beam search.
    /// </summary>
    public const string BeamSearch = "beam_search";

    /// <summary>
    /// Decodes the logits of one utterance.
    /// </summary>
    /// <param name="logits">Raw logits, <paramref name="frames"/> rows of <paramref name="vocabSize"/>.</param>
    /// <param name="frames">Number of valid output frames.</param>
    /// <param name="vocabSize">Vocabulary size, including the blank.</param>
    /// <param name="blankId">CTC blank id.</param>
    /// <param name="tokenizer">Tokenizer that maps ids to text.</param>
    /// <param name="options">Inference options.</param>
    /// <param name="frameDuration">Seconds of audio per output frame.</param>
    /// <param name="duration">Duration of the audio in seconds.</param>
    public static ParakeetTranscription Decode(
        ReadOnlySpan<float> logits,
        int frames,
        int vocabSize,
        int blankId,
        ParakeetCTCTokenizer tokenizer,
        ParakeetConfig.InferenceOptions options,
        double frameDuration,
        double duration)
    {
        var decoding = options.Decoding;
        if (ContainsNaN(logits))
            throw new Core.Exceptions.CodecException(
                "The model returned NaN logits.", "ParakeetCTC", Core.Operations.CodecOperation.Decoding);

        var logProbs = LogSoftmax(logits, frames, vocabSize);

        int[] bestTokens;
        int[] alignment;
        List<TranscriptionHypothesis> alternatives;

        switch (decoding.Strategy)
        {
            case Greedy:
                alignment = GreedyPath(logProbs, frames, vocabSize);
                bestTokens = Collapse(alignment, blankId);
                alternatives = [new TranscriptionHypothesis(tokenizer.Decode(bestTokens), PathLogProbability(logProbs, alignment, vocabSize))];
                break;

            case BeamSearch:
                var hypotheses = PrefixBeamSearch(logProbs, frames, vocabSize, blankId, decoding.BeamWidth, decoding.LengthPenalty);
                bestTokens = hypotheses[0].Tokens;
                alignment = ForcedAlignment(logProbs, frames, vocabSize, blankId, bestTokens);
                alternatives = [.. hypotheses
                    .Take(Math.Max(1, decoding.MaxAlternatives))
                    .Select(h => new TranscriptionHypothesis(tokenizer.Decode(h.Tokens), h.Score))];
                break;

            default:
                throw new ArgumentException(
                    $"Unsupported decoding strategy '{decoding.Strategy}'. Use '{Greedy}' or '{BeamSearch}'.");
        }

        var computeConfidence = options.ReturnConfidenceScores || decoding.ConfidenceThreshold > 0f;
        var tokens = BuildTokens(alignment, blankId, logProbs, vocabSize, tokenizer, frameDuration, computeConfidence);

        if (decoding.ConfidenceThreshold > 0f)
            tokens = DropLowConfidenceWords(tokens, decoding.ConfidenceThreshold);

        var keptIds = tokens.Select(t => t.TokenId).ToArray();
        var text = tokenizer.Decode(keptIds);
        if (alternatives.Count > 0)
            alternatives[0] = alternatives[0] with { Text = text };

        return new ParakeetTranscription
        {
            Text = text,
            Duration = duration,
            Confidence = options.ReturnConfidenceScores
                ? tokens.Count == 0 ? 0f : tokens.Average(t => t.Confidence!.Value)
                : null,
            Tokens = options.ReturnTimestamps ? StripConfidence(tokens, options.ReturnConfidenceScores) : null,
            Words = options.ReturnTimestamps ? BuildWords(tokens, options.ReturnConfidenceScores) : null,
            Alignment = decoding.PreserveAlignments ? alignment : null,
            FrameDuration = frameDuration,
            Alternatives = alternatives
        };
    }

    /// <summary>
    /// Joins the results of consecutive audio windows, shifting their times by each window's start.
    /// </summary>
    public static ParakeetTranscription Merge(IReadOnlyList<ParakeetTranscription> parts, IReadOnlyList<double> offsets)
    {
        if (parts.Count == 1)
            return parts[0];

        var text = string.Join(" ", parts.Select(p => p.Text).Where(t => t.Length > 0));
        var duration = parts.Sum(p => p.Duration);

        List<TranscribedWord>? words = parts[0].Words is null ? null : [];
        List<TranscribedToken>? tokens = parts[0].Tokens is null ? null : [];
        List<int>? alignment = parts[0].Alignment is null ? null : [];
        var confidences = new List<(float Confidence, int Weight)>();

        for (int i = 0; i < parts.Count; i++)
        {
            var part = parts[i];
            var offset = offsets[i];
            words?.AddRange(part.Words!.Select(w => w with { Start = w.Start + offset, End = w.End + offset }));
            tokens?.AddRange(part.Tokens!.Select(t => t with { Start = t.Start + offset, End = t.End + offset }));
            alignment?.AddRange(part.Alignment!);
            if (part.Confidence is { } c)
                confidences.Add((c, Math.Max(1, part.Text.Length)));
        }

        float? confidence = confidences.Count == 0
            ? null
            : (float)(confidences.Sum(c => (double)c.Confidence * c.Weight) / confidences.Sum(c => c.Weight));

        return new ParakeetTranscription
        {
            Text = text,
            Duration = duration,
            Confidence = confidence,
            Words = words,
            Tokens = tokens,
            Alignment = alignment,
            FrameDuration = parts[0].FrameDuration,
            Alternatives = [new TranscriptionHypothesis(text, parts.Sum(p => p.Alternatives.Count > 0 ? p.Alternatives[0].LogProbability : 0))]
        };
    }

    internal static float[] LogSoftmax(ReadOnlySpan<float> logits, int frames, int vocabSize)
    {
        var result = new float[frames * vocabSize];
        for (int t = 0; t < frames; t++)
        {
            var row = logits.Slice(t * vocabSize, vocabSize);
            float max = float.NegativeInfinity;
            foreach (var v in row)
                if (v > max) max = v;

            double sum = 0;
            foreach (var v in row)
                sum += Math.Exp(v - max);

            var logSum = (float)(max + Math.Log(sum));
            var dest = result.AsSpan(t * vocabSize, vocabSize);
            for (int v = 0; v < vocabSize; v++)
                dest[v] = row[v] - logSum;
        }
        return result;
    }

    internal static int[] GreedyPath(float[] logProbs, int frames, int vocabSize)
    {
        var path = new int[frames];
        for (int t = 0; t < frames; t++)
        {
            var row = logProbs.AsSpan(t * vocabSize, vocabSize);
            int best = 0;
            for (int v = 1; v < vocabSize; v++)
                if (row[v] > row[best]) best = v;
            path[t] = best;
        }
        return path;
    }

    internal static int[] Collapse(ReadOnlySpan<int> path, int blankId)
    {
        var tokens = new List<int>(path.Length);
        int previous = -1;
        foreach (var token in path)
        {
            if (token != previous && token != blankId)
                tokens.Add(token);
            previous = token;
        }
        return [.. tokens];
    }

    private static double PathLogProbability(float[] logProbs, int[] path, int vocabSize)
    {
        double sum = 0;
        for (int t = 0; t < path.Length; t++)
            sum += logProbs[t * vocabSize + path[t]];
        return sum;
    }

    internal sealed record Hypothesis(int[] Tokens, double Score);

    private sealed class Beam(int[] tokens)
    {
        public int[] Tokens { get; } = tokens;
        public double Blank { get; set; } = double.NegativeInfinity;
        public double NonBlank { get; set; } = double.NegativeInfinity;
        public double Total => LogAdd(Blank, NonBlank);
        public int Last => Tokens.Length == 0 ? -1 : Tokens[^1];
    }

    /// <summary>
    /// CTC prefix beam search without a language model. Hypotheses are returned best first.
    /// </summary>
    /// <param name="logProbs">Log probabilities, [frames, vocabSize] row-major.</param>
    /// <param name="frames">Number of frames to search.</param>
    /// <param name="vocabSize">Vocabulary size, including the blank.</param>
    /// <param name="blankId">Index of the CTC blank token.</param>
    /// <param name="beamWidth">Number of prefixes kept after each frame.</param>
    /// <param name="lengthPenalty">
    /// Exponent of the length normalization of the final scores: each score is divided by <c>max(1,
    /// tokens)^lengthPenalty</c>. Zero ranks by raw CTC log probability.
    /// </param>
    internal static List<Hypothesis> PrefixBeamSearch(
        float[] logProbs, int frames, int vocabSize, int blankId, int beamWidth, float lengthPenalty)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(beamWidth);

        var candidatesPerFrame = Math.Min(vocabSize - 1, Math.Max(2 * beamWidth, 8));
        var beams = new Dictionary<string, Beam>(StringComparer.Ordinal) { [""] = new Beam([]) { Blank = 0 } };
        var candidates = new int[candidatesPerFrame];

        for (int t = 0; t < frames; t++)
        {
            var row = logProbs.AsSpan(t * vocabSize, vocabSize);
            var count = TopTokens(row, blankId, candidates);
            var next = new Dictionary<string, Beam>(StringComparer.Ordinal);

            foreach (var (key, beam) in beams)
            {
                var total = beam.Total;

                // The prefix stays the same: a blank, or a repeat of the last token without a blank between.
                var same = GetOrAdd(next, key, beam.Tokens);
                same.Blank = LogAdd(same.Blank, total + row[blankId]);
                if (beam.Last >= 0)
                    same.NonBlank = LogAdd(same.NonBlank, beam.NonBlank + row[beam.Last]);

                for (int i = 0; i < count; i++)
                {
                    var token = candidates[i];
                    var p = row[token];
                    var extendedKey = key.Length == 0 ? token.ToString(System.Globalization.CultureInfo.InvariantCulture)
                        : string.Concat(key, ",", token.ToString(System.Globalization.CultureInfo.InvariantCulture));
                    var extended = GetOrAdd(next, extendedKey, [.. beam.Tokens, token]);

                    // A repeated token is a new emission only after a blank.
                    extended.NonBlank = LogAdd(extended.NonBlank, (token == beam.Last ? beam.Blank : total) + p);
                }
            }

            beams = next.OrderByDescending(b => b.Value.Total)
                .Take(beamWidth)
                .ToDictionary(b => b.Key, b => b.Value, StringComparer.Ordinal);
        }

        return [.. beams.Values
            .Select(b => new Hypothesis(b.Tokens, lengthPenalty == 0f
                ? b.Total
                : b.Total / Math.Pow(Math.Max(1, b.Tokens.Length), lengthPenalty)))
            .OrderByDescending(h => h.Score)];
    }

    private static Beam GetOrAdd(Dictionary<string, Beam> beams, string key, int[] tokens)
    {
        if (!beams.TryGetValue(key, out var beam))
        {
            beam = new Beam(tokens);
            beams[key] = beam;
        }
        return beam;
    }

    private static int TopTokens(ReadOnlySpan<float> row, int blankId, int[] destination)
    {
        int count = 0;
        for (int v = 0; v < row.Length; v++)
        {
            if (v == blankId)
                continue;

            if (count < destination.Length)
            {
                destination[count++] = v;
                continue;
            }

            // Replace the weakest kept candidate when this token is stronger.
            int weakest = 0;
            for (int i = 1; i < count; i++)
                if (row[destination[i]] < row[destination[weakest]]) weakest = i;
            if (row[v] > row[destination[weakest]])
                destination[weakest] = v;
        }
        return count;
    }

    /// <summary>
    /// Viterbi alignment of a token sequence to the frames: returns the best frame-level path, with
    /// blanks, that collapses to <paramref name="tokens"/>.
    /// </summary>
    internal static int[] ForcedAlignment(float[] logProbs, int frames, int vocabSize, int blankId, int[] tokens)
    {
        var states = 2 * tokens.Length + 1;
        int Label(int s) => (s & 1) == 0 ? blankId : tokens[s >> 1];

        var score = new double[states];
        var nextScore = new double[states];
        var back = new int[frames, states];
        Array.Fill(score, double.NegativeInfinity);
        score[0] = logProbs[blankId];
        if (states > 1)
            score[1] = logProbs[Label(1)];

        for (int t = 1; t < frames; t++)
        {
            var row = t * vocabSize;
            for (int s = 0; s < states; s++)
            {
                double best = score[s];
                int from = s;
                if (s >= 1 && score[s - 1] > best) { best = score[s - 1]; from = s - 1; }
                if (s >= 2 && (s & 1) == 1 && Label(s) != Label(s - 2) && score[s - 2] > best) { best = score[s - 2]; from = s - 2; }
                nextScore[s] = best + logProbs[row + Label(s)];
                back[t, s] = from;
            }
            (score, nextScore) = (nextScore, score);
        }

        int state = states == 1 || score[states - 1] >= score[states - 2] ? states - 1 : states - 2;
        if (double.IsNegativeInfinity(score[state]))
        {
            // More tokens than frames cannot be aligned; fall back to the greedy path.
            return GreedyPath(logProbs, frames, vocabSize);
        }

        var path = new int[frames];
        for (int t = frames - 1; t >= 0; t--)
        {
            path[t] = Label(state);
            if (t > 0)
                state = back[t, state];
        }
        return path;
    }

    private static List<TranscribedToken> BuildTokens(
        int[] alignment,
        int blankId,
        float[] logProbs,
        int vocabSize,
        ParakeetCTCTokenizer tokenizer,
        double frameDuration,
        bool computeConfidence)
    {
        var tokens = new List<TranscribedToken>();
        int t = 0;
        while (t < alignment.Length)
        {
            var id = alignment[t];
            int start = t;
            double probabilitySum = 0;
            while (t < alignment.Length && alignment[t] == id)
            {
                probabilitySum += Math.Exp(logProbs[t * vocabSize + id]);
                t++;
            }

            if (id == blankId)
                continue;

            var piece = tokenizer.GetTokenString(id) ?? string.Empty;
            var startsWord = piece.StartsWith(ParakeetCTCTokenizer.SpacePrefix, StringComparison.Ordinal) || tokens.Count == 0;
            tokens.Add(new TranscribedToken(
                id,
                piece.Replace(ParakeetCTCTokenizer.SpacePrefix, string.Empty, StringComparison.Ordinal),
                startsWord,
                start * frameDuration,
                t * frameDuration,
                computeConfidence ? (float)(probabilitySum / (t - start)) : null));
        }
        return tokens;
    }

    private static List<TranscribedToken> DropLowConfidenceWords(List<TranscribedToken> tokens, float threshold)
    {
        var kept = new List<TranscribedToken>(tokens.Count);
        foreach (var word in GroupWords(tokens))
        {
            if (word.Average(t => t.Confidence!.Value) >= threshold)
                kept.AddRange(word);
        }
        return kept;
    }

    private static IReadOnlyList<TranscribedToken> StripConfidence(List<TranscribedToken> tokens, bool keepConfidence) =>
        keepConfidence ? tokens : [.. tokens.Select(t => t with { Confidence = null })];

    private static List<TranscribedWord> BuildWords(List<TranscribedToken> tokens, bool includeConfidence) =>
        [.. GroupWords(tokens).Select(word => new TranscribedWord(
            string.Concat(word.Select(t => t.Text)),
            word[0].Start,
            word[^1].End,
            includeConfidence ? word.Average(t => t.Confidence!.Value) : null))];

    private static IEnumerable<List<TranscribedToken>> GroupWords(List<TranscribedToken> tokens)
    {
        List<TranscribedToken>? word = null;
        foreach (var token in tokens)
        {
            if (token.StartsWord && word is { Count: > 0 })
            {
                yield return word;
                word = null;
            }
            (word ??= []).Add(token);
        }
        if (word is { Count: > 0 })
            yield return word;
    }

    private static bool ContainsNaN(ReadOnlySpan<float> values)
    {
        foreach (var v in values)
            if (float.IsNaN(v)) return true;
        return false;
    }

    private static double LogAdd(double a, double b)
    {
        if (double.IsNegativeInfinity(a)) return b;
        if (double.IsNegativeInfinity(b)) return a;
        return a > b ? a + double.LogP1(Math.Exp(b - a)) : b + double.LogP1(Math.Exp(a - b));
    }
}