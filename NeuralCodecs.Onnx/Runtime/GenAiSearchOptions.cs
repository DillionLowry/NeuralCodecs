using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Applies option values to GenAI search parameters.
/// </summary>
internal static class GenAiSearchOptions
{
    /// <summary>Applies merged sampling options, where every value is set.</summary>
    public static void ApplySampling(GeneratorParams generatorParams, SamplingOptions options)
    {
        generatorParams.SetSearchOption("do_sample", OptionChecks.Required(options.DoSample, nameof(options.DoSample)));
        generatorParams.SetSearchOption("temperature", OptionChecks.Required(options.Temperature, nameof(options.Temperature)));
        generatorParams.SetSearchOption("top_k", OptionChecks.Required(options.TopK, nameof(options.TopK)));
        generatorParams.SetSearchOption("top_p", OptionChecks.Required(options.TopP, nameof(options.TopP)));
        generatorParams.SetSearchOption("repetition_penalty", OptionChecks.Required(options.RepetitionPenalty, nameof(options.RepetitionPenalty)));

        if (options.Seed is int seed)
            generatorParams.SetSearchOption("random_seed", seed);
    }

    /// <summary>
    /// Returns GenAI's <c>max_length</c>, which counts the prompt: the prompt plus
    /// <paramref name="maxNewTokens"/>, capped at <paramref name="contextLimit"/>.
    /// </summary>
    /// <exception cref="ArgumentException">The prompt leaves no room within <paramref name="contextLimit"/>.</exception>
    public static int MaxLength(int promptLength, int maxNewTokens, int? contextLimit)
    {
        OptionChecks.Positive(maxNewTokens, "MaxNewTokens");
        var maxLength = (int)Math.Min((long)promptLength + maxNewTokens, contextLimit ?? int.MaxValue);
        if (promptLength >= maxLength)
            throw new ArgumentException(
                $"The prompt has {promptLength} tokens, which fills the model's {contextLimit}-token context. Use a shorter prompt.",
                "options");
        return maxLength;
    }

    /// <summary>
    /// Sets <c>max_length</c> and <c>min_length</c> from token counts after the prompt, and the
    /// beam settings. Null <paramref name="beams"/> runs greedy or sampled search.
    /// </summary>
    public static void ApplyLengthAndBeams(
        GeneratorParams generatorParams,
        int promptLength,
        int maxNewTokens,
        int minNewTokens,
        int? contextLimit,
        BeamSearchOptions? beams,
        bool? pastPresentShareBuffer)
    {
        var maxLength = MaxLength(promptLength, maxNewTokens, contextLimit);
        OptionChecks.NonNegative(minNewTokens, "MinNewTokens");

        generatorParams.SetSearchOption("max_length", maxLength);
        generatorParams.SetSearchOption("min_length", minNewTokens == 0 ? 0 : Math.Min(maxLength, promptLength + minNewTokens));
        generatorParams.SetSearchOption("num_beams", beams?.NumBeams ?? 1);
        generatorParams.SetSearchOption("num_return_sequences", beams?.NumReturnSequences ?? 1);
        if (beams is not null)
        {
            generatorParams.SetSearchOption("early_stopping", beams.EarlyStopping);
            generatorParams.SetSearchOption("length_penalty", beams.LengthPenalty);
        }

        if (pastPresentShareBuffer is bool share)
            generatorParams.SetSearchOption("past_present_share_buffer", share);
    }
}
