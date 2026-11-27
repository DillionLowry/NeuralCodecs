using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Maps per-call options onto GenAI search options, so every GenAI model applies them the same way.
/// </summary>
internal static class GenAiSearchOptions
{
    /// <summary>
    /// Applies temperature, top-k, top-p, repetition penalty, <c>do_sample</c> and the seed.
    /// </summary>
    public static void ApplySampling(GeneratorParams generatorParams, SamplingOptions options)
    {
        generatorParams.SetSearchOption("do_sample", options.DoSample);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

        if (options.Seed is int seed)
            generatorParams.SetSearchOption("random_seed", seed);
    }

    /// <summary>
    /// Applies the length and beam search settings.
    /// </summary>
    /// <remarks>
    /// GenAI counts prompt tokens in both <c>max_length</c> and <c>min_length</c>. A null
    /// <paramref name="pastPresentShareBuffer"/> keeps the export's genai_config.json value.
    /// </remarks>
    public static void ApplyLengthAndBeams(
        GeneratorParams generatorParams,
        int maxLength,
        int minLength,
        bool earlyStopping,
        float lengthPenalty,
        int numBeams,
        int numReturnSequences,
        bool? pastPresentShareBuffer)
    {
        generatorParams.SetSearchOption("max_length", maxLength);
        generatorParams.SetSearchOption("min_length", minLength);
        generatorParams.SetSearchOption("early_stopping", earlyStopping);
        generatorParams.SetSearchOption("length_penalty", lengthPenalty);
        generatorParams.SetSearchOption("num_beams", numBeams);
        generatorParams.SetSearchOption("num_return_sequences", numReturnSequences);

        if (pastPresentShareBuffer is bool share)
            generatorParams.SetSearchOption("past_present_share_buffer", share);
    }
}
