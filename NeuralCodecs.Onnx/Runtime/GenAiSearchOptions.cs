using Microsoft.ML.OnnxRuntimeGenAI;
using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// Maps per-call options onto GenAI search options, so every GenAI model applies them the same way.
/// </summary>
internal static class GenAiSearchOptions
{
    /// <summary>
    /// Validates the options (<see cref="SamplingOptions.Validate"/>), then applies temperature,
    /// top-k, top-p, repetition penalty, <c>do_sample</c> and the seed.
    /// </summary>
    public static void ApplySampling(GeneratorParams generatorParams, SamplingOptions options)
    {
        options.Validate();

        generatorParams.SetSearchOption("do_sample", options.DoSample);
        generatorParams.SetSearchOption("temperature", options.Temperature);
        generatorParams.SetSearchOption("top_k", options.TopK);
        generatorParams.SetSearchOption("top_p", options.TopP);
        generatorParams.SetSearchOption("repetition_penalty", options.RepetitionPenalty);

        if (options.Seed is int seed)
            generatorParams.SetSearchOption("random_seed", seed);
    }

    /// <summary>
    /// Checks the length settings against the prompt before a generator is created.
    /// </summary>
    /// <param name="maxLength">GenAI <c>max_length</c>: prompt plus generated tokens.</param>
    /// <param name="minLength">GenAI <c>min_length</c>: prompt plus generated tokens.</param>
    /// <param name="promptLength">Number of prompt tokens.</param>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="maxLength"/> is not positive, or <paramref name="minLength"/> is negative or
    /// above <paramref name="maxLength"/>.
    /// </exception>
    /// <exception cref="ArgumentException">The prompt leaves no room to generate.</exception>
    public static void ValidateLength(int maxLength, int minLength, int promptLength)
    {
        if (maxLength <= 0)
            throw new ArgumentOutOfRangeException("options", maxLength, "MaxLength must be positive.");
        if (minLength < 0 || minLength > maxLength)
            throw new ArgumentOutOfRangeException("options", minLength, $"MinLength must be between 0 and MaxLength ({maxLength}).");
        if (promptLength >= maxLength)
            throw new ArgumentException(
                $"The prompt has {promptLength} tokens, which leaves no room to generate within MaxLength {maxLength}. " +
                "MaxLength counts the prompt and the generated tokens. Use a shorter prompt or increase MaxLength.",
                "options");
    }

    /// <summary>
    /// Validates the length settings (see <see cref="ValidateLength"/>), then applies them and the
    /// beam search settings.
    /// </summary>
    /// <remarks>
    /// GenAI counts prompt tokens in both <c>max_length</c> and <c>min_length</c>. A null
    /// <paramref name="pastPresentShareBuffer"/> keeps the export's genai_config.json value.
    /// </remarks>
    public static void ApplyLengthAndBeams(
        GeneratorParams generatorParams,
        int promptLength,
        int maxLength,
        int minLength,
        bool earlyStopping,
        float lengthPenalty,
        int numBeams,
        int numReturnSequences,
        bool? pastPresentShareBuffer)
    {
        ValidateLength(maxLength, minLength, promptLength);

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
