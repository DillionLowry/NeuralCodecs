namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Utility class for building prompt templates with Qwen3 TTS format markers.
    /// </summary>
    internal static class PromptBuilder
    {
        /// <summary>
        /// Formats text as an assistant response for model input.
        /// </summary>
        /// <param name="text">The text to format.</param>
        /// <returns>Formatted text with assistant markers.</returns>
        public static string BuildAssistantText(string text)
        {
            return $"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n";
        }

        /// <summary>
        /// Formats reference text for voice cloning.
        /// </summary>
        /// <param name="text">The reference text transcript.</param>
        /// <returns>Formatted reference text with assistant markers.</returns>
        public static string BuildRefText(string text)
        {
            return $"<|im_start|>assistant\n{text}<|im_end|>\n";
        }

        /// <summary>
        /// Formats text as a user instruction.
        /// </summary>
        /// <param name="text">The instruction text.</param>
        /// <returns>Formatted text with user markers.</returns>
        public static string BuildInstructText(string text)
        {
            return $"<|im_start|>user\n{text}<|im_end|>\n";
        }
    }
}