namespace NeuralCodecs.Onnx.Modules.Qwen3TTS;

public static class PromptBuilder
{
    /// <summary>
    /// Builds the assistant prompt for synthesis target text.
    /// Format: &lt;|im_start|&gt;assistant\n{text}&lt;|im_end|&gt;\n&lt;|im_start|&gt;assistant\n
    /// </summary>
    public static string BuildAssistantText(string text)
    {
        return $"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n";
    }
    /// <summary>
    /// Builds the reference text prompt for voice cloning (ICL mode).
    /// Format: &lt;|im_start|&gt;assistant\n{text}&lt;|im_end|&gt;\n
    /// </summary>
    public static string BuildRefText(string text)
    {
        return $"<|im_start|>assistant\n{text}<|im_end|>\n";
    }
    /// <summary>
    /// Builds the instruction prompt for voice design mode.
    /// Format: &lt;|im_start|&gt;user\n{text}&lt;|im_end|&gt;\n
    /// </summary>
    public static string BuildInstructText(string text)
    {
        return $"<|im_start|>user\n{text}<|im_end|>\n";
    }
}