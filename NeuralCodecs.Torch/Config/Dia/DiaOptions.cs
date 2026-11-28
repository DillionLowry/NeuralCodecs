namespace NeuralCodecs.Torch.Config.Dia;

/// <summary>
/// Per-call generation settings for <see cref="Models.Dia"/>.
/// </summary>
public sealed class DiaOptions
{
    /// <summary>
    /// Gets or sets the most audio tokens to generate. Null uses the config's audio length.
    /// </summary>
    public int? MaxTokens { get; set; }

    /// <summary>
    /// Gets or sets the classifier-free guidance scale.
    /// </summary>
    public float CfgScale { get; set; } = 3.0f;

    /// <summary>
    /// Gets or sets the sampling temperature.
    /// </summary>
    public float Temperature { get; set; } = 1.2f;

    /// <summary>
    /// Gets or sets the cumulative probability threshold for nucleus sampling.
    /// </summary>
    public float TopP { get; set; } = 0.95f;

    /// <summary>
    /// Gets or sets how many top logits classifier-free guidance filtering keeps.
    /// </summary>
    public int CfgFilterTopK { get; set; } = 45;

    /// <summary>
    /// Gets or sets the path of an audio file that conditions the voice. Its transcript must be the
    /// start of the text. Null generates without a prompt.
    /// </summary>
    public string? AudioPromptPath { get; set; }

    /// <summary>
    /// Checks that the settings are in range.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    /// <exception cref="FileNotFoundException"><see cref="AudioPromptPath"/> does not exist.</exception>
    public void Validate()
    {
        if (MaxTokens is { } maxTokens)
            ArgumentOutOfRangeException.ThrowIfLessThan(maxTokens, 1, nameof(MaxTokens));
        ArgumentOutOfRangeException.ThrowIfNegative(CfgScale, nameof(CfgScale));
        if (!(Temperature > 0))
            throw new ArgumentOutOfRangeException(nameof(Temperature), Temperature, "Temperature must be positive.");
        if (!(TopP > 0 && TopP <= 1))
            throw new ArgumentOutOfRangeException(nameof(TopP), TopP, "TopP must be in (0, 1].");
        ArgumentOutOfRangeException.ThrowIfLessThan(CfgFilterTopK, 1, nameof(CfgFilterTopK));
        if (AudioPromptPath is not null && !File.Exists(AudioPromptPath))
            throw new FileNotFoundException($"Audio prompt not found: {AudioPromptPath}", AudioPromptPath);
    }
}
