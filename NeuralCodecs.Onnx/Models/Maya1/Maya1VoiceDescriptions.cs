namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Example voice descriptions for <see cref="Maya1GenerationOptions.Description"/>. Maya1 accepts
/// any short description of age, gender, accent and tone.
/// </summary>
public static class Maya1VoiceDescriptions
{
    /// <summary>"Young female voice with friendly tone", the default.</summary>
    public const string FriendlyFemale = "Young female voice with friendly tone";
    /// <summary>"Deep male voice with British accent".</summary>
    public const string BritishMale = "Deep male voice with British accent";
    /// <summary>"Calm female voice with neutral tone".</summary>
    public const string NeutralFemale = "Calm female voice with neutral tone";
    /// <summary>"Energetic male voice with American accent".</summary>
    public const string EnergeticMale = "Energetic male voice with American accent";
    /// <summary>"Soft female voice with warm timbre".</summary>
    public const string WarmFemale = "Soft female voice with warm timbre";
    /// <summary>"Professional male voice with clear pronunciation".</summary>
    public const string ProfessionalMale = "Professional male voice with clear pronunciation";

    /// <summary>Every example description.</summary>
    public static IReadOnlyList<string> All { get; } = Array.AsReadOnly<string>(
    [
        FriendlyFemale,
        BritishMale,
        NeutralFemale,
        EnergeticMale,
        WarmFemale,
        ProfessionalMale
    ]);
}
