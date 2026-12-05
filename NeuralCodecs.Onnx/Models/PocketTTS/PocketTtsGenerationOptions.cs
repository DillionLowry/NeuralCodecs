using NeuralCodecs.Onnx.Config;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Per-call PocketTTS settings. A null value uses the model default, shown in
/// <see cref="PocketTts.DefaultOptions"/>.
/// </summary>
public sealed record PocketTtsGenerationOptions
{
    /// <summary>
    /// Voice: a predefined voice name, a .safetensors voice state, or a WAV reference clip. It is
    /// prepared for the call and released after it. Ignored when <see cref="PreparedVoice"/> is
    /// set. Default: <see cref="PocketTts.DefaultVoice"/>.
    /// </summary>
    public string? Voice { get; init; }

    /// <summary>
    /// A voice prepared with <see cref="PocketTts.CreateVoice(string)"/>, reused across calls
    /// without re-encoding. The caller owns it and must dispose it. Default: null.
    /// </summary>
    public PocketTtsVoice? PreparedVoice { get; init; }

    /// <summary>Latent noise temperature. Zero produces deterministic output. Default: 0.7.</summary>
    public float? Temperature { get; init; }

    /// <summary>Number of flow integration steps per frame. Default: 1.</summary>
    public int? LsdSteps { get; init; }

    /// <summary>Seeds latent noise. Default: null, which uses a shared random source.</summary>
    public int? Seed { get; init; }

    /// <summary>
    /// Frame limit per text chunk. Default: null, which estimates the limit from the text length.
    /// The voice, a chunk's text tokens and its frames share the model's cache (1000 positions in
    /// the published bundles), so a limit that does not fit beside the voice and the text is
    /// rejected. An estimate is shortened to what fits.
    /// </summary>
    public int? MaxFrames { get; init; }

    /// <summary>
    /// Frames generated after end of speech. Default: null, which uses the bundle or text-length
    /// default.
    /// </summary>
    public int? FramesAfterEos { get; init; }

    /// <summary>
    /// Frames decoded for the first chunk of <see cref="PocketTts.GenerateStreamAsync"/>. Default: 2.
    /// </summary>
    public int? FirstChunkFrames { get; init; }

    /// <summary>
    /// Seconds of decoded audio that streaming keeps ahead of playback before it decodes larger
    /// chunks. Default: 0.2.
    /// </summary>
    public double? TargetBufferSeconds { get; init; }

    /// <summary>Most frames decoded per streaming chunk. Default: 15.</summary>
    public int? MaxChunkFrames { get; init; }

    /// <summary>The defaults of every PocketTTS model.</summary>
    internal static PocketTtsGenerationOptions ModelDefaults { get; } = new()
    {
        Temperature = 0.7f,
        LsdSteps = 1,
        FirstChunkFrames = 2,
        TargetBufferSeconds = 0.2,
        MaxChunkFrames = 15
    };

    /// <summary>Returns these options with each unset value taken from <paramref name="defaults"/>.</summary>
    internal PocketTtsGenerationOptions WithDefaults(PocketTtsGenerationOptions defaults) => new()
    {
        Voice = Voice ?? defaults.Voice,
        PreparedVoice = PreparedVoice ?? defaults.PreparedVoice,
        Temperature = Temperature ?? defaults.Temperature,
        LsdSteps = LsdSteps ?? defaults.LsdSteps,
        Seed = Seed ?? defaults.Seed,
        MaxFrames = MaxFrames ?? defaults.MaxFrames,
        FramesAfterEos = FramesAfterEos ?? defaults.FramesAfterEos,
        FirstChunkFrames = FirstChunkFrames ?? defaults.FirstChunkFrames,
        TargetBufferSeconds = TargetBufferSeconds ?? defaults.TargetBufferSeconds,
        MaxChunkFrames = MaxChunkFrames ?? defaults.MaxChunkFrames
    };

    /// <summary>Checks the values that are set.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A value is out of range.</exception>
    /// <exception cref="ObjectDisposedException"><see cref="PreparedVoice"/> was disposed.</exception>
    public void Validate()
    {
        // Throws for a disposed voice when the call is made rather than during the generation.
        _ = PreparedVoice?.State;
        if (Temperature is { } temperature)
            OptionChecks.NonNegative(temperature, nameof(Temperature));
        if (LsdSteps is { } steps)
            OptionChecks.Positive(steps, nameof(LsdSteps));
        if (MaxFrames is { } maxFrames)
            OptionChecks.Positive(maxFrames, nameof(MaxFrames));
        if (FramesAfterEos is { } framesAfterEos)
            OptionChecks.NonNegative(framesAfterEos, nameof(FramesAfterEos));
        if (FirstChunkFrames is { } first)
            OptionChecks.Positive(first, nameof(FirstChunkFrames));
        if (TargetBufferSeconds is { } buffer)
            OptionChecks.NonNegative(buffer, nameof(TargetBufferSeconds));
        if (MaxChunkFrames is { } maxChunk)
            OptionChecks.Positive(maxChunk, nameof(MaxChunkFrames));
    }
}

/// <summary>
/// A prepared voice that can be reused across generations.
/// </summary>
public sealed class PocketTtsVoice : IDisposable
{
    private readonly PocketTtsState _state;
    private bool _disposed;

    internal PocketTtsVoice(PocketTtsState state) => _state = state;

    /// <summary>The model state that holds the voice conditioning.</summary>
    /// <exception cref="ObjectDisposedException">The voice was disposed.</exception>
    internal PocketTtsState State
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _state;
        }
    }

    /// <summary>
    /// Releases the voice state. Using the voice afterwards throws <see
    /// cref="ObjectDisposedException"/>.
    /// </summary>
    public void Dispose()
    {
        _disposed = true;
        _state.Dispose();
    }
}
