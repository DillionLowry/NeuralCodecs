namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// A word of a reference recording and where it is spoken, used to create a speaker profile.
/// </summary>
/// <param name="Word">The word as written in the transcript, with any punctuation.</param>
/// <param name="Start">Start time in seconds.</param>
/// <param name="End">End time in seconds.</param>
public sealed record OuteTTSSpeakerWord(string Word, double Start, double End);
