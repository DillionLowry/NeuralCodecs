using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Text;

/// <summary>
/// Locations of the espeak-ng library and its data.
/// </summary>
public sealed class EspeakConfig
{
    /// <summary>
    /// Path to the espeak-ng shared library. Null searches the default install location
    /// (Program Files\eSpeak NG on Windows) and then the system library path.
    /// </summary>
    public string? LibPath { get; set; }

    /// <summary>
    /// Directory containing espeak-ng-data. Null uses the data next to the library, or espeak-ng's built-in default.
    /// </summary>
    public string? DataPath { get; set; }
}

/// <summary>
/// Converts text to IPA phonemes with an in-process espeak-ng, in the format of the Python
/// <c>phonemizer</c> package with <c>preserve_punctuation=True</c> and <c>with_stress=True</c>.
/// </summary>
/// <remarks>
/// espeak-ng is a process-wide singleton: it is initialized once, by the first phonemizer created,
/// and every call is serialized. The configuration of later phonemizers is ignored.
/// </remarks>
public sealed class EspeakPhonemizer
{
    private const string Punctuation = ".,!?;:";
    private static readonly Lock InitLock = new();
    private static readonly Lock PhonemizeLock = new();
    private static readonly Regex PunctuationSplit = new("([.,!?;:])", RegexOptions.Compiled);
    private static bool _initialized;

    private readonly IReadOnlyDictionary<string, int>? _vocabulary;

    /// <summary>
    /// Initializes espeak-ng if needed.
    /// </summary>
    /// <param name="config">Library and data locations, or null for the defaults.</param>
    /// <param name="vocabulary">Optional symbol vocabulary. When set, characters that are not keys of it are
    /// removed from the output.</param>
    /// <exception cref="DllNotFoundException">The espeak-ng library was not found.</exception>
    /// <exception cref="InvalidOperationException">espeak-ng could not be initialized.</exception>
    public EspeakPhonemizer(EspeakConfig? config = null, IReadOnlyDictionary<string, int>? vocabulary = null)
    {
        _vocabulary = vocabulary;
        EnsureInitialized(config);
    }

    private static void EnsureInitialized(EspeakConfig? config)
    {
        lock (InitLock)
        {
            if (_initialized)
                return;

            var dataPath = EspeakNative.Load(config);
            var result = EspeakNative.Initialize(EspeakNative.AudioOutputSynchronous, 0, dataPath, 0);
            if (result < 0)
            {
                throw new InvalidOperationException(
                    "Failed to initialize espeak-ng. Ensure espeak-ng is installed and discoverable, " +
                    "or set EspeakConfig.LibPath/DataPath explicitly.");
            }

            _initialized = true;
        }
    }

    /// <summary>
    /// Converts text to IPA phonemes. Words are separated by spaces, and the punctuation marks
    /// <c>. , ! ? ; :</c> are kept, attached to the preceding word.
    /// </summary>
    /// <param name="text">Text to phonemize.</param>
    /// <param name="language">espeak-ng voice name, such as en-us.</param>
    /// <param name="normalize">Whether to trim the text first.</param>
    /// <returns>The phonemes, filtered to the vocabulary when one was given.</returns>
    /// <exception cref="ArgumentException">espeak-ng does not support <paramref name="language"/>.</exception>
    public string Phonemize(string text, string language = "en-us", bool normalize = true)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (normalize)
            text = text.Trim();

        var sb = new StringBuilder();
        lock (PhonemizeLock)
        {
            if (EspeakNative.SetVoiceByName(language) != 0)
                throw new ArgumentException($"espeak-ng does not support language '{language}'.", nameof(language));

            foreach (var raw in PunctuationSplit.Split(text))
            {
                var part = raw.Trim();
                if (part.Length == 0)
                    continue;

                if (part.Length == 1 && Punctuation.Contains(part[0]))
                {
                    if (sb.Length > 0 && sb[^1] == ' ')
                        sb.Length--;
                    sb.Append(part[0]);
                    sb.Append(' ');
                    continue;
                }

                sb.Append(PhonemizeChunk(part));
                sb.Append(' ');
            }
        }

        if (_vocabulary is null)
            return sb.ToString().Trim();

        var filtered = new StringBuilder(sb.Length);
        foreach (var ch in sb.ToString())
        {
            if (_vocabulary.ContainsKey(ch.ToString()))
                filtered.Append(ch);
        }

        return filtered.ToString().Trim();
    }

    private static string PhonemizeChunk(string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text + "\0");
        var buffer = Marshal.AllocHGlobal(bytes.Length);
        try
        {
            Marshal.Copy(bytes, 0, buffer, bytes.Length);
            var textPtr = buffer;
            var sb = new StringBuilder();
            const int phonemeMode = (int)EspeakNative.PhonemeMode.Ipa;

            while (textPtr != IntPtr.Zero)
            {
                var resultPtr = EspeakNative.TextToPhonemes(ref textPtr, EspeakNative.TextModeUtf8, phonemeMode);
                if (resultPtr == IntPtr.Zero)
                    break;

                var chunk = Marshal.PtrToStringUTF8(resultPtr);
                if (!string.IsNullOrEmpty(chunk))
                {
                    if (sb.Length > 0)
                        sb.Append(' ');
                    sb.Append(chunk);
                }
            }

            return sb.ToString();
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
        }
    }
}
