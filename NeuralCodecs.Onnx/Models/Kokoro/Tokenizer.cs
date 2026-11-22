using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Models.Kokoro;

public sealed class Tokenizer
{
    private static readonly object InitLock = new();
    private static readonly object PhonemizeLock = new();
    private static bool _initialized;
    private static readonly Regex PunctuationSplit = new("([.,!?;:])", RegexOptions.Compiled);

    private readonly Dictionary<string, int> _vocab;

    public Tokenizer(EspeakConfig? espeakConfig, Dictionary<string, int> vocab)
    {
        _vocab = vocab;
        EnsureEspeakInitialized(espeakConfig);
    }

    private static void EnsureEspeakInitialized(EspeakConfig? espeakConfig)
    {
        lock (InitLock)
        {
            if (_initialized) return;

            var dataPath = EspeakNative.Load(espeakConfig);
            var result = EspeakNative.Initialize(EspeakNative.AudioOutputSynchronous, 0, dataPath, 0);
            if (result < 0)
                throw new InvalidOperationException(
                    "Failed to initialize espeak-ng. Ensure espeak-ng is installed and discoverable, " +
                    "or set EspeakConfig.LibPath/DataPath explicitly.");

            _initialized = true;
        }
    }

    public static string NormalizeText(string text) => text.Trim();

    public int[] Tokenize(string phonemes)
    {
        if (phonemes.Length > KokoroConfig.MaxPhonemeLength)
            throw new ArgumentException($"text is too long, must be less than {KokoroConfig.MaxPhonemeLength} phonemes");

        var tokens = new List<int>(phonemes.Length);
        foreach (var ch in phonemes)
            if (_vocab.TryGetValue(ch.ToString(), out var id))
                tokens.Add(id);
        return tokens.ToArray();
    }

    public string Phonemize(string text, string lang = "en-us", bool norm = true)
    {
        if (norm) text = NormalizeText(text);

        var sb = new StringBuilder();
        lock (PhonemizeLock)
        {
            if (EspeakNative.SetVoiceByName(lang) != 0)
                throw new ArgumentException($"espeak-ng does not support language '{lang}'.", nameof(lang));

            foreach (var raw in PunctuationSplit.Split(text))
            {
                var part = raw.Trim();
                if (part.Length == 0) continue;

                if (part.Length == 1 && ".,!?;:".Contains(part[0]))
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

        var filtered = new StringBuilder(sb.Length);
        foreach (var ch in sb.ToString())
            if (_vocab.ContainsKey(ch.ToString()))
                filtered.Append(ch);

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
            const int phonememode = (int)EspeakNative.PhonemeMode.Ipa;

            while (textPtr != IntPtr.Zero)
            {
                var resultPtr = EspeakNative.TextToPhonemes(ref textPtr, EspeakNative.TextModeUtf8, phonememode);
                if (resultPtr == IntPtr.Zero) break;

                var chunk = Marshal.PtrToStringUTF8(resultPtr);
                if (!string.IsNullOrEmpty(chunk))
                {
                    if (sb.Length > 0) sb.Append(' ');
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
