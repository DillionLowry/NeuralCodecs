using NeuralCodecs.Onnx.Text;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Phonemizes text for NeuTTS with an in-process espeak-ng, matching the reference
/// <c>EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)</c> followed by
/// <c>" ".join(phones.split())</c>. Results are cached.
/// </summary>
public class NeuTTSPhonemizer : IDisposable
{
    private readonly EspeakPhonemizer _espeak;
    private readonly Dictionary<string, string> _phonemizationCache;
    private readonly object _cacheLock = new object();
    private readonly int _maxCacheSize;
    private bool _disposed = false;

    // Special token IDs (from added_tokens.json)
    public const int SPEECH_REPLACE_TOKEN_ID = 151668;

    public const int SPEECH_GENERATION_START_TOKEN_ID = 151669;
    public const int SPEECH_GENERATION_END_TOKEN_ID = 151670;
    public const int TEXT_REPLACE_TOKEN_ID = 151665;
    public const int TEXT_PROMPT_START_TOKEN_ID = 151666;
    public const int TEXT_PROMPT_END_TOKEN_ID = 151667;
    public const int SPEECH_TOKEN_START = 151671;  // <|speech_0|>
    public const int SPEECH_TOKEN_END = 217206;    // <|speech_65535|>

    /// <summary>
    /// Initializes the NeuTTS phonemizer.
    /// </summary>
    /// <param name="espeakConfig">
    /// espeak-ng library and data locations. Null searches the default install location (Program
    /// Files\eSpeak NG on Windows) and then the system library path.
    /// </param>
    /// <param name="maxCacheSize">Maximum number of phonemization results to cache (default: 1000)</param>
    /// <exception cref="DllNotFoundException">The espeak-ng library was not found.</exception>
    public NeuTTSPhonemizer(EspeakConfig? espeakConfig = null, int maxCacheSize = 1000)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxCacheSize);
        _espeak = new EspeakPhonemizer(espeakConfig);
        _maxCacheSize = maxCacheSize;
        _phonemizationCache = new Dictionary<string, string>(maxCacheSize);
    }

    /// <summary>
    /// Converts text to IPA phonemes, keeping the punctuation marks . , ! ? ; :
    /// </summary>
    /// <param name="text">Text to phonemize.</param>
    /// <param name="language">espeak-ng voice name.</param>
    /// <returns>Phonemes separated by single spaces.</returns>
    public string Phonemize(string text, string language = "en-us")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(text);
        string cacheKey = $"{language}:{text}";
        lock (_cacheLock)
        {
            if (_phonemizationCache.TryGetValue(cacheKey, out string? cachedResult))
                return cachedResult;
        }

        // Python: phones = phones[0].split(); phones = " ".join(phones)
        var phones = _espeak.Phonemize(text, language);
        var result = string.Join(' ', phones.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));

        lock (_cacheLock)
        {
            if (_maxCacheSize > 0)
            {
                if (_phonemizationCache.Count >= _maxCacheSize)
                {
                    // Simple eviction: clear 25% of cache when full
                    var keysToRemove = _phonemizationCache.Keys.Take(Math.Max(1, _maxCacheSize / 4)).ToList();
                    foreach (var key in keysToRemove)
                        _phonemizationCache.Remove(key);
                }
                _phonemizationCache[cacheKey] = result;
            }
        }

        return result;
    }

    /// <summary>
    /// Validates that espeak-ng is loaded and can phonemize English text.
    /// </summary>
    public bool ValidateEspeakInstallation()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        try
        {
            return _espeak.Phonemize("test", "en-us").Length > 0;
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException)
        {
            return false;
        }
    }

    /// <summary>
    /// Gets the special token ID for a given token name.
    /// </summary>
    public static int GetSpecialTokenId(string tokenName)
    {
        return tokenName switch
        {
            "<|SPEECH_REPLACE|>" => SPEECH_REPLACE_TOKEN_ID,
            "<|SPEECH_GENERATION_START|>" => SPEECH_GENERATION_START_TOKEN_ID,
            "<|SPEECH_GENERATION_END|>" => SPEECH_GENERATION_END_TOKEN_ID,
            "<|TEXT_REPLACE|>" => TEXT_REPLACE_TOKEN_ID,
            "<|TEXT_PROMPT_START|>" => TEXT_PROMPT_START_TOKEN_ID,
            "<|TEXT_PROMPT_END|>" => TEXT_PROMPT_END_TOKEN_ID,
            _ => throw new ArgumentException($"Unknown special token: {tokenName}")
        };
    }

    /// <summary>
    /// Gets cache statistics.
    /// </summary>
    public (int currentSize, int maxSize) GetCacheStats()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_cacheLock)
        {
            return (_phonemizationCache.Count, _maxCacheSize);
        }
    }

    /// <summary>
    /// Pre-warms the cache by phonemizing common phrases.
    /// </summary>
    public void WarmCache(IEnumerable<string> phrases, string language = "en-us")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        foreach (var phrase in phrases)
            Phonemize(phrase, language);
    }

    /// <summary>
    /// Clears the phonemization cache.
    /// </summary>
    public void ClearCache()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        lock (_cacheLock)
        {
            _phonemizationCache.Clear();
        }
    }

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    protected virtual void Dispose(bool disposing)
    {
        if (!_disposed && disposing)
        {
            lock (_cacheLock)
            {
                _phonemizationCache.Clear();
            }
        }
        _disposed = true;
    }
}