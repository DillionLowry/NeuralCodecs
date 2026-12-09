using NeuralCodecs.Onnx.Text;

namespace NeuralCodecs.Onnx.Models;

/// <summary>
/// Phonemizes text for NeuTTS with an in-process espeak-ng, matching the reference
/// <c>EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)</c> followed by
/// <c>" ".join(phones.split())</c>. Results are cached.
/// </summary>
internal class NeuTTSPhonemizer : IDisposable
{
    private readonly EspeakPhonemizer _espeak;
    private readonly Dictionary<string, string> _phonemizationCache;
    private readonly Lock _cacheLock = new();
    private readonly int _maxCacheSize;
    private bool _disposed = false;

    /// <summary>
    /// Creates the phonemizer and its result cache.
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