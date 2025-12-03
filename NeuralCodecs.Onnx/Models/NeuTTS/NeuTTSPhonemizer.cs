using System.Diagnostics;
using System.Text;

namespace NeuralCodecs.Onnx.Models.NeuTTS
{
    /// <summary>
    /// Handles phonemization using espeak-ng for NeuTTS.
    /// This is a lightweight class that doesn't hold any ONNX resources.
    /// </summary>
    public class NeuTTSPhonemizer : IDisposable
    {
        private readonly string _espeakPath;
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
        /// <param name="espeakPath">Path to the espeak-ng executable (optional, defaults to system PATH)</param>
        /// <param name="maxCacheSize">Maximum number of phonemization results to cache (default: 1000)</param>
        public NeuTTSPhonemizer(string? espeakPath = null, int maxCacheSize = 1000)
        {
            _espeakPath = espeakPath ?? @"C:\Program Files\eSpeak NG\espeak-ng.exe";
            _maxCacheSize = maxCacheSize;
            _phonemizationCache = new Dictionary<string, string>(maxCacheSize);

            Console.WriteLine($"Phonemization caching enabled (max size: {maxCacheSize})");
        }

        public string Phonemize(string text, string language = "en-us")
        {
            // Check cache first (thread-safe)
            string cacheKey = $"{language}:{text}";
            lock (_cacheLock)
            {
                if (_phonemizationCache.TryGetValue(cacheKey, out string? cachedResult))
                {
                    return cachedResult;
                }
            }

            try
            {
                // Use espeak-ng with IPA output (matching Python phonemizer exactly)
                // --ipa: IPA output mode
                // -x: no translation (matches phonemizer behavior)
                // -q: quiet mode (no audio output)
                // -v: voice/language
                // NOTE: Removed --punct to avoid converting punctuation to words
                var processInfo = new ProcessStartInfo
                {
                    FileName = _espeakPath,
                    Arguments = $"--ipa -x -q -v {language}",
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    StandardInputEncoding = Encoding.UTF8,
                    StandardOutputEncoding = Encoding.UTF8
                };

                // Set environment to ensure UTF-8 encoding
                processInfo.Environment["LANG"] = "en_US.UTF-8";
                processInfo.Environment["LC_ALL"] = "en_US.UTF-8";

                using var process = Process.Start(processInfo);
                if (process == null)
                {
                    throw new InvalidOperationException("Failed to start espeak-ng process");
                }

                // Write text to stdin and close it
                process.StandardInput.WriteLine(text);
                process.StandardInput.Close();

                // Read phonemized output
                string output = process.StandardOutput.ReadToEnd();
                string error = process.StandardError.ReadToEnd();
                process.WaitForExit();

                if (process.ExitCode != 0)
                {
                    throw new InvalidOperationException($"espeak-ng failed with exit code {process.ExitCode}: {error}");
                }

                // Process the output to match Python format exactly
                // Python phonemizer does: phones = phones[0].split(); phones = " ".join(phones)
                output = output.Trim();
                if (string.IsNullOrEmpty(output))
                {
                    return "";
                }

                // Split by whitespace and rejoin with single spaces (matches Python behavior)
                // Use span-based approach for better performance
                var phonesArray = output.Split(new char[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                string result = string.Join(" ", phonesArray);

                // Cache the result (with size limit, thread-safe)
                lock (_cacheLock)
                {
                    if (_phonemizationCache.Count >= _maxCacheSize)
                    {
                        // Simple eviction: clear 25% of cache when full
                        var keysToRemove = _phonemizationCache.Keys.Take(_maxCacheSize / 4).ToList();
                        foreach (var key in keysToRemove)
                        {
                            _phonemizationCache.Remove(key);
                        }
                    }
                    _phonemizationCache[cacheKey] = result;
                }

                return result;
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException($"Phonemization failed: {ex.Message}", ex);
            }
        }

        // output is not correct
        public string PhonemizeNotWorking(string text, string language = "en-us")
        {
            if (string.IsNullOrEmpty(text))
                return string.Empty;

            // Check cache first (thread-safe)
            var cacheKey = $"{language}:{text}";
            lock (_cacheLock)
            {
                if (_phonemizationCache.TryGetValue(cacheKey, out var cached))
                {
                    return cached;
                }
            }

            try
            {
                using var process = new Process();
                process.StartInfo = new ProcessStartInfo
                {
                    FileName = _espeakPath,
                    Arguments = $"--ipa -x -q -v {language} \"{text.Replace("\"", "\\\"")}\"",
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                };

                var outputBuilder = new StringBuilder(text.Length * 2);
                var errorBuilder = new StringBuilder();

                process.OutputDataReceived += (sender, e) =>
                {
                    if (!string.IsNullOrEmpty(e.Data))
                    {
                        if (outputBuilder.Length > 0)
                            outputBuilder.Append(' ');
                        outputBuilder.Append(e.Data);
                    }
                };

                process.ErrorDataReceived += (sender, e) =>
                {
                    if (!string.IsNullOrEmpty(e.Data))
                        errorBuilder.AppendLine(e.Data);
                };

                process.Start();
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();

                if (!process.WaitForExit(30000))
                {
                    process.Kill();
                    throw new TimeoutException("espeak-ng process timed out after 30 seconds");
                }

                if (process.ExitCode != 0)
                {
                    var error = errorBuilder.ToString();
                    if (!string.IsNullOrEmpty(error))
                    {
                        throw new InvalidOperationException($"espeak-ng failed with exit code {process.ExitCode}: {error}");
                    }
                }

                var output = outputBuilder.ToString();

                // Split by whitespace and rejoin with single spaces
                var phonesArray = output.Split(new char[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                string result = string.Join(" ", phonesArray);

                // Cache the result (with size limit, thread-safe)
                lock (_cacheLock)
                {
                    if (_phonemizationCache.Count >= _maxCacheSize)
                    {
                        // Simple eviction: clear 25% of cache when full
                        var keysToRemove = _phonemizationCache.Keys.Take(_maxCacheSize / 4).ToList();
                        foreach (var key in keysToRemove)
                        {
                            _phonemizationCache.Remove(key);
                        }
                    }
                    _phonemizationCache[cacheKey] = result;
                }

                return result;
            }
            catch (Exception ex)
            {
                throw new InvalidOperationException($"Phonemization failed: {ex.Message}", ex);
            }
        }

        /// <summary>
        /// Validates that espeak-ng is installed and accessible.
        /// </summary>
        public bool ValidateEspeakInstallation()
        {
            try
            {
                using var process = new Process();
                process.StartInfo = new ProcessStartInfo
                {
                    FileName = _espeakPath,
                    Arguments = "--version",
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };

                process.Start();
                var output = process.StandardOutput.ReadToEnd();
                process.WaitForExit(5000);

                if (process.ExitCode == 0 && output.Contains("eSpeak"))
                {
                    Console.WriteLine($"espeak-ng validated: {output.Trim().Split('\n')[0]}");
                    return true;
                }

                return false;
            }
            catch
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
            foreach (var phrase in phrases)
            {
                Phonemize(phrase, language);
            }
        }

        /// <summary>
        /// Clears the phonemization cache.
        /// </summary>
        public void ClearCache()
        {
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
                // No ONNX resources to dispose - just clear cache
                lock (_cacheLock)
                {
                    _phonemizationCache.Clear();
                }
                _disposed = true;
            }
        }
    }
}