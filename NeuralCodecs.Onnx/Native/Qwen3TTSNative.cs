using System.Reflection;
using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Native;

/// <summary>
/// P/Invoke bindings for the Qwen3-TTS Rust DLL (qwen3_tts_rust.dll).
/// Provides audio I/O, mel spectrogram extraction, BPE tokenization, and sampling functions.
/// </summary>
public static class Qwen3TTSNative
{
    /// <summary>
    /// Default DLL name. Can be overridden via environment variable QWEN3_TTS_DLL.
    /// </summary>
    public const string DllName = "qwen3_tts_rust";

    private static IntPtr _loadedLibrary = IntPtr.Zero;
    private static string? _customDllPath;
    private static readonly object _loadLock = new();

    /// <summary>
    /// Sets a custom path to the qwen3_tts_rust.dll file.
    /// Must be called before any other methods in this class.
    /// </summary>
    /// <param name="dllPath">Full path to qwen3_tts_rust.dll.</param>
    public static void SetDllPath(string dllPath)
    {
        if (!File.Exists(dllPath))
        {
            throw new FileNotFoundException($"Qwen3-TTS native library not found at: {dllPath}", dllPath);
        }
        _customDllPath = dllPath;
    }

    /// <summary>
    /// Initializes the native library resolver. Call this once at startup if using a custom DLL path.
    /// </summary>
    public static void Initialize()
    {
        NativeLibrary.SetDllImportResolver(typeof(Qwen3TTSNative).Assembly, DllImportResolver);
    }

    /// <summary>
    /// Checks if the native library is available and can be loaded.
    /// </summary>
    /// <returns>True if the library was successfully loaded.</returns>
    public static bool IsAvailable()
    {
        try
        {
            EnsureLoaded();
            return _loadedLibrary != IntPtr.Zero;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>
    /// Ensures the native library is loaded, with detailed error reporting.
    /// </summary>
    /// <exception cref="DllNotFoundException">Thrown if the library cannot be loaded.</exception>
    public static void EnsureLoaded()
    {
        if (_loadedLibrary != IntPtr.Zero) return;

        lock (_loadLock)
        {
            if (_loadedLibrary != IntPtr.Zero) return;

            var searchPaths = GetSearchPaths();
            var errors = new List<string>();

            foreach (var path in searchPaths)
            {
                if (!File.Exists(path)) continue;

                try
                {
                    _loadedLibrary = NativeLibrary.Load(path);
                    if (_loadedLibrary != IntPtr.Zero)
                    {
                        return;
                    }
                }
                catch (Exception ex)
                {
                    errors.Add($"  {path}: {ex.Message}");
                }
            }

            // Build detailed error message
            var message = new System.Text.StringBuilder();
            message.AppendLine("Failed to load Qwen3-TTS native library (qwen3_tts_rust.dll).");
            message.AppendLine();
            message.AppendLine("Searched locations:");
            foreach (var path in searchPaths)
            {
                var exists = File.Exists(path) ? " [EXISTS]" : " [NOT FOUND]";
                message.AppendLine($"  {path}{exists}");
            }

            if (errors.Count > 0)
            {
                message.AppendLine();
                message.AppendLine("Load errors:");
                foreach (var error in errors)
                {
                    message.AppendLine(error);
                }
            }

            message.AppendLine();
            message.AppendLine("Solutions:");
            message.AppendLine("  1. Copy qwen3_tts_rust.dll to your application's output directory");
            message.AppendLine("  2. Call Qwen3TTSNative.SetDllPath(\"path/to/qwen3_tts_rust.dll\") before using the library");
            message.AppendLine("  3. Set environment variable QWEN3_TTS_DLL to the full path of the DLL");
            message.AppendLine("  4. Ensure Visual C++ Redistributable 2015-2022 is installed");

            throw new DllNotFoundException(message.ToString());
        }
    }

    private static IntPtr DllImportResolver(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName != DllName)
        {
            return IntPtr.Zero;
        }

        // If already loaded, return the handle
        if (_loadedLibrary != IntPtr.Zero)
        {
            return _loadedLibrary;
        }

        // Try loading from search paths
        foreach (var path in GetSearchPaths())
        {
            if (File.Exists(path) && NativeLibrary.TryLoad(path, out var handle))
            {
                _loadedLibrary = handle;
                return handle;
            }
        }

        return IntPtr.Zero;
    }

    private static IEnumerable<string> GetSearchPaths()
    {
        // 1. Custom path set via SetDllPath
        if (!string.IsNullOrEmpty(_customDllPath))
        {
            yield return _customDllPath;
        }

        // 2. Environment variable
        var envPath = Environment.GetEnvironmentVariable("QWEN3_TTS_DLL");
        if (!string.IsNullOrEmpty(envPath))
        {
            yield return envPath;
        }

        // 3. Application base directory
        var baseDir = AppContext.BaseDirectory;
        yield return Path.Combine(baseDir, "qwen3_tts_rust.dll");
        yield return Path.Combine(baseDir, "runtimes", "win-x64", "native", "qwen3_tts_rust.dll");
        yield return Path.Combine(baseDir, "native", "qwen3_tts_rust.dll");

        // 4. Executing assembly directory
        var assemblyDir = Path.GetDirectoryName(typeof(Qwen3TTSNative).Assembly.Location);
        if (!string.IsNullOrEmpty(assemblyDir) && assemblyDir != baseDir)
        {
            yield return Path.Combine(assemblyDir, "qwen3_tts_rust.dll");
        }

        // 5. Current working directory
        var cwd = Environment.CurrentDirectory;
        if (cwd != baseDir)
        {
            yield return Path.Combine(cwd, "qwen3_tts_rust.dll");
        }

        // 6. Common development paths
        yield return Path.Combine(baseDir, "..", "..", "..", "native", "qwen3_tts_rust.dll");
    }

    #region Mel Spectrogram Configuration

    /// <summary>
    /// Configuration for mel spectrogram extraction.
    /// Matches the Qwen3TtsMelConfig struct in the native library.
    /// </summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct MelConfig
    {
        /// <summary>Audio sample rate (typically 24000).</summary>
        public uint SampleRate;

        /// <summary>FFT size (typically 1024).</summary>
        public nuint NFft;

        /// <summary>Hop length between frames (typically 256).</summary>
        public nuint HopLength;

        /// <summary>Window size (typically 1024).</summary>
        public nuint WinLength;

        /// <summary>Number of mel filterbank channels (typically 128).</summary>
        public nuint NumMels;

        /// <summary>Minimum frequency for mel scale.</summary>
        public float FMin;

        /// <summary>Maximum frequency for mel scale.</summary>
        public float FMax;

        /// <summary>
        /// Creates a default mel config for Qwen3-TTS speaker encoder.
        /// </summary>
        public static MelConfig Default => new()
        {
            SampleRate = 24000,
            NFft = 1024,
            HopLength = 256,
            WinLength = 1024,
            NumMels = 128,
            FMin = 0.0f,
            FMax = 12000.0f
        };

        /// <summary>
        /// Creates a mel config from speaker encoder config values.
        /// </summary>
        public static MelConfig FromSpeakerEncoderConfig(
            int sampleRate, int nFft, int hopSize, int winSize,
            int numMels, float fMin, float fMax)
        {
            return new MelConfig
            {
                SampleRate = (uint)sampleRate,
                NFft = (nuint)nFft,
                HopLength = (nuint)hopSize,
                WinLength = (nuint)winSize,
                NumMels = (nuint)numMels,
                FMin = fMin,
                FMax = fMax
            };
        }
    }

    #endregion

    #region Error Handling

    /// <summary>
    /// Gets the last error message from the native library.
    /// </summary>
    /// <param name="outBuf">Output buffer for error message.</param>
    /// <param name="outLen">Length of output buffer.</param>
    /// <returns>Number of bytes written.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_last_error_message")]
    public static extern nuint LastErrorMessage(
        [MarshalAs(UnmanagedType.LPStr)] byte[] outBuf,
        nuint outLen);

    /// <summary>
    /// Gets the last error message as a managed string.
    /// </summary>
    public static string GetLastError()
    {
        var buffer = new byte[4096];
        var length = LastErrorMessage(buffer, (nuint)buffer.Length);
        if (length == 0) return string.Empty;
        return System.Text.Encoding.UTF8.GetString(buffer, 0, (int)length);
    }

    #endregion

    #region Audio I/O

    /// <summary>
    /// Reads a WAV file into float32 samples.
    /// Call once with null outBuf to get required size, then again with allocated buffer.
    /// </summary>
    /// <param name="path">Path to WAV file (UTF-8 encoded).</param>
    /// <param name="outBuf">Output buffer for samples (null to query size).</param>
    /// <param name="outLen">Length of output buffer.</param>
    /// <param name="outSr">Output sample rate.</param>
    /// <returns>Number of samples read/required.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_read_wav_f32")]
    public static extern nuint ReadWavF32(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        [Out] float[]? outBuf,
        nuint outLen,
        out uint outSr);

    /// <summary>
    /// Writes float32 samples to a WAV file.
    /// </summary>
    /// <param name="path">Path to output WAV file (UTF-8 encoded).</param>
    /// <param name="samples">Audio samples.</param>
    /// <param name="samplesLen">Number of samples.</param>
    /// <param name="sampleRate">Sample rate.</param>
    /// <returns>0 on success, non-zero on error.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_write_wav_f32")]
    public static extern int WriteWavF32(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        [In] float[] samples,
        nuint samplesLen,
        uint sampleRate);

    /// <summary>
    /// Resamples audio from one sample rate to another.
    /// Call once with null outBuf to get required size, then again with allocated buffer.
    /// </summary>
    /// <param name="input">Input samples.</param>
    /// <param name="inputLen">Number of input samples.</param>
    /// <param name="srcRate">Source sample rate.</param>
    /// <param name="dstRate">Destination sample rate.</param>
    /// <param name="outBuf">Output buffer (null to query size).</param>
    /// <param name="outLen">Length of output buffer.</param>
    /// <returns>Number of output samples.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_resample_f32")]
    public static extern nuint ResampleF32(
        [In] float[] input,
        nuint inputLen,
        uint srcRate,
        uint dstRate,
        [Out] float[]? outBuf,
        nuint outLen);

    #endregion

    #region Mel Spectrogram

    /// <summary>
    /// Computes mel spectrogram from audio samples.
    /// Call once with null outBuf to get required size, then again with allocated buffer.
    /// </summary>
    /// <param name="input">Input audio samples.</param>
    /// <param name="inputLen">Number of input samples.</param>
    /// <param name="cfg">Mel spectrogram configuration.</param>
    /// <param name="outBuf">Output buffer for mel values (null to query size).</param>
    /// <param name="outLen">Length of output buffer.</param>
    /// <param name="outRows">Output number of mel bins (n_mels).</param>
    /// <param name="outCols">Output number of time frames.</param>
    /// <returns>Total number of mel values (rows * cols).</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_mel_f32")]
    public static extern nuint MelF32(
        [In] float[] input,
        nuint inputLen,
        ref MelConfig cfg,
        [Out] float[]? outBuf,
        nuint outLen,
        out nuint outRows,
        out nuint outCols);

    #endregion

    #region BPE Tokenizer

    /// <summary>
    /// Creates a BPE tokenizer from vocab, merges, and config files.
    /// </summary>
    /// <param name="vocabPath">Path to vocab.json.</param>
    /// <param name="mergesPath">Path to merges.txt.</param>
    /// <param name="tokenizerConfigPath">Path to tokenizer_config.json.</param>
    /// <returns>Handle to tokenizer, or IntPtr.Zero on error.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_tokenizer_create")]
    public static extern IntPtr TokenizerCreate(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string vocabPath,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string mergesPath,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string tokenizerConfigPath);

    /// <summary>
    /// Frees a tokenizer handle.
    /// </summary>
    /// <param name="handle">Tokenizer handle from TokenizerCreate.</param>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_tokenizer_free")]
    public static extern void TokenizerFree(IntPtr handle);

    /// <summary>
    /// Encodes text to token IDs using the BPE tokenizer.
    /// Call once with null outIds to get required size, then again with allocated buffer.
    /// </summary>
    /// <param name="handle">Tokenizer handle.</param>
    /// <param name="text">Input text (UTF-8).</param>
    /// <param name="outIds">Output token IDs (null to query size).</param>
    /// <param name="outLen">Length of output buffer.</param>
    /// <returns>Number of tokens.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_tokenizer_encode")]
    public static extern nuint TokenizerEncode(
        IntPtr handle,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
        [Out] long[]? outIds,
        nuint outLen);

    /// <summary>
    /// Decodes token IDs back to text.
    /// </summary>
    /// <param name="handle">Tokenizer handle.</param>
    /// <param name="ids">Token IDs to decode.</param>
    /// <param name="idsLen">Number of token IDs.</param>
    /// <param name="outBuf">Output buffer for text.</param>
    /// <param name="outLen">Length of output buffer.</param>
    /// <returns>Number of bytes written.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_tokenizer_decode")]
    public static extern nuint TokenizerDecode(
        IntPtr handle,
        [In] long[] ids,
        nuint idsLen,
        [Out] byte[] outBuf,
        nuint outLen);

    #endregion

    #region Prompt Building

    /// <summary>
    /// Builds reference text prompt: "&lt;|im_start|&gt;assistant\n{text}&lt;|im_end|&gt;\n"
    /// </summary>
    /// <param name="text">Input text.</param>
    /// <param name="outBuf">Output buffer.</param>
    /// <param name="outLen">Buffer length.</param>
    /// <returns>Number of bytes written.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_build_ref_text")]
    public static extern nuint BuildRefText(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
        [Out] byte[] outBuf,
        nuint outLen);

    /// <summary>
    /// Builds instruction text prompt: "&lt;|im_start|&gt;user\n{text}&lt;|im_end|&gt;\n"
    /// </summary>
    /// <param name="text">Input text.</param>
    /// <param name="outBuf">Output buffer.</param>
    /// <param name="outLen">Buffer length.</param>
    /// <returns>Number of bytes written.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_build_instruct_text")]
    public static extern nuint BuildInstructText(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
        [Out] byte[] outBuf,
        nuint outLen);

    /// <summary>
    /// Builds assistant text prompt: "&lt;|im_start|&gt;assistant\n{text}&lt;|im_end|&gt;\n&lt;|im_start|&gt;assistant\n"
    /// </summary>
    /// <param name="text">Input text.</param>
    /// <param name="outBuf">Output buffer.</param>
    /// <param name="outLen">Buffer length.</param>
    /// <returns>Number of bytes written.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_build_assistant_text")]
    public static extern nuint BuildAssistantText(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
        [Out] byte[] outBuf,
        nuint outLen);

    #endregion

    #region Sampling

    /// <summary>
    /// Applies repetition penalty to logits in-place.
    /// </summary>
    /// <param name="logits">Logits array to modify in-place.</param>
    /// <param name="vocab">Vocabulary size.</param>
    /// <param name="history">Token history for penalty.</param>
    /// <param name="historyLen">Length of token history.</param>
    /// <param name="penalty">Penalty factor (1.0 = no penalty).</param>
    /// <returns>0 on success.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_apply_repetition_penalty")]
    public static extern int ApplyRepetitionPenalty(
        [In, Out] float[] logits,
        nuint vocab,
        [In] long[] history,
        nuint historyLen,
        float penalty);

    /// <summary>
    /// Samples the next token from logits.
    /// </summary>
    /// <param name="logits">Logits array.</param>
    /// <param name="vocab">Vocabulary size.</param>
    /// <param name="doSample">Whether to sample (1) or use argmax (0).</param>
    /// <param name="topK">Top-K filtering (0 to disable).</param>
    /// <param name="topP">Top-P (nucleus) filtering (1.0 to disable).</param>
    /// <param name="temperature">Temperature for sampling.</param>
    /// <param name="rngState">RNG state pointer (modified in-place).</param>
    /// <returns>Sampled token ID.</returns>
    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl, EntryPoint = "qwen3_tts_sample_next_token")]
    public static extern long SampleNextToken(
        [In] float[] logits,
        nuint vocab,
        int doSample,
        nuint topK,
        float topP,
        float temperature,
        ref ulong rngState);

    #endregion
}

/// <summary>
/// Managed wrapper for Qwen3-TTS native tokenizer.
/// </summary>
public sealed class Qwen3TTSTokenizer : IDisposable
{
    private IntPtr _handle;
    private bool _disposed;

    /// <summary>
    /// Creates a new tokenizer from model files.
    /// </summary>
    /// <param name="vocabPath">Path to vocab.json.</param>
    /// <param name="mergesPath">Path to merges.txt.</param>
    /// <param name="tokenizerConfigPath">Path to tokenizer_config.json.</param>
    public Qwen3TTSTokenizer(string vocabPath, string mergesPath, string tokenizerConfigPath)
    {
        _handle = Qwen3TTSNative.TokenizerCreate(vocabPath, mergesPath, tokenizerConfigPath);
        if (_handle == IntPtr.Zero)
        {
            throw new InvalidOperationException($"Failed to create tokenizer: {Qwen3TTSNative.GetLastError()}");
        }
    }

    /// <summary>
    /// Encodes text to token IDs.
    /// </summary>
    /// <param name="text">Text to encode.</param>
    /// <returns>Array of token IDs.</returns>
    public long[] Encode(string text)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        // First call to get size
        var needed = Qwen3TTSNative.TokenizerEncode(_handle, text, null, 0);
        if (needed == 0)
        {
            throw new InvalidOperationException($"Tokenizer encode failed: {Qwen3TTSNative.GetLastError()}");
        }

        // Second call to get tokens
        var ids = new long[(int)needed];
        var got = Qwen3TTSNative.TokenizerEncode(_handle, text, ids, needed);
        if (got == 0)
        {
            throw new InvalidOperationException($"Tokenizer encode failed: {Qwen3TTSNative.GetLastError()}");
        }

        return ids;
    }

    /// <summary>
    /// Decodes token IDs back to text.
    /// </summary>
    /// <param name="ids">Token IDs to decode.</param>
    /// <returns>Decoded text.</returns>
    public string Decode(long[] ids)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        var buffer = new byte[ids.Length * 16]; // Estimate 16 bytes per token
        var written = Qwen3TTSNative.TokenizerDecode(_handle, ids, (nuint)ids.Length, buffer, (nuint)buffer.Length);
        return System.Text.Encoding.UTF8.GetString(buffer, 0, (int)written);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (!_disposed)
        {
            if (_handle != IntPtr.Zero)
            {
                Qwen3TTSNative.TokenizerFree(_handle);
                _handle = IntPtr.Zero;
            }
            _disposed = true;
        }
    }
}

/// <summary>
/// Managed wrapper for Qwen3-TTS native audio processing functions.
/// </summary>
public static class Qwen3TTSAudio
{
    /// <summary>
    /// Reads a WAV file into float32 samples.
    /// </summary>
    /// <param name="path">Path to WAV file.</param>
    /// <param name="sampleRate">Output sample rate.</param>
    /// <returns>Audio samples.</returns>
    public static float[] ReadWav(string path, out int sampleRate)
    {
        var needed = Qwen3TTSNative.ReadWavF32(path, null, 0, out var sr);
        if (needed == 0)
        {
            throw new InvalidOperationException($"Failed to read WAV: {Qwen3TTSNative.GetLastError()}");
        }

        var samples = new float[(int)needed];
        var got = Qwen3TTSNative.ReadWavF32(path, samples, needed, out sr);
        if (got == 0)
        {
            throw new InvalidOperationException($"Failed to read WAV: {Qwen3TTSNative.GetLastError()}");
        }

        sampleRate = (int)sr;
        return samples;
    }

    /// <summary>
    /// Writes audio samples to a WAV file.
    /// </summary>
    /// <param name="path">Output path.</param>
    /// <param name="samples">Audio samples.</param>
    /// <param name="sampleRate">Sample rate.</param>
    public static void WriteWav(string path, float[] samples, int sampleRate)
    {
        var result = Qwen3TTSNative.WriteWavF32(path, samples, (nuint)samples.Length, (uint)sampleRate);
        if (result != 0)
        {
            throw new InvalidOperationException($"Failed to write WAV: {Qwen3TTSNative.GetLastError()}");
        }
    }

    /// <summary>
    /// Resamples audio from one sample rate to another.
    /// </summary>
    /// <param name="samples">Input samples.</param>
    /// <param name="srcRate">Source sample rate.</param>
    /// <param name="dstRate">Destination sample rate.</param>
    /// <returns>Resampled audio.</returns>
    public static float[] Resample(float[] samples, int srcRate, int dstRate)
    {
        if (srcRate == dstRate) return samples;

        var needed = Qwen3TTSNative.ResampleF32(samples, (nuint)samples.Length, (uint)srcRate, (uint)dstRate, null, 0);
        if (needed == 0)
        {
            throw new InvalidOperationException($"Failed to resample: {Qwen3TTSNative.GetLastError()}");
        }

        var output = new float[(int)needed];
        var got = Qwen3TTSNative.ResampleF32(samples, (nuint)samples.Length, (uint)srcRate, (uint)dstRate, output, needed);
        if (got == 0)
        {
            throw new InvalidOperationException($"Failed to resample: {Qwen3TTSNative.GetLastError()}");
        }

        return output;
    }

    /// <summary>
    /// Computes mel spectrogram from audio samples.
    /// </summary>
    /// <param name="samples">Audio samples.</param>
    /// <param name="config">Mel spectrogram configuration.</param>
    /// <returns>Mel spectrogram as 2D array [n_mels, n_frames].</returns>
    public static float[,] ComputeMel(float[] samples, Qwen3TTSNative.MelConfig config)
    {
        var needed = Qwen3TTSNative.MelF32(samples, (nuint)samples.Length, ref config, null, 0, out var rows, out var cols);
        if (needed == 0)
        {
            throw new InvalidOperationException($"Failed to compute mel: {Qwen3TTSNative.GetLastError()}");
        }

        var flat = new float[(int)needed];
        var got = Qwen3TTSNative.MelF32(samples, (nuint)samples.Length, ref config, flat, needed, out rows, out cols);
        if (got == 0)
        {
            throw new InvalidOperationException($"Failed to compute mel: {Qwen3TTSNative.GetLastError()}");
        }

        // Reshape flat array to 2D [n_mels, n_frames]
        var mel = new float[(int)rows, (int)cols];
        for (int r = 0; r < (int)rows; r++)
        {
            for (int c = 0; c < (int)cols; c++)
            {
                mel[r, c] = flat[r * (int)cols + c];
            }
        }

        return mel;
    }

    /// <summary>
    /// Builds reference text prompt for voice cloning.
    /// </summary>
    /// <param name="text">Reference text.</param>
    /// <returns>Formatted prompt string.</returns>
    public static string BuildRefText(string text)
    {
        var buffer = new byte[text.Length * 4 + 64];
        var written = Qwen3TTSNative.BuildRefText(text, buffer, (nuint)buffer.Length);
        return System.Text.Encoding.UTF8.GetString(buffer, 0, (int)written);
    }

    /// <summary>
    /// Builds instruction text prompt.
    /// </summary>
    /// <param name="text">Instruction text.</param>
    /// <returns>Formatted prompt string.</returns>
    public static string BuildInstructText(string text)
    {
        var buffer = new byte[text.Length * 4 + 64];
        var written = Qwen3TTSNative.BuildInstructText(text, buffer, (nuint)buffer.Length);
        return System.Text.Encoding.UTF8.GetString(buffer, 0, (int)written);
    }

    /// <summary>
    /// Builds assistant text prompt for synthesis.
    /// </summary>
    /// <param name="text">Text to synthesize.</param>
    /// <returns>Formatted prompt string.</returns>
    public static string BuildAssistantText(string text)
    {
        var buffer = new byte[text.Length * 4 + 64];
        var written = Qwen3TTSNative.BuildAssistantText(text, buffer, (nuint)buffer.Length);
        return System.Text.Encoding.UTF8.GetString(buffer, 0, (int)written);
    }
}
