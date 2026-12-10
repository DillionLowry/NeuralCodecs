using System.Runtime.InteropServices;

namespace NeuralCodecs.Onnx.Text;

/// <summary>
/// Binds espeak-ng through explicit exports. An assembly can register only one DllImport resolver,
/// and other models in this assembly already use it.
/// </summary>
internal static unsafe class EspeakNative
{
    private const string DataDirectoryName = "espeak-ng-data";

    public const int AudioOutputSynchronous = 0x02;
    public const int TextModeUtf8 = 1;

    [Flags]
    public enum PhonemeMode
    {
        Ascii = 0x00,
        Show = 0x01,
        Ipa = 0x02,
        Trace = 0x08,
        Mbrola = 0x10,
        Tie = 0x80,
    }

    private static delegate* unmanaged[Cdecl]<int, int, byte*, int, int> _initialize;
    private static delegate* unmanaged[Cdecl]<byte*, int> _setVoiceByName;
    private static delegate* unmanaged[Cdecl]<IntPtr*, int, int, IntPtr> _textToPhonemes;
    private static delegate* unmanaged[Cdecl]<int> _terminate;

    /// <summary>
    /// Loads the library and returns the data path to initialize it with.
    /// </summary>
    public static string? Load(EspeakConfig? config)
    {
        var handle = LoadLibrary(config?.LibPath, out var libraryPath);

        _initialize = (delegate* unmanaged[Cdecl]<int, int, byte*, int, int>)NativeLibrary.GetExport(handle, "espeak_Initialize");
        _setVoiceByName = (delegate* unmanaged[Cdecl]<byte*, int>)NativeLibrary.GetExport(handle, "espeak_SetVoiceByName");
        _textToPhonemes = (delegate* unmanaged[Cdecl]<IntPtr*, int, int, IntPtr>)NativeLibrary.GetExport(handle, "espeak_TextToPhonemes");
        _terminate = (delegate* unmanaged[Cdecl]<int>)NativeLibrary.GetExport(handle, "espeak_Terminate");

        if (!string.IsNullOrEmpty(config?.DataPath))
            return config.DataPath;

        var directory = libraryPath is null ? null : Path.GetDirectoryName(libraryPath);
        return directory is not null && Directory.Exists(Path.Combine(directory, DataDirectoryName)) ? directory : null;
    }

    private static IntPtr LoadLibrary(string? configuredPath, out string? libraryPath)
    {
        if (!string.IsNullOrEmpty(configuredPath))
        {
            libraryPath = configuredPath;
            return NativeLibrary.Load(configuredPath);
        }

        if (OperatingSystem.IsWindows())
        {
            var programFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
            var installed = Path.Combine(programFiles, "eSpeak NG", "libespeak-ng.dll");
            if (File.Exists(installed))
            {
                libraryPath = installed;
                return NativeLibrary.Load(installed);
            }
        }

        libraryPath = null;
        foreach (var name in new[] { "libespeak-ng", "espeak-ng", "libespeak-ng.so.1", "libespeak-ng.1.dylib" })
        {
            if (NativeLibrary.TryLoad(name, typeof(EspeakNative).Assembly, null, out var handle))
                return handle;
        }

        throw new DllNotFoundException("espeak-ng was not found. Install it (Windows installer, `apt install espeak-ng libespeak-ng1`, or `brew install espeak-ng`) or set EspeakConfig.LibPath.");
    }

    public static int Initialize(int output, int bufferLength, string? path, int options)
    {
        var pathPointer = Marshal.StringToCoTaskMemUTF8(path);
        try
        {
            return _initialize(output, bufferLength, (byte*)pathPointer, options);
        }
        finally
        {
            Marshal.FreeCoTaskMem(pathPointer);
        }
    }

    public static int SetVoiceByName(string name)
    {
        var namePointer = Marshal.StringToCoTaskMemUTF8(name);
        try
        {
            return _setVoiceByName((byte*)namePointer);
        }
        finally
        {
            Marshal.FreeCoTaskMem(namePointer);
        }
    }

    public static IntPtr TextToPhonemes(ref IntPtr textPtr, int textMode, int phonemeMode)
    {
        fixed (IntPtr* text = &textPtr)
            return _textToPhonemes(text, textMode, phonemeMode);
    }

    public static int Terminate() => _terminate();
}
