using System.Runtime.InteropServices;

namespace Piper;

internal static partial class EspeakNative
{
    private const string LibraryName = "espeak-ng";

    internal const int AudioOutputSynchronous = 2;
    internal const int CharsAuto = 0;
    internal const int PhonemesIpa = 0x02;
    internal const int Ok = 0;

    internal const int ClauseIntonationFullStop = 0x00000000;
    internal const int ClauseIntonationComma = 0x00001000;
    internal const int ClauseIntonationQuestion = 0x00002000;
    internal const int ClauseIntonationExclamation = 0x00003000;
    internal const int ClauseTypeClause = 0x00040000;
    internal const int ClauseTypeSentence = 0x00080000;

    internal const int ClausePeriod = 40 | ClauseIntonationFullStop | ClauseTypeSentence;
    internal const int ClauseComma = 20 | ClauseIntonationComma | ClauseTypeClause;
    internal const int ClauseQuestion = 40 | ClauseIntonationQuestion | ClauseTypeSentence;
    internal const int ClauseExclamation = 45 | ClauseIntonationExclamation | ClauseTypeSentence;
    internal const int ClauseColon = 30 | ClauseIntonationFullStop | ClauseTypeClause;
    internal const int ClauseSemicolon = 30 | ClauseIntonationComma | ClauseTypeClause;

    [LibraryImport(LibraryName, EntryPoint = "espeak_Initialize", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial int Initialize(int output, int bufferLength, string? path, int options);

    [LibraryImport(LibraryName, EntryPoint = "espeak_Terminate")]
    internal static partial int Terminate();

    [LibraryImport(LibraryName, EntryPoint = "espeak_SetVoiceByName", StringMarshalling = StringMarshalling.Utf8)]
    internal static partial int SetVoiceByName(string name);

    [LibraryImport(LibraryName, EntryPoint = "espeak_TextToPhonemesWithTerminator")]
    internal static unsafe partial nint TextToPhonemesWithTerminator(
        nint* textPtr, int textMode, int phonemeMode, int* terminator);
}
