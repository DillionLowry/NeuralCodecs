namespace NeuralCodecs.Onnx.Models.Maya1;

/// <summary>
/// Detects a repetition loop: the last 14 tokens are the same 7 tokens (one SNAC frame) twice.
/// </summary>
internal sealed class Maya1RepetitionDetector
{
    public const int FrameTokens = 7;
    private const int WindowTokens = 2 * FrameTokens;

    private readonly long[] _window = new long[WindowTokens];
    private int _next;
    private int _count;

    /// <summary>
    /// Adds a generated token. Returns true when it completes a repeated frame.
    /// </summary>
    public bool Add(long token)
    {
        _window[_next] = token;
        _next = (_next + 1) % WindowTokens;
        if (_count < WindowTokens)
            _count++;
        if (_count < WindowTokens)
            return false;

        // _next is now the oldest token in the window.
        for (int i = 0; i < FrameTokens; i++)
        {
            if (_window[(_next + i) % WindowTokens] != _window[(_next + i + FrameTokens) % WindowTokens])
                return false;
        }
        return true;
    }
}
