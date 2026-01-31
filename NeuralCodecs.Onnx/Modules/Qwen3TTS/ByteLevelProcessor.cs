using System.Text;

namespace NeuralCodecs.Onnx.Modules.Qwen3TTS;

public class ByteLevelProcessor
{
    private readonly Dictionary<byte, char> _byteToChar;
    private readonly Dictionary<char, byte> _charToByte;

    public ByteLevelProcessor()
    {
        _byteToChar = CreateByteToUnicode();
        _charToByte = _byteToChar.ToDictionary(kv => kv.Value, kv => kv.Key);
    }

    private static Dictionary<byte, char> CreateByteToUnicode()
    {
        var bs = new List<int>();

        // Printable ASCII
        for (int i = (int)'!'; i <= (int)'~'; i++)
            bs.Add(i);
        for (int i = (int)'¡'; i <= (int)'¬'; i++)
            bs.Add(i);
        for (int i = (int)'®'; i <= (int)'ÿ'; i++)
            bs.Add(i);

        var cs = new List<int>(bs);
        int n = 0;

        for (int b = 0; b < 256; b++)
        {
            if (!bs.Contains(b))
            {
                bs.Add(b);
                cs.Add(256 + n);
                n++;
            }
        }

        var result = new Dictionary<byte, char>();
        for (int i = 0; i < bs.Count; i++)
        {
            result[(byte)bs[i]] = (char)cs[i];
        }

        return result;
    }

    public string Encode(string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var sb = new StringBuilder(bytes.Length);

        foreach (var b in bytes)
        {
            sb.Append(_byteToChar[b]);
        }

        return sb.ToString();
    }

    public string Decode(string text)
    {
        var bytes = new List<byte>();

        foreach (char c in text)
        {
            if (_charToByte.TryGetValue(c, out byte b))
            {
                bytes.Add(b);
            }
        }

        return Encoding.UTF8.GetString(bytes.ToArray());
    }
}