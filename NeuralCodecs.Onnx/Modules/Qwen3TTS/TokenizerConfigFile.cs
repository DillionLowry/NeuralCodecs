using Microsoft.ML.Tokenizers;
using Qwen3TTS;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace NeuralCodecs.Onnx.Modules.Qwen3TTS;
    public class TokenizerConfigFile
{
    [JsonPropertyName("add_prefix_space")]
    public bool AddPrefixSpace { get; set; }

    [JsonPropertyName("added_tokens_decoder")]
    public Dictionary<string, AddedTokenInfo> AddedTokensDecoder { get; set; }
}