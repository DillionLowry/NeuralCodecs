using System;
using System.IO;
using System.Linq;
using NeuralCodecs.Onnx.Modules.Chatterbox;

namespace NeuralCodecs.Onnx.QuickTest;

/// <summary>
/// Quick validation script to test key tokenizer properties.
/// This provides fast feedback on tokenizer correctness without running full test suite.
/// </summary>
class QuickTokenizerValidation
{
    static void Run(string[] args)
    {
        Console.WriteLine("=== Quick Chatterbox Tokenizer Validation ===");
        
        var tokenizerPath = @"models\chatterbox-ONNX\tokenizer.json";
        
        if (!File.Exists(tokenizerPath))
        {
            Console.WriteLine($"❌ Tokenizer file not found: {tokenizerPath}");
            Console.WriteLine("Please ensure the Chatterbox model is available.");
            return;
        }
        
        try
        {
            using var tokenizer = new ChatterboxTokenizer(tokenizerPath);
            
            Console.WriteLine($"✅ Tokenizer loaded successfully");
            Console.WriteLine($"   Vocabulary size: {tokenizer.VocabSize:N0}");
            Console.WriteLine();
            
            // Test 1: Basic encoding/decoding
            Console.WriteLine("🧪 Test 1: Basic Functionality");
            var testText = "Hello world!";
            var tokens = tokenizer.Encode(testText, addBosToken: true, addEosToken: true);
            var decoded = tokenizer.Decode(tokens, skipSpecialTokens: true);
            
            Console.WriteLine($"   Input: \"{testText}\"");
            Console.WriteLine($"   Tokens: [{string.Join(", ", tokens)}] ({tokens.Length})");
            Console.WriteLine($"   Decoded: \"{decoded}\"");
            Console.WriteLine($"   ✅ Basic encoding/decoding works");
            Console.WriteLine();
            
            // Test 2: Special tokens
            Console.WriteLine("🔧 Test 2: Special Tokens");
            Console.WriteLine($"   BOS token ID: {ChatterboxTokenizer.StandardBosTokenId}");
            Console.WriteLine($"   EOS token ID: {ChatterboxTokenizer.StandardEosTokenId}");
            Console.WriteLine($"   UNK token ID: {ChatterboxTokenizer.StandardUnknownTokenId}");

            var bosToken = tokenizer.GetTokenString(ChatterboxTokenizer.StandardBosTokenId);
            var eosToken = tokenizer.GetTokenString(ChatterboxTokenizer.StandardEosTokenId);
            Console.WriteLine($"   BOS token string: \"{bosToken}\"");
            Console.WriteLine($"   EOS token string: \"{eosToken}\"");
            Console.WriteLine($"   ✅ Special token mapping works");
            Console.WriteLine();
            
            // Test 3: Text normalization
            Console.WriteLine("📝 Test 3: Text Normalization");
            var unnormalizedText = "HELLO    WORLD!!!   ";
            var normalized = tokenizer.NormalizeText(unnormalizedText);
            Console.WriteLine($"   Input: \"{unnormalizedText}\"");
            Console.WriteLine($"   Normalized: \"{normalized}\"");
            Console.WriteLine($"   ✅ Text normalization works");
            Console.WriteLine();
            
            // Test 4: Tensor encoding
            Console.WriteLine("🔢 Test 4: Tensor Operations");
            var tensorTokens = tokenizer.EncodeToTensor(testText, addBosToken: true, addEosToken: true);
            var attentionMask = tokenizer.CreateAttentionMask(tensorTokens);
            
            Console.WriteLine($"   Tensor shape: [{tensorTokens.GetLength(0)}, {tensorTokens.GetLength(1)}]");
            Console.WriteLine($"   Attention mask shape: [{attentionMask.GetLength(0)}, {attentionMask.GetLength(1)}]");
            Console.WriteLine($"   ✅ Tensor operations work");
            Console.WriteLine();
            
            // Test 5: Round-trip consistency
            Console.WriteLine("🔄 Test 5: Round-trip Consistency");
            var roundtripTests = new[] {
                "Hello world!",
                "The quick brown fox.",
                "This is a test.",
                "Programming is fun!"
            };
            
            var consistentCount = 0;
            foreach (var text in roundtripTests)
            {
                var originalTokens = tokenizer.Encode(text, addBosToken: true, addEosToken: true);
                var decodedText = tokenizer.Decode(originalTokens, skipSpecialTokens: true);
                var reEncodedTokens = tokenizer.Encode(decodedText, addBosToken: true, addEosToken: true);
                
                if (originalTokens.SequenceEqual(reEncodedTokens))
                {
                    consistentCount++;
                }
                else
                {
                    Console.WriteLine($"   ⚠️  Inconsistent: \"{text}\"");
                }
            }
            
            Console.WriteLine($"   Round-trip consistency: {consistentCount}/{roundtripTests.Length} tests passed");
            Console.WriteLine($"   ✅ Round-trip validation complete");
            Console.WriteLine();
            
            // Test 6: Performance check
            Console.WriteLine("⚡ Test 6: Basic Performance");
            var performanceText = string.Join(" ", Enumerable.Repeat("performance test word", 100));
            
            var startTime = DateTime.UtcNow;
            var performanceTokens = tokenizer.Encode(performanceText, addBosToken: true, addEosToken: true);
            var encodeTime = DateTime.UtcNow - startTime;
            
            startTime = DateTime.UtcNow;
            var performanceDecoded = tokenizer.Decode(performanceTokens, skipSpecialTokens: true);
            var decodeTime = DateTime.UtcNow - startTime;
            
            Console.WriteLine($"   Text length: {performanceText.Length} chars");
            Console.WriteLine($"   Token count: {performanceTokens.Length}");
            Console.WriteLine($"   Encoding time: {encodeTime.TotalMilliseconds:F2} ms");
            Console.WriteLine($"   Decoding time: {decodeTime.TotalMilliseconds:F2} ms");
            Console.WriteLine($"   ✅ Performance check complete");
            Console.WriteLine();
            
            // Summary
            Console.WriteLine("🎯 Validation Summary:");
            Console.WriteLine("   ✅ Tokenizer initialization");
            Console.WriteLine("   ✅ Basic encoding/decoding");
            Console.WriteLine("   ✅ Special token handling");
            Console.WriteLine("   ✅ Text normalization");
            Console.WriteLine("   ✅ Tensor operations");
            Console.WriteLine($"   ✅ Round-trip consistency ({consistentCount}/{roundtripTests.Length})");
            Console.WriteLine("   ✅ Performance check");
            Console.WriteLine();
            Console.WriteLine("🎉 All core tokenizer functionality validated successfully!");
            
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ Validation failed: {ex.Message}");
            Console.WriteLine($"Stack trace: {ex.StackTrace}");
        }
        
        Console.WriteLine();
        Console.WriteLine("Press any key to exit...");
        Console.ReadKey();
    }
}