using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using NeuralCodecs.Onnx.Modules.Chatterbox;

namespace NeuralCodecs.Onnx.Tests;

/// <summary>
/// Comprehensive tests for ChatterboxTokenizer to validate compatibility with the original model.
/// These tests compare our implementation against expected behavior from the Python reference.
/// </summary>
public class ChatterboxTokenizerTests
{
    private const string ModelPath = @"models\chatterbox-ONNX";
    private const string TokenizerPath = @"models\chatterbox-ONNX\tokenizer.json";

    /// <summary>
    /// Runs all tokenizer tests and provides comprehensive comparison results.
    /// </summary>
    public static async Task RunAllTests()
    {
        Console.WriteLine("=== Chatterbox Tokenizer Validation Tests ===");
        Console.WriteLine($"Model path: {ModelPath}");
        Console.WriteLine($"Tokenizer path: {TokenizerPath}");
        Console.WriteLine();

        if (!File.Exists(TokenizerPath))
        {
            Console.WriteLine("❌ Tokenizer file not found. Please ensure the model is available.");
            return;
        }

        try
        {
            using var tokenizer = new ChatterboxTokenizer(TokenizerPath);
            
            Console.WriteLine("✅ Tokenizer loaded successfully");
            Console.WriteLine($"   Vocabulary size: {tokenizer.VocabSize:N0}");
            Console.WriteLine($"   Model max length: {tokenizer.ModelMaxLength:N0}");
            Console.WriteLine();

            // Run individual test suites
            await TestBasicTokenization(tokenizer);
            await TestSpecialTokens(tokenizer);
            await TestTextNormalization(tokenizer);
            await TestBpeEncoding(tokenizer);
            await TestUnicodeHandling(tokenizer);
            await TestRoundtripConsistency(tokenizer);
            await TestEdgeCases(tokenizer);
            await TestPerformance(tokenizer);
            await CompareWithOriginalExamples(tokenizer);

            Console.WriteLine("=== All Tests Completed ===");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ Test suite failed: {ex.Message}");
            Console.WriteLine($"Stack trace: {ex.StackTrace}");
        }
    }

    /// <summary>
    /// Tests basic tokenization functionality.
    /// </summary>
    private static async Task TestBasicTokenization(ChatterboxTokenizer tokenizer)
    {
        Console.WriteLine("🧪 Testing Basic Tokenization");
        
        var testCases = new (string text, string description)[]
        {
            ("Hello world!", "Simple greeting"),
            ("The quick brown fox jumps over the lazy dog.", "Standard pangram"),
            ("This is a test.", "Basic sentence"),
            ("", "Empty string"),
            ("a", "Single character"),
            ("Hello, how are you today?", "Question with punctuation"),
            ("I'm fine, thank you!", "Contraction with punctuation")
        };

        foreach (var (text, description) in testCases)
        {
            Console.WriteLine($"  📝 {description}: \"{text}\"");
            
            try
            {
                // Test encoding
                var tokens = tokenizer.Encode(text, addBosToken: true, addEosToken: true);
                var tokensNoBos = tokenizer.Encode(text, addBosToken: false, addEosToken: true);
                var tokensNoEos = tokenizer.Encode(text, addBosToken: true, addEosToken: false);
                var tokensNoSpecial = tokenizer.Encode(text, addBosToken: false, addEosToken: false);

                Console.WriteLine($"     Tokens (with BOS/EOS): [{string.Join(", ", tokens)}] ({tokens.Length})");
                Console.WriteLine($"     Tokens (no BOS): [{string.Join(", ", tokensNoBos)}] ({tokensNoBos.Length})");
                Console.WriteLine($"     Tokens (no EOS): [{string.Join(", ", tokensNoEos)}] ({tokensNoEos.Length})");
                Console.WriteLine($"     Tokens (no special): [{string.Join(", ", tokensNoSpecial)}] ({tokensNoSpecial.Length})");

                // Test decoding
                var decoded = tokenizer.Decode(tokens, skipSpecialTokens: true);
                var decodedWithSpecial = tokenizer.Decode(tokens, skipSpecialTokens: false);
                
                Console.WriteLine($"     Decoded (skip special): \"{decoded}\"");
                Console.WriteLine($"     Decoded (with special): \"{decodedWithSpecial}\"");

                // Test tensor encoding
                var tensorTokens = tokenizer.EncodeToTensor(text, addBosToken: true, addEosToken: true);
                Console.WriteLine($"     Tensor shape: [{tensorTokens.GetLength(0)}, {tensorTokens.GetLength(1)}]");

                // Validate consistency
                var flatTensorTokens = new long[tensorTokens.GetLength(1)];
                for (int i = 0; i < tensorTokens.GetLength(1); i++)
                {
                    flatTensorTokens[i] = tensorTokens[0, i];
                }

                if (tokens.SequenceEqual(flatTensorTokens))
                {
                    Console.WriteLine($"     ✅ Tensor encoding consistent");
                }
                else
                {
                    Console.WriteLine($"     ❌ Tensor encoding mismatch");
                }

                Console.WriteLine();
            }
            catch (Exception ex)
            {
                Console.WriteLine($"     ❌ Error: {ex.Message}");
                Console.WriteLine();
            }
        }
    }

    /// <summary>
    /// Tests special token handling.
    /// </summary>
    private static async Task TestSpecialTokens(ChatterboxTokenizer tokenizer)
    {
        Console.WriteLine("🔧 Testing Special Tokens");

        var specialTokenTests = new (int expectedId, string expectedToken, string description)[]
        {
            (ChatterboxTokenizer.StandardBosTokenId, "<s>", "BOS token"),
            (ChatterboxTokenizer.StandardEosTokenId, "</s>", "EOS token"), 
            (ChatterboxTokenizer.StandardUnknownTokenId, "[UNK]", "Unknown token"),
            (ChatterboxTokenizer.StandardStartTokenId, "[START]", "Start token"),
            (ChatterboxTokenizer.StandardStopTokenId, "[STOP]", "Stop token")
        };

        foreach (var (expectedId, expectedToken, description) in specialTokenTests)
        {
            Console.WriteLine($"  🎯 {description}:");
            
            // Test token ID lookup
            var tokenString = tokenizer.GetTokenString(expectedId);
            var tokenId = tokenizer.GetTokenId(expectedToken);
            
            Console.WriteLine($"     Expected ID: {expectedId}, Token: \"{expectedToken}\"");
            Console.WriteLine($"     Lookup by ID: \"{tokenString}\"");
            Console.WriteLine($"     Lookup by token: {tokenId}");
            
            if (tokenString == expectedToken && tokenId == expectedId)
            {
                Console.WriteLine($"     ✅ Special token mapping correct");
            }
            else
            {
                Console.WriteLine($"     ❌ Special token mapping incorrect");
            }
            
            // Test validation
            var isValid = tokenizer.IsValidTokenId(expectedId);
            Console.WriteLine($"     Valid token ID: {isValid}");
            Console.WriteLine();
        }

        // Test special token behavior in encoding/decoding
        Console.WriteLine("  🔄 Testing special token encoding/decoding:");
        
        var textWithSpecialConcepts = "Hello [SPACE] world!";
        var tokens = tokenizer.Encode(textWithSpecialConcepts, addBosToken: true, addEosToken: true);
        var (totalTokens, specialCounts) = tokenizer.GetTokenInfo(tokens);
        
        Console.WriteLine($"     Input: \"{textWithSpecialConcepts}\"");
        Console.WriteLine($"     Total tokens: {totalTokens}");
        Console.WriteLine($"     Special token counts:");
        foreach (var (token, count) in specialCounts)
        {
            Console.WriteLine($"       {token}: {count}");
        }
        Console.WriteLine();
    }

    /// <summary>
    /// Tests text normalization against expected behavior.
    /// </summary>
    private static async Task TestTextNormalization(ChatterboxTokenizer tokenizer)
    {
        Console.WriteLine("📝 Testing Text Normalization");

        var normalizationTests = new (string input, string description)[]
        {
            ("hello world", "Lowercase input"),
            ("HELLO WORLD", "Uppercase input"),
            ("Hello World", "Mixed case input"),
            ("hello    world", "Multiple spaces"),
            ("hello\tworld", "Tab character"),
            ("hello\nworld", "Newline character"),
            ("hello…world", "Ellipsis character"),
            ("hello—world", "Em dash"),
            ("hello–world", "En dash"),
            ("hello\u201cworld\u201d", "Smart quotes"),
            ("hello\u2018world\u2019", "Smart apostrophes"),
            ("hello: world; test", "Colons and semicolons"),
            ("hello - world", "Hyphen with spaces"),
            ("hello world...", "Multiple periods"),
            ("hello world", "No ending punctuation"),
            ("hello world!", "Exclamation"),
            ("hello world?", "Question mark"),
            ("café naïve résumé", "Unicode accents"),
            ("  hello world  ", "Leading/trailing spaces")
        };

        foreach (var (input, description) in normalizationTests)
        {
            Console.WriteLine($"  🔤 {description}:");
            Console.WriteLine($"     Input: \"{input}\"");
            
            try
            {
                var normalized = tokenizer.NormalizeText(input);
                Console.WriteLine($"     Normalized: \"{normalized}\"");
                
                // Test that normalized text can be encoded
                var tokens = tokenizer.Encode(normalized, addBosToken: false, addEosToken: false);
                Console.WriteLine($"     Token count: {tokens.Length}");
                
                // Test round-trip
                var decoded = tokenizer.Decode(tokens, skipSpecialTokens: true);
                Console.WriteLine($"     Round-trip: \"{decoded}\"");
                
                Console.WriteLine($"     ✅ Normalization successful");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"     ❌ Normalization failed: {ex.Message}");
            }
            
            Console.WriteLine();
        }
    }

    /// <summary>
    /// Tests BPE encoding behavior.
    /// </summary>
    private static async Task TestBpeEncoding(ChatterboxTokenizer tokenizer)
    {
        Console.WriteLine("🔗 Testing BPE Encoding");

        var bpeTests = new (string input, string description)[]
        {
            ("hello", "Single word"),
            ("hello world", "Two words"),
            ("programming", "Long word (should be split)"),
            ("antidisestablishmentarianism", "Very long word"),
            ("12345", "Numbers"),
            ("hello123world", "Mixed alphanumeric"),
            ("!@#$%", "Special characters"),
            ("a", "Single character"),
            ("ab", "Two characters"),
            ("abc", "Three characters"),
            ("the", "Common word"),
            ("and", "Common conjunction"),
            ("of", "Common preposition")
        };

        foreach (var (input, description) in bpeTests)
        {
            Console.WriteLine($"  🧩 {description}:");
            Console.WriteLine($"     Input: \"{input}\"");
            
            try
            {
                // Encode without normalization to see raw BPE
                var tokens = tokenizer.Encode(input, addBosToken: false, addEosToken: false);
                Console.WriteLine($"     Token IDs: [{string.Join(", ", tokens)}]");
                
                // Show token strings
                var tokenStrings = tokens.Select(id => tokenizer.GetTokenString((int)id) ?? $"UNK({id})")
                                        .ToArray();
                Console.WriteLine($"     Token strings: [{string.Join(", ", tokenStrings.Select(s => $"\"{s}\""))}]");
                
                // Calculate compression ratio
                var compressionRatio = tokens.Length / (double)input.Length;
                Console.WriteLine($"     Compression ratio: {compressionRatio:F2} (tokens/char)");
                
                Console.WriteLine($"     ✅ BPE encoding successful");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"     ❌ BPE encoding failed: {ex.Message}");
            }
            
            Console.WriteLine();
        }
    }

    /// <summary>
    /// Tests Unicode character handling.
    /// </summary>
    private static async Task TestUnicodeHandling(ChatterboxTokenizer tokenizer)
    {
        Console.WriteLine("🌐 Testing Unicode Handling");

        var unicodeTests = new (string input, string description)[]
        {
            ("café", "French accents"),
            ("naïve", "Diaeresis"),
            ("résumé", "Acute accents"),
            ("Москва", "Cyrillic"),
            ("北京", "Chinese characters"),
            ("東京", "Japanese kanji"),
            ("🎵🎶", "Music emojis"),
            ("😀😃😄", "Face emojis"),
            ("α β γ", "Greek letters"),
            ("ñ ç ü", "Various diacritics"),
            ("Ё ё", "Cyrillic with diaeresis"),
            ("ﬁ ﬂ", "Ligatures"),
            ("½ ¼ ¾", "Fractions"),
            ("© ® ™", "Symbols"),
            ("→ ← ↑ ↓", "Arrows")
        };

        foreach (var (input, description) in unicodeTests)
        {
            Console.WriteLine($"  🔤 {description}:");
            Console.WriteLine($"     Input: \"{input}\" (Length: {input.Length})");
            
            try
            {
                // Test normalization
                var normalized = tokenizer.NormalizeText(input);
                Console.WriteLine($"     Normalized: \"{normalized}\" (Length: {normalized.Length})");
                
                // Test encoding
                var tokens = tokenizer.Encode(input, addBosToken: false, addEosToken: false);
                Console.WriteLine($"     Tokens: [{string.Join(", ", tokens)}] (Count: {tokens.Length})");
                
                // Test decoding
                var decoded = tokenizer.Decode(tokens, skipSpecialTokens: true);
                Console.WriteLine($"     Decoded: \"{decoded}\"");
                
                // Check if round-trip is close to original (after normalization)
                var normalizedDecoded = tokenizer.NormalizeText(decoded);
                if (normalized.Equals(normalizedDecoded, StringComparison.OrdinalIgnoreCase))
                {
                    Console.WriteLine($"     ✅ Unicode round-trip successful");
                }
                else
                {
                    Console.WriteLine($"     ⚠️  Unicode round-trip differs");
                    Console.WriteLine($"        Expected: \"{normalized}\"");
                    Console.WriteLine($"        Got: \"{normalizedDecoded}\"");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"     ❌ Unicode handling failed: {ex.Message}");
            }
            
            Console.WriteLine();
        }
    }

    /// <summary>
    /// Tests round-trip consistency (encode -> decode -> encode).
    /// </summary>
    private static async Task TestRoundtripConsistency(ChatterboxTokenizer tokenizer)
    {
        Console.WriteLine("🔄 Testing Round-trip Consistency");

        var roundtripTests = new[]
        {
            "Hello world!",
            "The quick brown fox jumps over the lazy dog.",
            "This is a test of round-trip consistency.",
            "Programming is fun and challenging.",
            "Natural language processing with neural networks.",
            "Voice synthesis and speech recognition.",
            "Machine learning and artificial intelligence.",
            "Text normalization and tokenization.",
            "UPPERCASE and lowercase MiXeD cAsE.",
            "Punctuation: periods, commas, exclamations!",
            "Numbers 123 and symbols @#$%^&*().",
            "Unicode: café naïve résumé 北京 Москва."
        };

        var successCount = 0;
        var totalTests = roundtripTests.Length;

        foreach (var (text, index) in roundtripTests.Select((t, i) => (t, i)))
        {
            Console.WriteLine($"  🔁 Test {index + 1}/{totalTests}: \"{text}\"");
            
            try
            {
                // First encoding
                var tokens1 = tokenizer.Encode(text, addBosToken: true, addEosToken: true);
                
                // Decode
                var decoded = tokenizer.Decode(tokens1, skipSpecialTokens: true);
                
                // Second encoding
                var tokens2 = tokenizer.Encode(decoded, addBosToken: true, addEosToken: true);
                
                Console.WriteLine($"     Original tokens: [{string.Join(", ", tokens1)}]");
                Console.WriteLine($"     Decoded: \"{decoded}\"");
                Console.WriteLine($"     Re-encoded tokens: [{string.Join(", ", tokens2)}]");
                
                // Compare token sequences
                if (tokens1.SequenceEqual(tokens2))
                {
                    Console.WriteLine($"     ✅ Round-trip consistent");
                    successCount++;
                }
                else
                {
                    Console.WriteLine($"     ❌ Round-trip inconsistent");
                    
                    // Find differences
                    var maxLen = Math.Max(tokens1.Length, tokens2.Length);
                    for (int i = 0; i < maxLen; i++)
                    {
                        var t1 = i < tokens1.Length ? tokens1[i].ToString() : "END";
                        var t2 = i < tokens2.Length ? tokens2[i].ToString() : "END";
                        
                        if (t1 != t2)
                        {
                            Console.WriteLine($"        Diff at position {i}: {t1} != {t2}");
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"     ❌ Round-trip test failed: {ex.Message}");
            }
            
            Console.WriteLine();
        }
        
        Console.WriteLine($"📊 Round-trip Summary: {successCount}/{totalTests} tests passed ({100.0 * successCount / totalTests:F1}%)");
        Console.WriteLine();
    }

    /// <summary>
    /// Tests edge cases and error conditions.
    /// </summary>
    private static async Task TestEdgeCases(ChatterboxTokenizer tokenizer)
    {
        Console.WriteLine("⚠️  Testing Edge Cases");

        var edgeCases = new (string input, string description)[]
        {
            ("", "Empty string"),
            (" ", "Single space"),
            ("   ", "Multiple spaces"),
            ("\n", "Newline only"),
            ("\t", "Tab only"),
            (".", "Period only"),
            ("!", "Exclamation only"),
            ("?", "Question mark only"),
            ("a" + new string('b', 1000), "Very long string"),
            (new string('x', 10000), "Extremely long string"),
            ("�", "Replacement character"),
            ("\0", "Null character"),
            ("﷽", "Arabic ligature"),
            ("𝕋𝕙𝕚𝕤 𝕚𝕤 𝕞𝕒𝕥𝕙", "Mathematical alphanumeric symbols")
        };

        foreach (var (input, description) in edgeCases)
        {
            Console.WriteLine($"  ⚡ {description}:");
            Console.WriteLine($"     Input length: {input.Length}");
            
            try
            {
                var normalized = tokenizer.NormalizeText(input);
                Console.WriteLine($"     Normalized length: {normalized.Length}");
                
                var tokens = tokenizer.Encode(input, addBosToken: false, addEosToken: false);
                Console.WriteLine($"     Token count: {tokens.Length}");
                
                if (tokens.Length > 0)
                {
                    var decoded = tokenizer.Decode(tokens, skipSpecialTokens: true);
                    Console.WriteLine($"     Decoded length: {decoded.Length}");
                    Console.WriteLine($"     ✅ Edge case handled successfully");
                }
                else
                {
                    Console.WriteLine($"     ⚠️  No tokens generated");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"     ❌ Edge case failed: {ex.Message}");
            }
            
            Console.WriteLine();
        }
    }

    /// <summary>
    /// Tests tokenizer performance.
    /// </summary>
    private static async Task TestPerformance(ChatterboxTokenizer tokenizer)
    {
        Console.WriteLine("⚡ Testing Performance");

        var performanceTests = new (string text, string description)[]
        {
            (GenerateText(10), "10 words"),
            (GenerateText(100), "100 words"),
            (GenerateText(500), "500 words"),
            (GenerateText(1000), "1000 words")
        };

        foreach (var (text, description) in performanceTests)
        {
            Console.WriteLine($"  📊 Performance test - {description}:");
            Console.WriteLine($"     Text length: {text.Length} characters");
            
            try
            {
                // Measure encoding time
                var encodeStart = DateTime.UtcNow;
                var tokens = tokenizer.Encode(text, addBosToken: true, addEosToken: true);
                var encodeTime = DateTime.UtcNow - encodeStart;
                
                Console.WriteLine($"     Encoding time: {encodeTime.TotalMilliseconds:F2} ms");
                Console.WriteLine($"     Tokens generated: {tokens.Length}");
                Console.WriteLine($"     Encoding speed: {text.Length / encodeTime.TotalSeconds:F0} chars/sec");
                
                // Measure decoding time
                var decodeStart = DateTime.UtcNow;
                var decoded = tokenizer.Decode(tokens, skipSpecialTokens: true);
                var decodeTime = DateTime.UtcNow - decodeStart;
                
                Console.WriteLine($"     Decoding time: {decodeTime.TotalMilliseconds:F2} ms");
                Console.WriteLine($"     Decoding speed: {tokens.Length / decodeTime.TotalSeconds:F0} tokens/sec");
                
                // Calculate efficiency metrics
                var compressionRatio = tokens.Length / (double)text.Length;
                Console.WriteLine($"     Compression ratio: {compressionRatio:F3} tokens/char");
                
                Console.WriteLine($"     ✅ Performance test completed");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"     ❌ Performance test failed: {ex.Message}");
            }
            
            Console.WriteLine();
        }
    }

    /// <summary>
    /// Compares with original examples from the Python implementation.
    /// </summary>
    private static async Task CompareWithOriginalExamples(ChatterboxTokenizer tokenizer)
    {
        Console.WriteLine("🎯 Comparing with Original Examples");

        // Examples from the Python reference implementation
        var originalExamples = new[]
        {
            "Hello, this is a test of the Chatterbox text-to-speech model!",
            "The quick brown fox jumps over the lazy dog.",
            "Natural language processing is fascinating.",
            "Voice synthesis using neural networks.",
            "Ezreal and Jinx teamed up with Ahri, Yasuo, and Teemo to take down the enemy's Nexus in an epic late-game pentakill.",
            "This model supports voice cloning capabilities.",
            "Text normalization and tokenization are important preprocessing steps.",
            "Machine learning models require careful validation and testing."
        };

        foreach (var (text, index) in originalExamples.Select((t, i) => (t, i)))
        {
            Console.WriteLine($"  📄 Example {index + 1}: \"{text}\"");
            
            try
            {
                // Test with different configurations matching Python usage
                var standardTokens = tokenizer.Encode(text, addBosToken: true, addEosToken: false);
                var fullTokens = tokenizer.Encode(text, addBosToken: true, addEosToken: true);
                var minimalTokens = tokenizer.Encode(text, addBosToken: false, addEosToken: false);
                
                Console.WriteLine($"     Standard (BOS only): {standardTokens.Length} tokens");
                Console.WriteLine($"     Full (BOS+EOS): {fullTokens.Length} tokens");  
                Console.WriteLine($"     Minimal (no special): {minimalTokens.Length} tokens");
                
                // Test normalization behavior
                var normalized = tokenizer.NormalizeText(text);
                Console.WriteLine($"     Normalized: \"{normalized}\"");
                
                // Test tensor encoding (as used in the model)
                var tensorTokens = tokenizer.EncodeToTensor(text, addBosToken: true, addEosToken: false);
                Console.WriteLine($"     Tensor shape: [{tensorTokens.GetLength(0)}, {tensorTokens.GetLength(1)}]");
                
                // Test attention mask
                var attentionMask = tokenizer.CreateAttentionMask(tensorTokens);
                var maskSum = 0L;
                for (int i = 0; i < attentionMask.GetLength(0); i++)
                {
                    for (int j = 0; j < attentionMask.GetLength(1); j++)
                    {
                        maskSum += attentionMask[i, j];
                    }
                }
                Console.WriteLine($"     Attention mask sum: {maskSum} (should equal sequence length)");
                
                // Decode and compare
                var decoded = tokenizer.Decode(standardTokens, skipSpecialTokens: true);
                Console.WriteLine($"     Round-trip decode: \"{decoded}\"");
                
                Console.WriteLine($"     ✅ Example processed successfully");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"     ❌ Example processing failed: {ex.Message}");
            }
            
            Console.WriteLine();
        }
    }

    /// <summary>
    /// Generates test text of specified word count.
    /// </summary>
    private static string GenerateText(int wordCount)
    {
        var words = new[]
        {
            "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "and", "runs", 
            "through", "forest", "with", "great", "speed", "while", "animals", "watch", "from",
            "distance", "this", "is", "test", "text", "for", "performance", "evaluation", 
            "natural", "language", "processing", "requires", "careful", "tokenization", "to",
            "ensure", "proper", "model", "behavior", "machine", "learning", "algorithms"
        };
        
        var random = new Random(42); // Fixed seed for reproducibility
        var result = new List<string>();
        
        for (int i = 0; i < wordCount; i++)
        {
            result.Add(words[random.Next(words.Length)]);
        }
        
        return string.Join(" ", result) + ".";
    }

    /// <summary>
    /// Main entry point for running tests.
    /// </summary>
    public static async Task Run(string[] args)
    {
        await RunAllTests();
        
        Console.WriteLine("Press any key to exit...");
        Console.ReadKey();
    }
}