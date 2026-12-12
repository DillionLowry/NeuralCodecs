using System.Text.RegularExpressions;
using TorchSharp;
using static TorchSharp.torch;

namespace NeuralCodecs.Torch.Config.Dia;

/// <summary>
/// Converts Dia state dictionaries from SafeTensors key names to the PyTorch names DiaModel expects.
/// </summary>
public static class DiaStateDictConverter
{
    private static readonly Regex LayerIndexPattern = new Regex(@"\.layers\.(\d+)\.");
    private static readonly Regex EmbeddingIndexPattern = new Regex(@"embeddings\.(\d+)\.weight");

    /// <summary>
    /// Converts a state dictionary from SafeTensors format to PyTorch format.
    /// </summary>
    /// <param name="safeTensorsStateDict">State dictionary loaded from SafeTensors format</param>
    /// <param name="enableDebug">Enable debug logging to console</param>
    /// <returns>Converted state dictionary compatible with PyTorch DiaModel</returns>
    public static Dictionary<string, Tensor> ConvertFromSafeTensors(Dictionary<string, Tensor> safeTensorsStateDict, bool enableDebug = false)
    {
        var convertedDict = new Dictionary<string, Tensor>();
        var keyMappings = new List<(string original, string converted)>();
        
        foreach (var (key, tensor) in safeTensorsStateDict)
        {
            var convertedKey = ConvertSafeTensorKeyToPyTorch(key);
            if (!string.IsNullOrEmpty(convertedKey))
            {
                convertedDict[convertedKey] = tensor;
                if (enableDebug && key != convertedKey)
                {
                    keyMappings.Add((key, convertedKey));
                }
            }
            else if (enableDebug)
            {
                Console.WriteLine($"Skipped key: {key}");
            }
        }
        
        if (enableDebug && keyMappings.Count > 0)
        {
            Console.WriteLine("Key mappings applied:");
            foreach (var (original, converted) in keyMappings)
            {
                Console.WriteLine($"  {original} → {converted}");
            }
        }
        
        return convertedDict;
    }
    
    /// <summary>
    /// Converts a single SafeTensors key to PyTorch format.
    /// </summary>
    /// <param name="safeTensorKey">Key from SafeTensors format</param>
    /// <returns>Converted key for PyTorch format, or null if key should be skipped</returns>
    private static string? ConvertSafeTensorKeyToPyTorch(string safeTensorKey)
    {
        // Remove "model." prefix if present
        var key = safeTensorKey.StartsWith("model.") ? safeTensorKey[6..] : safeTensorKey;
        
        // Handle top-level logits_dense (this doesn't have model. prefix in safetensors)
        if (safeTensorKey.StartsWith("logits_dense."))
        {
            return "decoder." + safeTensorKey;
        }
        
        // Handle encoder paths
        if (key.StartsWith("encoder."))
        {
            return ConvertEncoderKey(key);
        }
        
        // Handle decoder paths  
        if (key.StartsWith("decoder."))
        {
            return ConvertDecoderKey(key);
        }
        
        // Return as-is for any unrecognized patterns
        return key;
    }
    
    /// <summary>
    /// Converts encoder keys from SafeTensors to PyTorch format.
    /// </summary>
    private static string ConvertEncoderKey(string key)
    {
        // SafeTensors: encoder.embedding.weight
        // PyTorch:    encoder.embedding.weight
        if (key == "encoder.embedding.weight")
        {
            return key; // No change needed
        }
        
        // SafeTensors: encoder.layers.N.post_sa_norm.weight  
        // PyTorch:    encoder.layers.N.post_sa_norm.weight
        if (key.Contains(".post_sa_norm.") || key.Contains(".pre_sa_norm."))
        {
            return key; // No change needed
        }
        
        // SafeTensors: encoder.layers.N.self_attention.{q,k,v,o}_proj.weight
        // PyTorch:    encoder.layers.N.self_attention.{q,k,v,o}_proj.weight  
        if (key.Contains(".self_attention."))
        {
            return key; // No change needed
        }
        
        // SafeTensors: encoder.layers.N.mlp.gate_up_proj.weight
        // PyTorch:    encoder.layers.N.mlp.wi_fused.weight
        if (key.Contains(".mlp.gate_up_proj."))
        {
            return key.Replace(".mlp.gate_up_proj.", ".mlp.wi_fused.");
        }
        
        // SafeTensors: encoder.layers.N.mlp.down_proj.weight
        // PyTorch:    encoder.layers.N.mlp.wo.weight
        if (key.Contains(".mlp.down_proj."))
        {
            return key.Replace(".mlp.down_proj.", ".mlp.wo.");
        }
        
        // SafeTensors: encoder.norm.weight
        // PyTorch:    encoder.norm.weight
        if (key == "encoder.norm.weight")
        {
            return key; // No change needed
        }
        
        return key;
    }
    
    /// <summary>
    /// Converts decoder keys from SafeTensors to PyTorch format.
    /// </summary>
    private static string ConvertDecoderKey(string key)
    {
        // SafeTensors: decoder.embeddings.embed.weight
        // PyTorch:    decoder.embeddings.0.weight, decoder.embeddings.1.weight, etc.
        if (key == "decoder.embeddings.embed.weight")
        {
            // This is a special case - SafeTensors has single embedding while PyTorch has multiple
            // We'll return the first embedding and handle others in a specialized method
            return "decoder.embeddings.0.weight";
        }
        
        // SafeTensors: decoder.layers.N.pre_sa_norm.weight, pre_ca_norm.weight, pre_mlp_norm.weight
        // PyTorch:    decoder.layers.N.pre_sa_norm.weight, pre_ca_norm.weight, pre_mlp_norm.weight
        if (key.Contains(".pre_sa_norm.") || key.Contains(".pre_ca_norm.") || key.Contains(".pre_mlp_norm."))
        {
            return key; // No change needed
        }
        
        // SafeTensors: decoder.layers.N.self_attention.{q,k,v,o}_proj.weight
        // PyTorch:    decoder.layers.N.self_attention.{q,k,v,o}_proj.weight
        if (key.Contains(".self_attention."))
        {
            return key; // No change needed
        }
        
        // SafeTensors: decoder.layers.N.cross_attention.{q,k,v,o}_proj.weight  
        // PyTorch:    decoder.layers.N.cross_attention.{q,k,v,o}_proj.weight
        if (key.Contains(".cross_attention."))
        {
            return key; // No change needed
        }
        
        // SafeTensors: decoder.layers.N.mlp.gate_up_proj.weight
        // PyTorch:    decoder.layers.N.mlp.wi_fused.weight
        if (key.Contains(".mlp.gate_up_proj."))
        {
            return key.Replace(".mlp.gate_up_proj.", ".mlp.wi_fused.");
        }
        
        // SafeTensors: decoder.layers.N.mlp.down_proj.weight
        // PyTorch:    decoder.layers.N.mlp.wo.weight
        if (key.Contains(".mlp.down_proj."))
        {
            return key.Replace(".mlp.down_proj.", ".mlp.wo.");
        }
        
        // SafeTensors: decoder.norm.weight
        // PyTorch:    decoder.norm.weight
        if (key == "decoder.norm.weight")
        {
            return key; // No change needed
        }
        
        // SafeTensors: decoder.logits_dense.weight (but this actually comes as top-level logits_dense.weight)
        // PyTorch:    decoder.logits_dense.weight
        if (key == "decoder.logits_dense.weight")
        {
            return key; // No change needed
        }
        
        return key;
    }
    
    /// <summary>
    /// Handles the special case of decoder embeddings where SafeTensors has a single embedding
    /// but PyTorch expects multiple numbered embeddings (0.weight, 1.weight, etc.).
    /// </summary>
    /// <param name="stateDict">The state dictionary being converted</param>
    /// <param name="embeddingTensor">The single embedding tensor from SafeTensors</param>
    /// <param name="numEmbeddings">Number of embedding layers expected in PyTorch format</param>
    public static void HandleDecoderEmbeddings(Dictionary<string, Tensor> stateDict, Tensor embeddingTensor, int numEmbeddings = 9)
    {
        // The SafeTensors format has a single embedding tensor that needs to be split
        // for the PyTorch format which expects multiple embedding tensors
        
        // Remove the single embedding if it was already added
        stateDict.Remove("decoder.embeddings.0.weight");
        
        // Check if the embedding tensor has the right shape to be split
        var tensorShape = embeddingTensor.shape;
        
        if (tensorShape.Length >= 2)
        {
            // Try to split the embedding tensor along the first dimension
            var splitSize = (int)tensorShape[0] / numEmbeddings;
            
            if (splitSize * numEmbeddings == tensorShape[0])
            {
                // Split the tensor evenly
                for (int i = 0; i < numEmbeddings; i++)
                {
                    var startIdx = i * splitSize;
                    var splitTensor = embeddingTensor.slice(0, startIdx, startIdx + splitSize, 1);
                    stateDict[$"decoder.embeddings.{i}.weight"] = splitTensor;
                }
            }
            else
            {
                // If we can't split evenly, use the same embedding for all
                // This is a fallback and may need model-specific adjustment
                for (int i = 0; i < numEmbeddings; i++)
                {
                    stateDict[$"decoder.embeddings.{i}.weight"] = embeddingTensor;
                }
            }
        }
        else
        {
            // Fallback: use the same embedding for all indices
            for (int i = 0; i < numEmbeddings; i++)
            {
                stateDict[$"decoder.embeddings.{i}.weight"] = embeddingTensor;
            }
        }
    }
    
    /// <summary>
    /// Validates that essential components are present in the converted state dictionary.
    /// </summary>
    /// <param name="stateDict">Converted state dictionary to validate</param>
    /// <returns>True if validation passes</returns>
    /// <exception cref="InvalidOperationException">Thrown when validation fails</exception>
    public static bool ValidateConvertedStateDict(Dictionary<string, Tensor> stateDict)
    {
        // Check for essential encoder components
        var hasEncoderEmbedding = stateDict.ContainsKey("encoder.embedding.weight");
        var hasEncoderNorm = stateDict.ContainsKey("encoder.norm.weight");
        var hasEncoderLayers = stateDict.Keys.Any(k => k.StartsWith("encoder.layers.") && k.Contains(".self_attention."));
        
        if (!hasEncoderEmbedding || !hasEncoderNorm || !hasEncoderLayers)
        {
            throw new InvalidOperationException(
                "Converted state dict missing essential encoder components");
        }
        
        // Check for essential decoder components
        var hasDecoderEmbeddings = stateDict.Keys.Any(k => k.StartsWith("decoder.embeddings.") && k.EndsWith(".weight"));
        var hasDecoderNorm = stateDict.ContainsKey("decoder.norm.weight");
        var hasDecoderLayers = stateDict.Keys.Any(k => k.StartsWith("decoder.layers.") && k.Contains(".self_attention."));
        var hasLogitsDense = stateDict.ContainsKey("decoder.logits_dense.weight");
        
        if (!hasDecoderEmbeddings || !hasDecoderNorm || !hasDecoderLayers || !hasLogitsDense)
        {
            throw new InvalidOperationException(
                "Converted state dict missing essential decoder components");
        }
        
        // Count layers to ensure reasonable architecture
        var encoderLayerCount = stateDict.Keys
            .Where(k => k.StartsWith("encoder.layers.") && k.Contains(".self_attention.q_proj.weight"))
            .Count();
            
        var decoderLayerCount = stateDict.Keys
            .Where(k => k.StartsWith("decoder.layers.") && k.Contains(".self_attention.q_proj.weight"))
            .Count();
        
        if (encoderLayerCount == 0 || decoderLayerCount == 0)
        {
            throw new InvalidOperationException(
                $"Invalid layer counts - Encoder: {encoderLayerCount}, Decoder: {decoderLayerCount}");
        }
        
        return true;
    }
    
    /// <summary>
    /// Provides a summary of the conversion process for debugging.
    /// </summary>
    /// <param name="originalKeys">Original SafeTensors keys</param>
    /// <param name="convertedKeys">Converted PyTorch keys</param>
    /// <returns>Conversion summary</returns>
    public static string GetConversionSummary(IEnumerable<string> originalKeys, IEnumerable<string> convertedKeys)
    {
        var originalCount = originalKeys.Count();
        var convertedCount = convertedKeys.Count();
        
        var summary = $"Conversion Summary:\n";
        summary += $"  Original keys: {originalCount}\n";
        summary += $"  Converted keys: {convertedCount}\n";
        summary += $"  Key transformations:\n";
        
        var transformations = new Dictionary<string, int>
        {
            ["model. prefix removed"] = originalKeys.Count(k => k.StartsWith("model.")),
            ["MLP gate_up_proj → wi_fused"] = originalKeys.Count(k => k.Contains(".mlp.gate_up_proj.")),
            ["MLP down_proj → wo"] = originalKeys.Count(k => k.Contains(".mlp.down_proj.")),
            ["Decoder embeddings unified"] = originalKeys.Count(k => k.Contains("decoder.embeddings.embed.weight")),
            ["Top-level logits_dense"] = originalKeys.Count(k => k.StartsWith("logits_dense."))
        };
        
        foreach (var (transform, count) in transformations)
        {
            if (count > 0)
            {
                summary += $"    {transform}: {count}\n";
            }
        }
        
        return summary;
    }
}