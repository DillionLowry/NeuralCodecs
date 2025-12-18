using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using NeuralCodecs.Onnx.Utils;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;

namespace NeuralCodecs.Onnx.Examples;

/// <summary>
/// Examples demonstrating high-performance patterns using OrtValue operations and IO Binding.
/// These patterns are essential for low-latency, high-throughput audio codec inference.
/// </summary>
public static class OrtValueIoBindingExamples
{
    /// <summary>
    /// Example 1: Basic OrtValue creation with zero-copy from existing arrays
    /// </summary>
    public static void Example1_ZeroCopyTensorCreation()
    {
        Console.WriteLine("=== Example 1: Zero-Copy Tensor Creation ===\n");

        // Traditional way (copies data)
        float[] audioData = new float[16000]; // 1 second at 16kHz
        for (int i = 0; i < audioData.Length; i++)
            audioData[i] = MathF.Sin(2 * MathF.PI * 440 * i / 16000); // 440Hz tone

        // Create OrtValue with zero-copy - data is pinned, not copied
        using var ortValue = OrtValueUtils.CreateTensorFromArray(audioData, new long[] { 1, audioData.Length });

        Console.WriteLine($"Created tensor with shape: [{string.Join(", ", ortValue.GetTensorShape())}]");
        Console.WriteLine($"Element type: {ortValue.GetElementType()}");
        Console.WriteLine($"Data is pinned, no copy made!\n");
    }

    /// <summary>
    /// Example 2: Using ArrayPool with OrtValue for zero-allocation patterns
    /// </summary>
    public static void Example2_PooledTensorCreation()
    {
        Console.WriteLine("=== Example 2: Pooled Tensor with ArrayPool ===\n");

        var pool = ArrayPool<float>.Shared;
        var shape = new long[] { 1, 1024 };

        // Rent from pool and create OrtValue - buffer auto-returned on disposal
        using (var pooledOrtValue = OrtValueUtils.CreatePooledTensor(pool, 1024, shape))
        {
            // Access the underlying OrtValue
            var ortValue = pooledOrtValue.Value;
            
            // Fill with data using mutable span
            var span = ortValue.GetTensorMutableDataAsSpan<float>();
            for (int i = 0; i < span.Length; i++)
                span[i] = i * 0.01f;

            Console.WriteLine($"Created pooled tensor, buffer rented from ArrayPool");
            Console.WriteLine($"First 10 values: {string.Join(", ", span.Slice(0, 10).ToArray())}");
        }
        // Buffer automatically returned to pool here

        Console.WriteLine("Buffer returned to pool automatically\n");
    }

    /// <summary>
    /// Example 3: OrtValue pool for reusing tensors across multiple inferences
    /// </summary>
    public static void Example3_OrtValuePooling()
    {
        Console.WriteLine("=== Example 3: OrtValue Pooling for Repeated Inference ===\n");

        var shape = new long[] { 1, 512 };
        using var pool = new OrtValuePool<float>(shape, maxPoolSize: 8);

        // Simulate multiple inference calls
        for (int call = 0; call < 10; call++)
        {
            using var ortValue = pool.RentScoped();
            
            // Fill with input data
            var span = ortValue.Span;
            span.Fill(call * 1.0f);

            Console.WriteLine($"Inference {call}: Rented tensor, filled with {span[0]}");
            
            // Do inference here...
            
        } // OrtValue automatically returned to pool

        var (available, total) = pool.GetStats();
        Console.WriteLine($"\nPool stats: {available} available, {total} total allocated");
        Console.WriteLine($"Only {total} allocations for 10 inference calls!\n");
    }

    /// <summary>
    /// Example 4: Reusable IO Binding for fixed-shape models (best performance)
    /// </summary>
    public static void Example4_ReusableIoBinding(InferenceSession session)
    {
        Console.WriteLine("=== Example 4: Reusable IO Binding ===\n");

        // Assume session is a codec encoder with input "audio" (1, 16000) and output "codes" (1, 8, 100)
        using var binding = new ReusableIoBinding(session);

        // Allocate buffers once
        var inputBuffer = binding.AllocateInput<float>("audio", new long[] { 1, 16000 });
        var outputBuffer = binding.AllocateOutput<long>("codes", new long[] { 1, 8, 100 });

        // Process multiple audio chunks
        for (int chunk = 0; chunk < 100; chunk++)
        {
            // Fill input buffer (zero-copy)
            var inputData = GenerateAudioChunk(chunk);
            binding.SetInputData("audio", inputData);

            // Run inference
            binding.UpdateAndRun();

            // Read output (zero-copy)
            var outputData = binding.GetOutputData<long>("codes");
            
            Console.WriteLine($"Processed chunk {chunk}, output shape: {outputData.Length}");
        }

        var (inputCount, outputCount) = binding.GetBufferStats();
        Console.WriteLine($"\nUsed {inputCount} input buffers, {outputCount} output buffers");
        Console.WriteLine("Buffers reused across all 100 inferences - zero allocation!\n");
    }

    /// <summary>
    /// Example 5: Model chaining for encoder-decoder architectures
    /// </summary>
    public static void Example5_ModelChaining(InferenceSession encoder, InferenceSession decoder)
    {
        Console.WriteLine("=== Example 5: Model Chaining (Encoder -> Decoder) ===\n");

        using var chain = new ModelChain();
        chain.AddStage(encoder, "encoder");
        chain.AddStage(decoder, "decoder");

        // Create input for encoder
        var audioInput = new float[16000];
        using var inputOrtValue = OrtValueUtils.CreateTensorFromArray(audioInput, new long[] { 1, 16000 });

        var inputs = new Dictionary<string, OrtValue>
        {
            { "audio", inputOrtValue }
        };

        // Run entire chain - encoder output automatically fed to decoder
        using var finalOutputs = chain.Run(inputs);

        Console.WriteLine($"Chain executed: encoder -> decoder");
        Console.WriteLine($"Final output count: {finalOutputs.Count}");
        Console.WriteLine("No intermediate copies - outputs piped directly between models!\n");
    }

    /// <summary>
    /// Example 6: Manual IO Binding for advanced control
    /// </summary>
    public static void Example6_ManualIoBinding(InferenceSession session)
    {
        Console.WriteLine("=== Example 6: Manual IO Binding ===\n");

        // Create input tensors
        var audioData = new float[16000];
        using var audioOrtValue = OrtValueUtils.CreateTensorFromArray(audioData, new long[] { 1, 16000 });

        var inputs = new Dictionary<string, OrtValue>
        {
            { "audio", audioOrtValue }
        };

        // Create IO binding
        using var ioBinding = IoBindingUtils.CreateBinding(session, inputs, session.OutputNames);

        // Run inference
        using var runOptions = new RunOptions();
        using var outputs = IoBindingUtils.RunWithBinding(session, ioBinding, runOptions);

        Console.WriteLine($"Manual binding executed, output count: {outputs.Count}");
        
        // Get outputs as dictionary (use the safe copy version for demonstration)
        var outputDict = IoBindingUtils.GetOutputDictCopy(session, ioBinding);
        foreach (var (name, (type, shape, data)) in outputDict)
        {
            Console.WriteLine($"  Output '{name}': type={type}, shape [{string.Join(", ", shape)}]");
        }
        Console.WriteLine();
    }

    /// <summary>
    /// Example 7: Pre-allocated output buffers for zero-allocation inference
    /// </summary>
    public static void Example7_PreallocatedOutputs(InferenceSession session)
    {
        Console.WriteLine("=== Example 7: Pre-allocated Output Buffers ===\n");

        // Pre-allocate output buffers based on known output shape
        var outputData = new long[8 * 100]; // 8 codebooks, 100 frames
        using var outputOrtValue = OrtValueUtils.CreateTensorFromArray(outputData, new long[] { 1, 8, 100 });

        var outputs = new Dictionary<string, OrtValue>
        {
            { "codes", outputOrtValue }
        };

        // Run multiple inferences with same output buffer
        for (int i = 0; i < 10; i++)
        {
            var audioData = new float[16000];
            using var audioOrtValue = OrtValueUtils.CreateTensorFromArray(audioData, new long[] { 1, 16000 });

            var inputs = new Dictionary<string, OrtValue>
            {
                { "audio", audioOrtValue }
            };

            using var ioBinding = IoBindingUtils.CreateBindingWithOutputs(session, inputs, outputs);
            using var runOptions = new RunOptions();
            session.RunWithBinding(runOptions, ioBinding);

            // Output is written directly to outputData array - no copy!
            Console.WriteLine($"Inference {i}: Output written to pre-allocated buffer");
        }

        Console.WriteLine("Zero allocations for output across all inferences!\n");
    }

    /// <summary>
    /// Example 8: Comparing performance - traditional vs OrtValue patterns
    /// </summary>
    public static void Example8_PerformanceComparison(InferenceSession session)
    {
        Console.WriteLine("=== Example 8: Performance Comparison ===\n");

        var audioData = new float[16000];
        var iterations = 100;

        // Traditional approach (creates NamedOnnxValue, copies data)
        var sw = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < iterations; i++)
        {
            DenseTensor<float> tensor = new DenseTensor<float>(audioData, new[] { 1, 16000 });
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("audio", tensor)
            };
            using var outputs = session.Run(inputs);
        }
        sw.Stop();
        var traditionalMs = sw.ElapsedMilliseconds;

        // OrtValue approach (zero-copy, reusable IO binding)
        using var binding = new ReusableIoBinding(session);
        binding.AllocateInput<float>("audio", new long[] { 1, 16000 });
        binding.AllocateOutput<long>("codes", new long[] { 1, 8, 100 });

        sw.Restart();
        for (int i = 0; i < iterations; i++)
        {
            binding.SetInputData<float>("audio", audioData.AsSpan<float>());
            binding.UpdateAndRun();
            var _ = binding.GetOutputData<long>("codes");
        }
        sw.Stop();
        var ortValueMs = sw.ElapsedMilliseconds;

        Console.WriteLine($"Traditional approach: {traditionalMs}ms for {iterations} iterations");
        Console.WriteLine($"OrtValue + IO Binding: {ortValueMs}ms for {iterations} iterations");
        Console.WriteLine($"Speedup: {(double)traditionalMs / ortValueMs:F2}x faster");
        Console.WriteLine($"Improvement: {100 * (1 - (double)ortValueMs / traditionalMs):F1}% reduction in latency\n");
    }

    /// <summary>
    /// Example 9: Tensor validation and shape checking
    /// </summary>
    public static void Example9_TensorValidation()
    {
        Console.WriteLine("=== Example 9: Tensor Validation ===\n");

        var data = new float[1024];
        using var ortValue = OrtValueUtils.CreateTensorFromArray(data, new long[] { 1, 1024 });

        // Validate shape and type
        try
        {
            ortValue.ValidateTensor(new long[] { 1, 1024 }, TensorElementType.Float);
            Console.WriteLine("✓ Tensor validation passed");
        }
        catch (InvalidOperationException ex)
        {
            Console.WriteLine($"✗ Tensor validation failed: {ex.Message}");
        }

        // This will fail
        try
        {
            ortValue.ValidateTensor(new long[] { 1, 2048 }, TensorElementType.Float);
            Console.WriteLine("✓ Tensor validation passed");
        }
        catch (InvalidOperationException ex)
        {
            Console.WriteLine($"✗ Tensor validation failed: {ex.Message}");
        }

        Console.WriteLine();
    }

    /// <summary>
    /// Example 10: Complete audio codec pipeline with all optimizations
    /// </summary>
    public static void Example10_OptimizedCodecPipeline(InferenceSession encoder, InferenceSession decoder)
    {
        Console.WriteLine("=== Example 10: Optimized Audio Codec Pipeline ===\n");

        // Setup reusable buffers
        using var encoderBinding = new ReusableIoBinding(encoder);
        using var decoderBinding = new ReusableIoBinding(decoder);

        encoderBinding.AllocateInput<float>("audio", new long[] { 1, 16000 });
        encoderBinding.AllocateOutput<long>("codes", new long[] { 1, 8, 100 });
        
        decoderBinding.AllocateInput<long>("codes", new long[] { 1, 8, 100 });
        decoderBinding.AllocateOutput<float>("audio", new long[] { 1, 16000 });

        // Process 100 audio chunks
        var totalSamples = 0L;
        var sw = System.Diagnostics.Stopwatch.StartNew();

        for (int chunk = 0; chunk < 100; chunk++)
        {
            // Encode
            var inputAudio = GenerateAudioChunk(chunk);
            encoderBinding.SetInputData("audio", inputAudio);
            encoderBinding.UpdateAndRun();
            var codes = encoderBinding.GetOutputData<long>("codes");

            // Decode (codes from encoder go directly to decoder)
            decoderBinding.SetInputData("codes", codes);
            decoderBinding.UpdateAndRun();
            var reconstructedAudio = decoderBinding.GetOutputData<float>("audio");

            totalSamples += reconstructedAudio.Length;
        }

        sw.Stop();
        var rtf = (double)totalSamples / 16000.0 / (sw.ElapsedMilliseconds / 1000.0);

        Console.WriteLine($"Processed 100 chunks in {sw.ElapsedMilliseconds}ms");
        Console.WriteLine($"Real-time factor: {rtf:F2}x");
        Console.WriteLine($"Throughput: {totalSamples / (sw.ElapsedMilliseconds / 1000.0):F0} samples/sec");
        Console.WriteLine("Zero-copy operations throughout entire pipeline!\n");
    }

    // Helper methods
    private static ReadOnlySpan<float> GenerateAudioChunk(int seed)
    {
        var data = new float[16000];
        var random = new Random(seed);
        for (int i = 0; i < data.Length; i++)
            data[i] = (float)(random.NextDouble() * 2 - 1);
        return data;
    }
}

/// <summary>
/// Best practices and recommendations for using OrtValue and IO Binding
/// </summary>
public static class BestPractices
{
    /*
     * PERFORMANCE TIPS:
     * 
     * 1. REUSE BUFFERS: Create OrtValue instances once and reuse them across multiple
     *    inference calls. This eliminates allocation overhead.
     * 
     * 2. USE IO BINDING: For fixed-shape models, pre-allocate input/output buffers
     *    and use IO binding. This provides the best performance.
     * 
     * 3. PREFER ORTVALUE OVER NAMEONNXVALUE: OrtValue provides zero-copy access and
     *    better control over memory. NamedOnnxValue creates additional overhead.
     * 
     * 4. PIN MANAGED ARRAYS: Use CreateTensorValueFromMemory to pin managed arrays
     *    instead of copying data. The array must remain alive while OrtValue exists.
     * 
     * 5. USE ARRAYPOOL: For temporary buffers, rent from ArrayPool<T> to reduce GC
     *    pressure. Use PooledOrtValue for automatic return to pool.
     * 
     * 6. BATCH WHEN POSSIBLE: Process multiple inputs in a single batch rather than
     *    individual inference calls. This amortizes overhead.
     * 
     * 7. WARM UP THE MODEL: Run a dummy inference first to JIT compile and allocate
     *    internal caches. Exclude this from performance measurements.
     * 
     * 8. VALIDATE TENSORS: Use ValidateTensor to catch shape mismatches early rather
     *    than cryptic native errors from ONNX Runtime.
     * 
     * 9. DISPOSE PROPERLY: All OrtValue, OrtIoBinding, and related objects are
     *    IDisposable. Use 'using' statements to ensure proper cleanup.
     * 
     * 10. PROFILE FIRST: Use RunOptions with profiling enabled to identify bottlenecks
     *     before optimizing. The actual model inference may dominate any overhead.
     * 
     * 
     * AUDIO CODEC SPECIFIC:
     * 
     * - For real-time streaming, use ReusableIoBinding with pre-allocated buffers
     * - For batch processing, use OrtValuePool to reuse tensors across files
     * - Chain encoder-decoder models with ModelChain to avoid intermediate copies
     * - Use GetTensorMutableDataAsSpan for in-place audio preprocessing
     * - Consider frame alignment when pre-allocating output buffers
     * 
     * 
     * MEMORY PATTERNS:
     * 
     * Short-lived tensors:  Use stack allocation or ArrayPool
     * Long-lived tensors:   Use OrtValuePool for reuse
     * Fixed shapes:         Use ReusableIoBinding
     * Dynamic shapes:       Create OrtValue per inference, dispose after
     * 
     * 
     * GPU CONSIDERATIONS:
     * 
     * - Use BindOutputToDevice to keep data on GPU between model stages
     * - Minimize CPU-GPU transfers by chaining models with IO binding
     * - Pre-allocate GPU buffers when possible
     * - Consider memory info (CPU/GPU) when creating bindings
     */
}
