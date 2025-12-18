using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Config
{
    /// <summary>
    /// Configuration options for NeuCodec decoding.
    /// </summary>
    public class DecodingOptions
    {
        /// <summary>
        /// Number of parallel threads for ONNX inference. Default: Environment.ProcessorCount.
        /// </summary>
        public int IntraOpNumThreads { get; init; } = Environment.ProcessorCount;

        /// <summary>
        /// Number of threads for parallel execution. Default: 1.
        /// </summary>
        public int InterOpNumThreads { get; init; } = 1;

        /// <summary>
        /// Graph optimization level. Default: All.
        /// </summary>
        public GraphOptimizationLevel OptimizationLevel { get; init; } = GraphOptimizationLevel.ORT_ENABLE_ALL;

        /// <summary>
        /// Execution provider preference. Default: CUDA.
        /// </summary>
        public ExecutionProvider Provider { get; init; } = ExecutionProvider.CUDA;

        /// <summary>
        /// Default options optimized for balanced performance.
        /// </summary>
        public static DecodingOptions Default => new();

        /// <summary>
        /// Options optimized for maximum performance (uses all CPU cores).
        /// </summary>
        public static DecodingOptions HighPerformance => new()
        {
            IntraOpNumThreads = Environment.ProcessorCount,
            InterOpNumThreads = Math.Max(1, Environment.ProcessorCount / 4),
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
        };

        /// <summary>
        /// Options for low-latency processing (single-threaded).
        /// </summary>
        public static DecodingOptions LowLatency => new()
        {
            IntraOpNumThreads = 1,
            InterOpNumThreads = 1,
            OptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        };
    }
}