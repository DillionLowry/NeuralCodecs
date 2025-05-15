using Microsoft.ML.OnnxRuntime;
using System.Diagnostics;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Represents performance metrics for a specific operation.
    /// </summary>
    public record OperationMetrics
    {
        /// <summary>
        /// Gets the name of the operation.
        /// </summary>
        public string OperationName { get; init; } = string.Empty;

        /// <summary>
        /// Gets the total execution time.
        /// </summary>
        public TimeSpan ExecutionTime { get; init; }

        /// <summary>
        /// Gets the number of times this operation was executed.
        /// </summary>
        public int ExecutionCount { get; init; }

        /// <summary>
        /// Gets the average execution time per operation.
        /// </summary>
        public TimeSpan AverageExecutionTime => ExecutionCount > 0 ? TimeSpan.FromTicks(ExecutionTime.Ticks / ExecutionCount) : TimeSpan.Zero;

        /// <summary>
        /// Gets the minimum execution time recorded.
        /// </summary>
        public TimeSpan MinExecutionTime { get; init; }

        /// <summary>
        /// Gets the maximum execution time recorded.
        /// </summary>
        public TimeSpan MaxExecutionTime { get; init; }

        /// <summary>
        /// Gets the memory usage in bytes (if available).
        /// </summary>
        public long MemoryUsageBytes { get; init; }
    }

    /// <summary>
    /// Provides performance profiling capabilities for ONNX model inference operations.
    /// </summary>
    public class OnnxPerformanceProfiler : IDisposable
    {
        private readonly Dictionary<string, List<TimeSpan>> _executionTimes = new();
        private readonly Dictionary<string, long> _memoryUsage = new();
        private readonly object _lock = new();
        private readonly Stopwatch _globalStopwatch = Stopwatch.StartNew();
        private bool _disposed = false;
        private bool _isProfilingEnabled = true;

        /// <summary>
        /// Gets or sets whether profiling is currently enabled.
        /// </summary>
        public bool IsProfilingEnabled
        {
            get => _isProfilingEnabled;
            set => _isProfilingEnabled = value;
        }

        /// <summary>
        /// Gets or sets whether detailed timing information should be collected.
        /// </summary>
        public bool DetailedTimingEnabled { get; set; } = true;

        /// <summary>
        /// Gets or sets whether memory usage should be tracked.
        /// </summary>
        public bool MemoryTrackingEnabled { get; set; } = false;

        /// <summary>
        /// Starts profiling for the specified inference session.
        /// </summary>
        /// <param name="session">The inference session to profile.</param>
        public void StartProfiling(InferenceSession session)
        {
            if (!_isProfilingEnabled || session == null)
                return;

            // Enable profiling on the session if it supports it
            // Note: ONNX Runtime profiling may require specific build configurations
        }

        /// <summary>
        /// Records the execution time for a specific operation.
        /// </summary>
        /// <param name="operationName">The name of the operation.</param>
        /// <param name="executionTime">The execution time to record.</param>
        public void RecordExecutionTime(string operationName, TimeSpan executionTime)
        {
            if (!_isProfilingEnabled)
                return;

            lock (_lock)
            {
                if (!_executionTimes.ContainsKey(operationName))
                {
                    _executionTimes[operationName] = new List<TimeSpan>();
                }
                _executionTimes[operationName].Add(executionTime);
            }
        }

        /// <summary>
        /// Records memory usage for a specific operation.
        /// </summary>
        /// <param name="operationName">The name of the operation.</param>
        /// <param name="memoryBytes">The memory usage in bytes.</param>
        public void RecordMemoryUsage(string operationName, long memoryBytes)
        {
            if (!_isProfilingEnabled || !MemoryTrackingEnabled)
                return;

            lock (_lock)
            {
                _memoryUsage[operationName] = memoryBytes;
            }
        }

        /// <summary>
        /// Profiles a single inference operation and returns the execution time.
        /// </summary>
        /// <param name="session">The inference session to profile.</param>
        /// <param name="inputs">The input tensors for inference.</param>
        /// <param name="operationName">The name of the operation for tracking.</param>
        /// <returns>A tuple containing the inference results and execution time.</returns>
        public (IDisposableReadOnlyCollection<DisposableNamedOnnxValue> Results, TimeSpan ExecutionTime) ProfileInference(
            InferenceSession session, IReadOnlyCollection<NamedOnnxValue> inputs, string operationName = "inference")
        {
            if (!_isProfilingEnabled)
            {
                var results = session.Run(inputs);
                return (results, TimeSpan.Zero);
            }

            var stopwatch = Stopwatch.StartNew();
            var memoryBefore = MemoryTrackingEnabled ? GC.GetTotalMemory(false) : 0;

            var inferenceResults = session.Run(inputs);

            stopwatch.Stop();
            var executionTime = stopwatch.Elapsed;

            if (MemoryTrackingEnabled)
            {
                var memoryAfter = GC.GetTotalMemory(false);
                var memoryDelta = memoryAfter - memoryBefore;
                RecordMemoryUsage(operationName, memoryDelta);
            }

            RecordExecutionTime(operationName, executionTime);

            return (inferenceResults, executionTime);
        }

        /// <summary>
        /// Profiles an asynchronous inference operation.
        /// </summary>
        /// <param name="session">The inference session to profile.</param>
        /// <param name="inputs">The input tensors for inference.</param>
        /// <param name="operationName">The name of the operation for tracking.</param>
        /// <returns>A task containing the inference results and execution time.</returns>
        public async Task<(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> Results, TimeSpan ExecutionTime)> ProfileInferenceAsync(
            InferenceSession session, IReadOnlyCollection<NamedOnnxValue> inputs, string operationName = "async_inference")
        {
            return await Task.Run(() => ProfileInference(session, inputs, operationName));
        }

        /// <summary>
        /// Gets the execution time for a specific operation.
        /// </summary>
        /// <param name="operationName">The name of the operation.</param>
        /// <returns>The total execution time for the operation.</returns>
        public TimeSpan GetInferenceTime(string operationName)
        {
            lock (_lock)
            {
                if (_executionTimes.TryGetValue(operationName, out var times))
                {
                    return TimeSpan.FromTicks(times.Sum(t => t.Ticks));
                }
                return TimeSpan.Zero;
            }
        }

        /// <summary>
        /// Gets the average execution time for a specific operation.
        /// </summary>
        /// <param name="operationName">The name of the operation.</param>
        /// <returns>The average execution time for the operation.</returns>
        public TimeSpan GetAverageInferenceTime(string operationName)
        {
            lock (_lock)
            {
                if (_executionTimes.TryGetValue(operationName, out var times) && times.Count > 0)
                {
                    return TimeSpan.FromTicks(times.Sum(t => t.Ticks) / times.Count);
                }
                return TimeSpan.Zero;
            }
        }

        /// <summary>
        /// Gets comprehensive performance results for all tracked operations.
        /// </summary>
        /// <returns>A dictionary of operation metrics keyed by operation name.</returns>
        public Dictionary<string, OperationMetrics> GetResults()
        {
            lock (_lock)
            {
                var results = new Dictionary<string, OperationMetrics>();

                foreach (var kvp in _executionTimes)
                {
                    var operationName = kvp.Key;
                    var times = kvp.Value;

                    if (times.Count == 0) continue;

                    var totalTime = TimeSpan.FromTicks(times.Sum(t => t.Ticks));
                    var minTime = times.Min();
                    var maxTime = times.Max();
                    var memoryUsage = _memoryUsage.TryGetValue(operationName, out var memory) ? memory : 0;

                    results[operationName] = new OperationMetrics
                    {
                        OperationName = operationName,
                        ExecutionTime = totalTime,
                        ExecutionCount = times.Count,
                        MinExecutionTime = minTime,
                        MaxExecutionTime = maxTime,
                        MemoryUsageBytes = memoryUsage
                    };
                }

                return results;
            }
        }

        /// <summary>
        /// Gets performance statistics as a formatted string.
        /// </summary>
        /// <returns>A formatted string containing performance statistics.</returns>
        public string GetFormattedResults()
        {
            var results = GetResults();
            if (results.Count == 0)
            {
                return "No performance data available.";
            }

            var report = new System.Text.StringBuilder();
            report.AppendLine("=== ONNX Performance Profile Results ===");
            report.AppendLine($"Total profiling time: {_globalStopwatch.Elapsed:mm\\:ss\\.fff}");
            report.AppendLine();

            foreach (var kvp in results.OrderByDescending(r => r.Value.ExecutionTime))
            {
                var metrics = kvp.Value;
                report.AppendLine($"Operation: {metrics.OperationName}");
                report.AppendLine($"  Total Time:    {metrics.ExecutionTime.TotalMilliseconds:F3} ms");
                report.AppendLine($"  Executions:    {metrics.ExecutionCount}");
                report.AppendLine($"  Average Time:  {metrics.AverageExecutionTime.TotalMilliseconds:F3} ms");
                report.AppendLine($"  Min Time:      {metrics.MinExecutionTime.TotalMilliseconds:F3} ms");
                report.AppendLine($"  Max Time:      {metrics.MaxExecutionTime.TotalMilliseconds:F3} ms");
                
                if (MemoryTrackingEnabled && metrics.MemoryUsageBytes > 0)
                {
                    report.AppendLine($"  Memory Usage:  {metrics.MemoryUsageBytes / 1024.0 / 1024.0:F2} MB");
                }
                report.AppendLine();
            }

            return report.ToString();
        }

        /// <summary>
        /// Exports performance results to a CSV file.
        /// </summary>
        /// <param name="filePath">The path to save the CSV file.</param>
        public void ExportToCsv(string filePath)
        {
            var results = GetResults();
            using var writer = new StreamWriter(filePath);
            
            // Write header
            writer.WriteLine("OperationName,TotalTimeMs,ExecutionCount,AverageTimeMs,MinTimeMs,MaxTimeMs,MemoryUsageBytes");
            
            // Write data
            foreach (var kvp in results)
            {
                var metrics = kvp.Value;
                writer.WriteLine($"{metrics.OperationName}," +
                               $"{metrics.ExecutionTime.TotalMilliseconds:F3}," +
                               $"{metrics.ExecutionCount}," +
                               $"{metrics.AverageExecutionTime.TotalMilliseconds:F3}," +
                               $"{metrics.MinExecutionTime.TotalMilliseconds:F3}," +
                               $"{metrics.MaxExecutionTime.TotalMilliseconds:F3}," +
                               $"{metrics.MemoryUsageBytes}");
            }
        }

        /// <summary>
        /// Clears all collected performance data.
        /// </summary>
        public void Reset()
        {
            lock (_lock)
            {
                _executionTimes.Clear();
                _memoryUsage.Clear();
                _globalStopwatch.Restart();
            }
        }

        /// <summary>
        /// Creates a profiling scope that automatically measures execution time.
        /// </summary>
        /// <param name="operationName">The name of the operation to profile.</param>
        /// <returns>A disposable profiling scope.</returns>
        public ProfilingScope CreateScope(string operationName)
        {
            return new ProfilingScope(this, operationName);
        }

        /// <summary>
        /// Disposes the profiler and clears all data.
        /// </summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                _globalStopwatch.Stop();
                _executionTimes.Clear();
                _memoryUsage.Clear();
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }
    }

    /// <summary>
    /// Provides automatic timing for code blocks using the using statement.
    /// </summary>
    public class ProfilingScope : IDisposable
    {
        private readonly OnnxPerformanceProfiler _profiler;
        private readonly string _operationName;
        private readonly Stopwatch _stopwatch;
        private readonly long _memoryBefore;
        private bool _disposed = false;

        /// <summary>
        /// Initializes a new instance of the <see cref="ProfilingScope"/> class.
        /// </summary>
        /// <param name="profiler">The profiler to report results to.</param>
        /// <param name="operationName">The name of the operation being profiled.</param>
        internal ProfilingScope(OnnxPerformanceProfiler profiler, string operationName)
        {
            _profiler = profiler;
            _operationName = operationName;
            _memoryBefore = _profiler.MemoryTrackingEnabled ? GC.GetTotalMemory(false) : 0;
            _stopwatch = Stopwatch.StartNew();
        }

        /// <summary>
        /// Disposes the scope and records the execution time.
        /// </summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                _stopwatch.Stop();
                _profiler.RecordExecutionTime(_operationName, _stopwatch.Elapsed);

                if (_profiler.MemoryTrackingEnabled)
                {
                    var memoryAfter = GC.GetTotalMemory(false);
                    var memoryDelta = memoryAfter - _memoryBefore;
                    _profiler.RecordMemoryUsage(_operationName, memoryDelta);
                }

                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }
    }
}
