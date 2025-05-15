using Microsoft.ML.OnnxRuntime;
using System.Collections.Concurrent;

namespace NeuralCodecs.Onnx
{
    /// <summary>
    /// Represents a stage in an ONNX model pipeline.
    /// </summary>
    public record PipelineStage
    {
        /// <summary>
        /// Gets the name of the pipeline stage.
        /// </summary>
        public string Name { get; init; } = string.Empty;

        /// <summary>
        /// Gets the inference session for this stage.
        /// </summary>
        public InferenceSession Session { get; init; } = null!;

        /// <summary>
        /// Gets the input tensor names for this stage.
        /// </summary>
        public string[] InputNames { get; init; } = Array.Empty<string>();

        /// <summary>
        /// Gets the output tensor names for this stage.
        /// </summary>
        public string[] OutputNames { get; init; } = Array.Empty<string>();

        /// <summary>
        /// Gets the mappings from stage outputs to next stage inputs.
        /// Key: output name, Value: next stage input name
        /// </summary>
        public Dictionary<string, string> OutputMappings { get; init; } = new();

        /// <summary>
        /// Gets whether this stage can run in parallel with others.
        /// </summary>
        public bool CanRunInParallel { get; init; } = false;
    }

    /// <summary>
    /// Provides functionality for chaining multiple ONNX models together in a pipeline.
    /// Supports sequential and parallel execution of model stages.
    /// </summary>
    public class OnnxModelPipeline : IDisposable
    {
        private readonly List<PipelineStage> _stages = new();
        private readonly Dictionary<string, int> _stageIndices = new();
        private bool _disposed = false;

        /// <summary>
        /// Gets the number of stages in the pipeline.
        /// </summary>
        public int StageCount => _stages.Count;

        /// <summary>
        /// Gets the names of all stages in the pipeline.
        /// </summary>
        public IReadOnlyList<string> StageNames => _stages.Select(s => s.Name).ToList();

        /// <summary>
        /// Adds a stage to the pipeline.
        /// </summary>
        /// <param name="name">The name of the stage.</param>
        /// <param name="session">The inference session for this stage.</param>
        /// <param name="inputNames">The input tensor names for this stage.</param>
        /// <param name="outputNames">The output tensor names for this stage.</param>
        /// <param name="canRunInParallel">Whether this stage can run in parallel with others.</param>
        public void AddStage(string name, InferenceSession session, string[] inputNames, string[] outputNames, bool canRunInParallel = false)
        {
            if (_stageIndices.ContainsKey(name))
                throw new ArgumentException($"Stage with name '{name}' already exists.");

            var stage = new PipelineStage
            {
                Name = name,
                Session = session,
                InputNames = inputNames,
                OutputNames = outputNames,
                CanRunInParallel = canRunInParallel
            };

            _stages.Add(stage);
            _stageIndices[name] = _stages.Count - 1;
        }

        /// <summary>
        /// Adds a stage with automatic input/output name detection.
        /// </summary>
        /// <param name="name">The name of the stage.</param>
        /// <param name="session">The inference session for this stage.</param>
        /// <param name="canRunInParallel">Whether this stage can run in parallel with others.</param>
        public void AddStage(string name, InferenceSession session, bool canRunInParallel = false)
        {
            var inputNames = session.InputMetadata.Keys.ToArray();
            var outputNames = session.OutputMetadata.Keys.ToArray();
            AddStage(name, session, inputNames, outputNames, canRunInParallel);
        }

        /// <summary>
        /// Sets output mappings for a stage to define how outputs connect to next stage inputs.
        /// </summary>
        /// <param name="stageName">The name of the stage.</param>
        /// <param name="outputMappings">Dictionary mapping output names to next stage input names.</param>
        public void SetOutputMappings(string stageName, Dictionary<string, string> outputMappings)
        {
            if (!_stageIndices.TryGetValue(stageName, out var index))
                throw new ArgumentException($"Stage '{stageName}' not found.");

            var stage = _stages[index];
            _stages[index] = stage with { OutputMappings = outputMappings };
        }

        /// <summary>
        /// Executes the entire pipeline with the provided inputs.
        /// </summary>
        /// <param name="inputs">Dictionary of input tensor names to OrtValue tensors.</param>
        /// <returns>Dictionary of final output tensor names to OrtValue tensors.</returns>
        public Dictionary<string, OrtValue> ExecutePipeline(Dictionary<string, OrtValue> inputs)
        {
            if (_stages.Count == 0)
                throw new InvalidOperationException("Pipeline has no stages.");

            var currentOutputs = new Dictionary<string, OrtValue>(inputs);
            var finalOutputs = new Dictionary<string, OrtValue>();

            for (int i = 0; i < _stages.Count; i++)
            {
                var stage = _stages[i];
                var stageInputs = PrepareStageInputs(stage, currentOutputs);
                
                using var results = stage.Session.Run(stageInputs);
                var stageOutputs = ExtractStageOutputs(stage, results);

                // Apply output mappings for next stage
                var mappedOutputs = ApplyOutputMappings(stage, stageOutputs);
                
                // Clean up previous outputs (except original inputs and final outputs)
                if (i > 0)
                {
                    CleanupIntermediateOutputs(currentOutputs, inputs.Keys);
                }

                currentOutputs = mappedOutputs;

                // If this is the last stage, these are our final outputs
                if (i == _stages.Count - 1)
                {
                    finalOutputs = stageOutputs;
                }
            }

            return finalOutputs;
        }

        /// <summary>
        /// Asynchronously executes the entire pipeline with the provided inputs.
        /// </summary>
        /// <param name="inputs">Dictionary of input tensor names to OrtValue tensors.</param>
        /// <returns>A task containing the dictionary of final output tensor names to OrtValue tensors.</returns>
        public async Task<Dictionary<string, OrtValue>> ExecutePipelineAsync(Dictionary<string, OrtValue> inputs)
        {
            return await Task.Run(() => ExecutePipeline(inputs));
        }

        /// <summary>
        /// Executes a specific stage in the pipeline.
        /// </summary>
        /// <param name="stageName">The name of the stage to execute.</param>
        /// <param name="inputs">Dictionary of input tensor names to OrtValue tensors.</param>
        /// <returns>Dictionary of output tensor names to OrtValue tensors.</returns>
        public Dictionary<string, OrtValue> ExecuteStage(string stageName, Dictionary<string, OrtValue> inputs)
        {
            if (!_stageIndices.TryGetValue(stageName, out var index))
                throw new ArgumentException($"Stage '{stageName}' not found.");

            var stage = _stages[index];
            var stageInputs = PrepareStageInputs(stage, inputs);
            
            using var results = stage.Session.Run(stageInputs);
            return ExtractStageOutputs(stage, results);
        }

        /// <summary>
        /// Executes multiple stages in parallel (if they support it).
        /// </summary>
        /// <param name="stageNames">The names of the stages to execute in parallel.</param>
        /// <param name="inputs">Dictionary of input tensor names to OrtValue tensors.</param>
        /// <returns>Dictionary mapping stage names to their output dictionaries.</returns>
        public async Task<Dictionary<string, Dictionary<string, OrtValue>>> ExecuteStagesInParallel(
            string[] stageNames, Dictionary<string, OrtValue> inputs)
        {
            var tasks = new Dictionary<string, Task<Dictionary<string, OrtValue>>>();

            foreach (var stageName in stageNames)
            {
                if (!_stageIndices.TryGetValue(stageName, out var index))
                    throw new ArgumentException($"Stage '{stageName}' not found.");

                var stage = _stages[index];
                if (!stage.CanRunInParallel)
                    throw new InvalidOperationException($"Stage '{stageName}' does not support parallel execution.");

                tasks[stageName] = Task.Run(() => ExecuteStage(stageName, inputs));
            }

            await Task.WhenAll(tasks.Values);

            var results = new Dictionary<string, Dictionary<string, OrtValue>>();
            foreach (var kvp in tasks)
            {
                results[kvp.Key] = await kvp.Value;
            }

            return results;
        }

        /// <summary>
        /// Gets information about a specific stage.
        /// </summary>
        /// <param name="stageName">The name of the stage.</param>
        /// <returns>The pipeline stage information.</returns>
        public PipelineStage GetStage(string stageName)
        {
            if (!_stageIndices.TryGetValue(stageName, out var index))
                throw new ArgumentException($"Stage '{stageName}' not found.");

            return _stages[index];
        }

        /// <summary>
        /// Validates the pipeline configuration.
        /// </summary>
        /// <returns>A list of validation errors, empty if valid.</returns>
        public List<string> ValidatePipeline()
        {
            var errors = new List<string>();

            if (_stages.Count == 0)
            {
                errors.Add("Pipeline has no stages.");
                return errors;
            }

            // Check connectivity between stages
            for (int i = 0; i < _stages.Count - 1; i++)
            {
                var currentStage = _stages[i];
                var nextStage = _stages[i + 1];

                // If no explicit mappings, check if output names match input names
                if (currentStage.OutputMappings.Count == 0)
                {
                    var unmatchedInputs = nextStage.InputNames.Except(currentStage.OutputNames).ToArray();
                    if (unmatchedInputs.Length > 0)
                    {
                        errors.Add($"Stage '{currentStage.Name}' outputs do not match stage '{nextStage.Name}' inputs. Missing: {string.Join(", ", unmatchedInputs)}");
                    }
                }
            }

            return errors;
        }

        /// <summary>
        /// Prepares inputs for a specific stage based on available outputs.
        /// </summary>
        private NamedOnnxValue[] PrepareStageInputs(PipelineStage stage, Dictionary<string, OrtValue> availableOutputs)
        {
            var inputs = new List<NamedOnnxValue>();

            foreach (var inputName in stage.InputNames)
            {
                if (availableOutputs.TryGetValue(inputName, out var value))
                {
                    inputs.Add(NamedOnnxValue.CreateFromTensor(inputName, value.GetTensorDataAsSpan<float>().ToArray(), OnnxTensorConverter.GetShape(value)));
                }
                else
                {
                    throw new InvalidOperationException($"Input '{inputName}' not found for stage '{stage.Name}'.");
                }
            }

            return inputs.ToArray();
        }

        /// <summary>
        /// Extracts outputs from stage execution results.
        /// </summary>
        private Dictionary<string, OrtValue> ExtractStageOutputs(PipelineStage stage, IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results)
        {
            var outputs = new Dictionary<string, OrtValue>();

            foreach (var result in results)
            {
                if (stage.OutputNames.Contains(result.Name))
                {
                    outputs[result.Name] = result.Value;
                }
            }

            return outputs;
        }

        /// <summary>
        /// Applies output mappings to rename outputs for the next stage.
        /// </summary>
        private Dictionary<string, OrtValue> ApplyOutputMappings(PipelineStage stage, Dictionary<string, OrtValue> outputs)
        {
            if (stage.OutputMappings.Count == 0)
                return outputs;

            var mappedOutputs = new Dictionary<string, OrtValue>();

            foreach (var kvp in outputs)
            {
                var outputName = stage.OutputMappings.TryGetValue(kvp.Key, out var mappedName) ? mappedName : kvp.Key;
                mappedOutputs[outputName] = kvp.Value;
            }

            return mappedOutputs;
        }

        /// <summary>
        /// Cleans up intermediate outputs to free memory.
        /// </summary>
        private void CleanupIntermediateOutputs(Dictionary<string, OrtValue> outputs, IEnumerable<string> preserveKeys)
        {
            var keysToRemove = outputs.Keys.Except(preserveKeys).ToList();
            foreach (var key in keysToRemove)
            {
                if (outputs.TryGetValue(key, out var value))
                {
                    value.Dispose();
                    outputs.Remove(key);
                }
            }
        }

        /// <summary>
        /// Disposes all resources used by the pipeline.
        /// </summary>
        public void Dispose()
        {
            if (!_disposed)
            {
                foreach (var stage in _stages)
                {
                    stage.Session?.Dispose();
                }
                _stages.Clear();
                _stageIndices.Clear();
                _disposed = true;
            }
            GC.SuppressFinalize(this);
        }
    }

    /// <summary>
    /// Builder class for creating ONNX model pipelines with a fluent interface.
    /// </summary>
    public class OnnxPipelineBuilder
    {
        private readonly OnnxModelPipeline _pipeline = new();

        /// <summary>
        /// Adds a stage to the pipeline being built.
        /// </summary>
        /// <param name="name">The name of the stage.</param>
        /// <param name="session">The inference session for this stage.</param>
        /// <param name="canRunInParallel">Whether this stage can run in parallel with others.</param>
        /// <returns>This builder instance for method chaining.</returns>
        public OnnxPipelineBuilder AddStage(string name, InferenceSession session, bool canRunInParallel = false)
        {
            _pipeline.AddStage(name, session, canRunInParallel);
            return this;
        }

        /// <summary>
        /// Sets output mappings for the last added stage.
        /// </summary>
        /// <param name="outputMappings">Dictionary mapping output names to next stage input names.</param>
        /// <returns>This builder instance for method chaining.</returns>
        public OnnxPipelineBuilder WithOutputMappings(Dictionary<string, string> outputMappings)
        {
            if (_pipeline.StageCount == 0)
                throw new InvalidOperationException("No stages added to pipeline yet.");

            var lastStageName = _pipeline.StageNames.Last();
            _pipeline.SetOutputMappings(lastStageName, outputMappings);
            return this;
        }

        /// <summary>
        /// Validates and builds the pipeline.
        /// </summary>
        /// <returns>The constructed pipeline.</returns>
        /// <exception cref="InvalidOperationException">Thrown if the pipeline configuration is invalid.</exception>
        public OnnxModelPipeline Build()
        {
            var errors = _pipeline.ValidatePipeline();
            if (errors.Count > 0)
            {
                throw new InvalidOperationException($"Pipeline validation failed: {string.Join("; ", errors)}");
            }

            return _pipeline;
        }

        /// <summary>
        /// Creates a new pipeline builder instance.
        /// </summary>
        /// <returns>A new OnnxPipelineBuilder instance.</returns>
        public static OnnxPipelineBuilder Create()
        {
            return new OnnxPipelineBuilder();
        }
    }
}
