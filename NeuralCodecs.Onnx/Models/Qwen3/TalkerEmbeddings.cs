using Microsoft.ML.OnnxRuntime;
using NeuralCodecs.Onnx.Config;
using NeuralCodecs.Onnx.Runtime;
using System.Buffers;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Text and codec embeddings for the Talker model. It encodes text tokens and codec codes as
    /// embedding vectors. It supports standard inference and a hot-loop path with pre-allocated output.
    /// </summary>
    internal class TalkerEmbeddings : ITalkerEmbeddings
    {
        private readonly OrtSession _textProject;
        private readonly OrtSession _codecEmbed;
        private readonly OrtSession _codePredictorEmbed;
        private readonly RunOptions _runOpts = new RunOptions();

        // Reuse the per-session dictionaries instead of allocating one for every embed call.
        private readonly Dictionary<string, OrtValue> _textDict = new(1);

        private readonly Dictionary<string, OrtValue> _codecDict = new(1);
        private readonly Dictionary<string, OrtValue> _cpDict = new(2);

        // Cached name arrays for pre-allocated-output Run overload (CPU path)
        private readonly string[] _codecInNames, _codecOutNames;

        private readonly string[] _cpEmbedInNames, _cpEmbedOutNames;

        // InitHotLoop creates this state. CleanupHotLoop and Dispose release it.
        // The state avoids per-call allocation and cloning during the decode loop.
        private HotLoopState? _hot;

        /// <summary>
        /// Buffers and bindings for one generation's hot loop.
        /// </summary>
        private sealed class HotLoopState : IDisposable
        {
            public required OrtValue CodecOutput { get; init; }   // [B, 1, D] pre-allocated codec embed output
            public required OrtValue CpOutput { get; init; }      // [B, 1, D] pre-allocated code predictor embed output
            public required OrtValue CpStep { get; init; }        // [1] long scalar for generation_step
            public required OrtValue CodecInput { get; init; }    // [B, 1] caller-owned codec IDs, mutated in place
            public required OrtValue CpInput { get; init; }       // [B, 1] caller-owned sub-code IDs, mutated in place
            // Cached value arrays avoid allocating arrays for every call.
            public required OrtValue[] CodecInputArr { get; init; }
            public required OrtValue[] CodecOutputArr { get; init; }
            public required OrtValue[] CpInputArr { get; init; }
            public required OrtValue[] CpOutputArr { get; init; }
            // Set only when IO binding is used (GPU path)
            public OrtIoBinding? CodecBinding { get; set; }

            public OrtIoBinding? CpBinding { get; set; }

            public void DisposeBindings()
            {
                CodecBinding?.Dispose(); CodecBinding = null;
                CpBinding?.Dispose(); CpBinding = null;
            }

            public void Dispose()
            {
                DisposeBindings();
                CodecOutput.Dispose();
                CpOutput.Dispose();
                CpStep.Dispose();
                // The caller owns CodecInput and CpInput, so Dispose does not release them.
            }
        }

        /// <summary>
        /// Initializes embedding sessions from ONNX model files, falling back to CPU per-session if
        /// the requested provider fails to initialize.
        /// </summary>
        /// <param name="onnxDir">
        /// Directory containing text_project.onnx, codec_embed.onnx, and code_predictor_embed.onnx.
        /// </param>
        /// <param name="runtimeOptions">ONNX Runtime settings. Unset values use this model's defaults.</param>
        public TalkerEmbeddings(string onnxDir, OnnxRuntimeOptions? runtimeOptions = null)
        {
            var resolved = Qwen3Runtime.Resolve(runtimeOptions);
            try
            {
                _textProject = new OrtSession($"{onnxDir}/text_project.onnx", resolved);
                _codecEmbed = new OrtSession($"{onnxDir}/codec_embed.onnx", resolved);
                _codePredictorEmbed = new OrtSession($"{onnxDir}/code_predictor_embed.onnx", resolved);
            }
            catch
            {
                // Dispose tolerates the fields that were never assigned.
                Dispose();
                throw;
            }

            _codecInNames = _codecEmbed.InputNames;
            _codecOutNames = _codecEmbed.OutputNames;
            _cpEmbedInNames = _codePredictorEmbed.InputNames;
            _cpEmbedOutNames = _codePredictorEmbed.OutputNames;
        }

        /// <summary>
        /// Projects text token IDs to embeddings.
        /// </summary>
        /// <param name="inputIds">Text token IDs [B,S] (int64).</param>
        /// <returns>Text embeddings [B,S,D] (float).</returns>
        public OrtValue TextProject(OrtValue inputIds)
        {
            _textDict["input_ids"] = inputIds;
            var r = _textProject.Run(_runOpts, _textDict);
            return r[0];
        }

        /// <summary>
        /// Embeds codec codes.
        /// </summary>
        /// <param name="inputIds">Codec codes [B,S] (int64).</param>
        /// <returns>Codec embeddings [B,S,D] (float).</returns>
        public OrtValue CodecEmbed(OrtValue inputIds)
        {
            _codecDict["input_ids"] = inputIds;
            var r = _codecEmbed.Run(_runOpts, _codecDict);
            return r[0];
        }

        /// <summary>
        /// Embeds codec codes with generation step information.
        /// </summary>
        /// <param name="inputIds">Codec codes [B,S] (int64).</param>
        /// <param name="generationStep">Current generation step.</param>
        /// <returns>Code predictor embeddings [B,S,D] (float).</returns>
        public OrtValue CodePredictorEmbed(OrtValue inputIds, int generationStep)
        {
            // Release the ORT-allocated scalar immediately after Run.
            using var stepVal = OrtTensor.ScalarLong(generationStep);
            _cpDict["input_ids"] = inputIds;
            _cpDict["generation_step"] = stepVal;
            var r = _codePredictorEmbed.Run(_runOpts, _cpDict);
            return r[0];
        }

        /// <inheritdoc/>
        public OrtValue SumCodeEmbeddings((long[] Data, int Frames, int Groups) codes, int hiddenSize)
        {
            var sum = OrtTensor.AllocFloat([1, codes.Frames, hiddenSize]);
            // AllocFloat does not guarantee zeroed memory.
            sum.GetTensorMutableDataAsSpan<float>().Clear();
            var sumSpan = sum.GetTensorMutableDataAsSpan<float>();

            // Rent one column buffer instead of allocating a long[Frames] per group.
            long[] column = ArrayPool<long>.Shared.Rent(codes.Frames);
            try
            {
                for (int g = 0; g < codes.Groups; g++)
                {
                    for (int row = 0; row < codes.Frames; row++)
                        column[row] = codes.Data[row * codes.Groups + g];

                    using var columnOrt = InputBuilder.MakeIds2D(column, codes.Frames, 1);
                    using var embedding = g == 0
                        ? CodecEmbed(columnOrt)
                        : CodePredictorEmbed(columnOrt, g - 1);

                    var embeddingSpan = embedding.GetTensorDataAsSpan<float>();
                    for (int k = 0; k < sumSpan.Length; k++)
                        sumSpan[k] += embeddingSpan[k];
                }
            }
            finally
            {
                ArrayPool<long>.Shared.Return(column);
            }
            return sum;
        }

        #region Hot-loop embed (IO binding / pre-allocated output)

        /// <summary>
        /// Initializes pre-allocated buffers for hot-loop embed calls. The caller mutates <paramref
        /// name="codecInput"/> and <paramref name="cpInput"/> in place each step. When <paramref
        /// name="useIoBinding"/> is true, creates IO bindings for GPU use. Outputs stay bound, but
        /// inputs are re-bound before each run because ONNX Runtime copies a CPU input to the
        /// device during <c>BindInput</c>. Later buffer changes would otherwise be ignored.
        /// Otherwise, use the pre-allocated-output <c>Run()</c> overload (CPU path). Call once per
        /// generation after batch size and hidden dim are known.
        /// </summary>
        public void InitHotLoop(int batch, int hidDim, bool useIoBinding, OrtValue codecInput, OrtValue cpInput)
        {
            CleanupHotLoop();

            var codecOutput = OrtTensor.AllocFloat([batch, 1, hidDim]);
            var cpOutput = OrtTensor.AllocFloat([batch, 1, hidDim]);
            var cpStep = OrtTensor.AllocLong([1]);
            var hot = new HotLoopState
            {
                CodecOutput = codecOutput,
                CpOutput = cpOutput,
                CpStep = cpStep,
                CodecInput = codecInput,
                CpInput = cpInput,
                CodecInputArr = [codecInput],
                CodecOutputArr = [codecOutput],
                CpInputArr = _cpEmbedInNames.Length > 1 ? [cpInput, cpStep] : [cpInput],
                CpOutputArr = [cpOutput],
            };
            _hot = hot;

            if (useIoBinding)
            {
                try
                {
                    hot.CodecBinding = _codecEmbed.CreateIoBinding();
                    hot.CodecBinding.BindInput(_codecInNames[0], codecInput);
                    hot.CodecBinding.BindOutput(_codecOutNames[0], codecOutput);

                    hot.CpBinding = _codePredictorEmbed.CreateIoBinding();
                    hot.CpBinding.BindInput(_cpEmbedInNames[0], cpInput);
                    if (_cpEmbedInNames.Length > 1)
                        hot.CpBinding.BindInput(_cpEmbedInNames[1], cpStep);
                    hot.CpBinding.BindOutput(_cpEmbedOutNames[0], cpOutput);
                }
                catch
                {
                    // Fall back to the pre-allocated-output Run path.
                    hot.DisposeBindings();
                }
            }
        }

        private HotLoopState Hot =>
            _hot ?? throw new InvalidOperationException($"Call {nameof(InitHotLoop)} before using the hot-loop embed methods.");

        /// <summary>
        /// Hot-loop codec embed: reads the [B,1] int64 input buffer (set via <see
        /// cref="InitHotLoop"/>, mutated in place by the caller). It writes to pre-allocated
        /// [B,1,D]. It returns the shared output buffer. The caller must not dispose it.
        /// </summary>
        public OrtValue CodecEmbedHot()
        {
            var hot = Hot;
            if (hot.CodecBinding is { } binding)
            {
                binding.BindInput(_codecInNames[0], hot.CodecInput);
                binding.SynchronizeBoundInputs();
                _codecEmbed.RunWithBinding(_runOpts, binding);
                binding.SynchronizeBoundOutputs();
            }
            else
            {
                _codecEmbed.RunPreAllocated(_runOpts,
                    _codecInNames, hot.CodecInputArr, _codecOutNames, hot.CodecOutputArr);
            }
            return hot.CodecOutput;
        }

        /// <summary>
        /// Hot-loop code predictor embed: reads the [B,1] int64 input buffer and generation step.
        /// It writes to pre-allocated [B,1,D]. It returns the shared output buffer.
        /// The caller must not dispose it.
        /// </summary>
        public OrtValue CodePredictorEmbedHot(int generationStep)
        {
            var hot = Hot;
            hot.CpStep.GetTensorMutableDataAsSpan<long>()[0] = generationStep;

            if (hot.CpBinding is { } binding)
            {
                binding.BindInput(_cpEmbedInNames[0], hot.CpInput);
                if (_cpEmbedInNames.Length > 1)
                    binding.BindInput(_cpEmbedInNames[1], hot.CpStep);
                binding.SynchronizeBoundInputs();
                _codePredictorEmbed.RunWithBinding(_runOpts, binding);
                binding.SynchronizeBoundOutputs();
            }
            else
            {
                _codePredictorEmbed.RunPreAllocated(_runOpts,
                    _cpEmbedInNames, hot.CpInputArr, _cpEmbedOutNames, hot.CpOutputArr);
            }
            return hot.CpOutput;
        }

        /// <summary>
        /// Releases hot-loop IO bindings and pre-allocated buffers.
        /// </summary>
        public void CleanupHotLoop()
        {
            _hot?.Dispose();
            _hot = null;
        }

        #endregion Hot-loop embed (IO binding / pre-allocated output)

        /// <summary>
        /// Releases the embedding sessions and any hot-loop buffers.
        /// </summary>
        public void Dispose()
        {
            CleanupHotLoop();
            _textProject?.Dispose();
            _codecEmbed?.Dispose();
            _codePredictorEmbed?.Dispose();
            _runOpts?.Dispose();
        }
    }
}