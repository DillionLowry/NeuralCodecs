using Microsoft.ML.OnnxRuntime;
using System.Buffers;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Text and codec embeddings for the Talker model.
    /// Manages encoding of text tokens and codec codes into embedding vectors.
    /// Supports both standard and hot-loop (pre-allocated output) inference paths for reduced allocation overhead.
    /// </summary>
    public class TalkerEmbeddings : ITalkerEmbeddings
    {
        private readonly OrtSession _textProject;
        private readonly OrtSession _codecEmbed;
        private readonly OrtSession _codePredictorEmbed;
        private readonly RunOptions _runOpts = new RunOptions();

        // Reusable single-entry dict per session — avoids allocating a new
        // Dictionary<string,OrtValue> on every embed call.
        private readonly Dictionary<string, OrtValue> _textDict = new(1);

        private readonly Dictionary<string, OrtValue> _codecDict = new(1);
        private readonly Dictionary<string, OrtValue> _cpDict = new(2);

        // Hot-loop state — initialized via InitHotLoop, cleaned up in CleanupHotLoop/Dispose.
        // Avoids per-call alloc+clone in CodecEmbed/CodePredictorEmbed during the decode loop.
        private bool _hotInitialized;
        private bool _hotUseIoBinding;
        private OrtValue _hotCodecOutput;        // [B, 1, D] pre-allocated codec embed output
        private OrtValue _hotCpOutput;           // [B, 1, D] pre-allocated code predictor embed output
        private OrtValue _hotCpStep;             // [1] long scalar for generation_step
        private OrtValue _hotCodecInput;         // [B, 1] caller-owned codec IDs, mutated in place
        private OrtValue _hotCpInput;            // [B, 1] caller-owned sub-code IDs, mutated in place
        private OrtIoBinding _codecIoBinding;
        private OrtIoBinding _cpIoBinding;
        // Cached name arrays for pre-allocated-output Run overload (CPU path)
        private string[] _codecInNames, _codecOutNames;
        private string[] _cpEmbedInNames, _cpEmbedOutNames;
        // Cached value arrays — avoid per-call array allocation
        private OrtValue[] _codecInputArr, _codecOutputArr;
        private OrtValue[] _cpInputArr, _cpOutputArr;
        private OrtSessionConfig _opts = new OrtSessionConfig() { EnableCudaGraph = false };

        /// <summary>
        /// Initializes embedding sessions from ONNX model files, falling back to CPU
        /// per-session if the requested provider fails to initialize.
        /// </summary>
        /// <param name="onnxDir">Directory containing text_project.onnx, codec_embed.onnx, and code_predictor_embed.onnx.</param>
        /// <param name="providers">ONNX execution providers.</param>
        public TalkerEmbeddings(string onnxDir, params string[] providers)
        {
            _textProject = TryCreate($"{onnxDir}/text_project.onnx", _opts, providers);
            _codecEmbed = TryCreate($"{onnxDir}/codec_embed.onnx", _opts, providers);
            _codePredictorEmbed = TryCreate($"{onnxDir}/code_predictor_embed.onnx", _opts, providers);
        }

        private static OrtSession TryCreate(string path, OrtSessionConfig opts, string[] providers)
        {
            try { return new OrtSession(path, opts, providers); }
            catch { return new OrtSession(path, opts, "CPUExecutionProvider"); }
        }

        private static OrtSession TryCreate(string path, string[] providers)
        {
            try { return new OrtSession(path, providers); }
            catch { return new OrtSession(path, "CPUExecutionProvider"); }
        }

        // Public embedding calls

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
            // ScalarLong is ORT-allocated; use using so it's freed immediately after Run.
            using var stepVal = OrtTensor.ScalarLong(generationStep);
            _cpDict["input_ids"] = inputIds;
            _cpDict["generation_step"] = stepVal;
             var r = _codePredictorEmbed.Run(_runOpts, _cpDict);
            return r[0];
        }

        /// <inheritdoc />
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
        /// Initializes pre-allocated buffers for hot-loop embed calls. The caller mutates
        /// <paramref name="codecInput"/> / <paramref name="cpInput"/> in place each step.
        /// When <paramref name="useIoBinding"/> is true, creates IO bindings for GPU use. Outputs
        /// stay bound, but inputs are re-bound before each run because ONNX Runtime copies a CPU
        /// input to the device during <c>BindInput</c>; later buffer changes would otherwise be ignored.
        /// Otherwise uses the pre-allocated-output <c>Run()</c> overload (CPU path).
        /// Call once per generation after batch size and hidden dim are known.
        /// </summary>
        public void InitHotLoop(int batch, int hidDim, bool useIoBinding, OrtValue codecInput, OrtValue cpInput)
        {
            CleanupHotLoop();

            _hotCodecOutput = OrtTensor.AllocFloat([batch, 1, hidDim]);
            _hotCpOutput = OrtTensor.AllocFloat([batch, 1, hidDim]);
            _hotCpStep = OrtTensor.AllocLong([1]);
            _hotCodecInput = codecInput;
            _hotCpInput = cpInput;

            _codecInNames ??= _codecEmbed.InputNames;
            _codecOutNames ??= _codecEmbed.OutputNames;
            _cpEmbedInNames ??= _codePredictorEmbed.InputNames;
            _cpEmbedOutNames ??= _codePredictorEmbed.OutputNames;

            _codecInputArr = [codecInput];
            _codecOutputArr = [_hotCodecOutput];
            _cpInputArr = _cpEmbedInNames.Length > 1 ? [cpInput, _hotCpStep] : [cpInput];
            _cpOutputArr = [_hotCpOutput];

            if (useIoBinding)
            {
                try
                {
                    _codecIoBinding = _codecEmbed.CreateIoBinding();
                    _codecIoBinding.BindInput(_codecInNames[0], codecInput);
                    _codecIoBinding.BindOutput(_codecOutNames[0], _hotCodecOutput);

                    _cpIoBinding = _codePredictorEmbed.CreateIoBinding();
                    _cpIoBinding.BindInput(_cpEmbedInNames[0], cpInput);
                    if (_cpEmbedInNames.Length > 1)
                        _cpIoBinding.BindInput(_cpEmbedInNames[1], _hotCpStep);
                    _cpIoBinding.BindOutput(_cpEmbedOutNames[0], _hotCpOutput);

                    _hotUseIoBinding = true;
                }
                catch
                {
                    _codecIoBinding?.Dispose(); _codecIoBinding = null;
                    _cpIoBinding?.Dispose(); _cpIoBinding = null;
                    _hotUseIoBinding = false;
                }
            }

            _hotInitialized = true;
        }

        /// <summary>
        /// Hot-loop codec embed: reads the [B,1] int64 input buffer (set via
        /// <see cref="InitHotLoop"/>, mutated in-place by the caller) → writes into pre-allocated
        /// [B,1,D]. Returns the shared output buffer — caller must NOT dispose it.
        /// </summary>
        public OrtValue CodecEmbedHot()
        {
            if (_hotUseIoBinding)
            {
                _codecIoBinding.BindInput(_codecInNames[0], _hotCodecInput);
                _codecIoBinding.SynchronizeBoundInputs();
                _codecEmbed.RunWithBinding(_runOpts, _codecIoBinding);
                _codecIoBinding.SynchronizeBoundOutputs();
            }
            else
            {
                _codecEmbed.RunPreAllocated(_runOpts,
                    _codecInNames, _codecInputArr, _codecOutNames, _codecOutputArr);
            }
            return _hotCodecOutput;
        }

        /// <summary>
        /// Hot-loop code predictor embed: reads the [B,1] int64 input buffer + step →
        /// writes into pre-allocated [B,1,D]. Returns the shared output buffer — caller must
        /// NOT dispose it.
        /// </summary>
        public OrtValue CodePredictorEmbedHot(int generationStep)
        {
            _hotCpStep.GetTensorMutableDataAsSpan<long>()[0] = generationStep;

            if (_hotUseIoBinding)
            {
                _cpIoBinding.BindInput(_cpEmbedInNames[0], _hotCpInput);
                if (_cpEmbedInNames.Length > 1)
                    _cpIoBinding.BindInput(_cpEmbedInNames[1], _hotCpStep);
                _cpIoBinding.SynchronizeBoundInputs();
                _codePredictorEmbed.RunWithBinding(_runOpts, _cpIoBinding);
                _cpIoBinding.SynchronizeBoundOutputs();
            }
            else
            {
                _codePredictorEmbed.RunPreAllocated(_runOpts,
                    _cpEmbedInNames, _cpInputArr, _cpEmbedOutNames, _cpOutputArr);
            }
            return _hotCpOutput;
        }

        /// <summary>Releases hot-loop IO bindings and pre-allocated buffers.</summary>
        public void CleanupHotLoop()
        {
            _codecIoBinding?.Dispose(); _codecIoBinding = null;
            _cpIoBinding?.Dispose(); _cpIoBinding = null;
            _hotCodecOutput?.Dispose(); _hotCodecOutput = null;
            _hotCpOutput?.Dispose(); _hotCpOutput = null;
            _hotCpStep?.Dispose(); _hotCpStep = null;
            _hotCodecInput = null; _hotCpInput = null; // caller-owned; do not dispose
            _codecInputArr = null; _codecOutputArr = null;
            _cpInputArr = null; _cpOutputArr = null;
            _hotUseIoBinding = false;
            _hotInitialized = false;
        }

        #endregion Hot-loop embed

        // OrtValue arithmetic helpers
        // All return a new ORT-allocated OrtValue.  Shape queries are done once.

        /// <summary>Element-wise add of two identically-shaped float OrtValues.</summary>
        public static OrtValue AddOrt(OrtValue a, OrtValue b)
        {
            // Get shape from 'a' only; 'b' must match (caller's responsibility).
            var info = a.GetTensorTypeAndShape();
            var dst = OrtTensor.AllocFloat(info.Shape);
            var aSpan = a.GetTensorDataAsSpan<float>();
            var bSpan = b.GetTensorDataAsSpan<float>();
            var dstSpan = dst.GetTensorMutableDataAsSpan<float>();
            for (int i = 0; i < dstSpan.Length; i++)
                dstSpan[i] = aSpan[i] + bSpan[i];
            return dst;
        }

        /// <summary>
        /// Concatenates OrtValues along axis=1.  For N ≤ 16 uses stackalloc to avoid
        /// heap allocation of the metadata array.  The caller is responsible for
        /// disposing the returned OrtValue.
        /// </summary>
        public static OrtValue ConcatSeqOrt(ReadOnlySpan<OrtValue> parts)
        {
            if (parts.Length == 1) return OrtTensor.CloneFloat(parts[0]);

            // Stackalloc covers the sub-group loop case (parts.Length ≤ ~10).
            // Fall through to heap for pathological inputs.
            const int StackThreshold = 16;
            int n = parts.Length;

            int totalS = 0, B = 0, D = 0;

            if (n <= StackThreshold)
            {
                Span<(int S, int len)> meta = stackalloc (int, int)[n];
                for (int p = 0; p < n; p++)
                {
                    var shape = parts[p].Value.GetTensorTypeAndShape().Shape;
                    B = (int)shape[0]; D = (int)shape[2];
                    int S = (int)shape[1];
                    meta[p] = (S, B * S * D);
                    totalS += S;
                }
                var dst = OrtTensor.AllocFloat([B, totalS, D]);
                var dstSpan = dst.GetTensorMutableDataAsSpan<float>();
                int off = 0;
                for (int p = 0; p < n; p++)
                {
                    parts[p].GetTensorDataAsSpan<float>()[..meta[p].len].CopyTo(dstSpan.Slice(off));
                    off += meta[p].len;
                }
                return dst;
            }
            else
            {
                // Heap path: rare, large concat
                var lens = new int[n];
                for (int p = 0; p < n; p++)
                {
                    var shape = parts[p].GetTensorTypeAndShape().Shape;
                    B = (int)shape[0]; D = (int)shape[2];
                    int S = (int)shape[1];
                    lens[p] = B * S * D;
                    totalS += S;
                }
                var dst = OrtTensor.AllocFloat([B, totalS, D]);
                var dstSpan = dst.GetTensorMutableDataAsSpan<float>();
                int off = 0;
                for (int p = 0; p < n; p++)
                {
                    parts[p].GetTensorDataAsSpan<float>()[..lens[p]].CopyTo(dstSpan.Slice(off));
                    off += lens[p];
                }
                return dst;
            }
        }

        // IReadOnlyList overload kept for callers that build a List<OrtValue>
        public static OrtValue ConcatSeqOrt(IReadOnlyList<OrtValue> parts)
        {
            if (parts.Count == 1) return OrtTensor.CloneFloat(parts[0]);

            int totalS = 0, B = 0, D = 0;
            // First pass: shapes only (cheap — just reads cached metadata)
            var shapes = new (int B, int S, int D)[parts.Count];
            for (int p = 0; p < parts.Count; p++)
            {
                var info = parts[p].GetTensorTypeAndShape();
                var s = info.Shape;
                shapes[p] = ((int)s[0], (int)s[1], (int)s[2]);
                B = shapes[p].B; D = shapes[p].D;
                totalS += shapes[p].S;
            }

            var dst = OrtTensor.AllocFloat([B, totalS, D]);
            var dstSpan = dst.GetTensorMutableDataAsSpan<float>();
            int off = 0;
            for (int p = 0; p < parts.Count; p++)
            {
                int len = shapes[p].B * shapes[p].S * shapes[p].D;
                parts[p].GetTensorDataAsSpan<float>().Slice(0, len).CopyTo(dstSpan.Slice(off, len));
                off += len;
            }
            return dst;
        }

        /// <summary>
        /// Slices rows [startSeq, endSeq) from a [B, totalS, D] OrtValue.
        /// Shape is read once; single copy per batch item.
        /// </summary>
        public static OrtValue SliceSeqOrt(OrtValue src, int startSeq, int endSeq)
        {
            var info = src.GetTensorTypeAndShape();
            var shape = info.Shape;
            int B = (int)shape[0], totalS = (int)shape[1], D = (int)shape[2];
            int outS = endSeq - startSeq;
            int rowLen = outS * D;

            var dst = OrtTensor.AllocFloat([B, outS, D]);
            var srcSpan = src.GetTensorDataAsSpan<float>();
            var dstSpan = dst.GetTensorMutableDataAsSpan<float>();

            for (int b = 0; b < B; b++)
                srcSpan.Slice(b * totalS * D + startSeq * D, rowLen)
                       .CopyTo(dstSpan.Slice(b * rowLen, rowLen));
            return dst;
        }

        /// <summary>
        /// Repeats a [B, 1, D] OrtValue `times` times along axis=1 -> [B, times, D].
        /// Shape is read once; inner loop uses a fixed-size source slice.
        /// </summary>
        public static OrtValue RepeatSeqOrt(OrtValue frame, int times)
        {
            var info = frame.GetTensorTypeAndShape();
            var shape = info.Shape;
            int B = (int)shape[0], D = (int)shape[2];

            var dst = OrtTensor.AllocFloat([B, times, D]);
            var srcSpan = frame.GetTensorDataAsSpan<float>();
            var dstSpan = dst.GetTensorMutableDataAsSpan<float>();

            for (int b = 0; b < B; b++)
            {
                var srcRow = srcSpan.Slice(b * D, D);
                int baseOff = b * times * D;
                for (int t = 0; t < times; t++)
                    srcRow.CopyTo(dstSpan.Slice(baseOff + t * D, D));
            }
            return dst;
        }

        /// <summary>
        /// Copies the first session output into a new ORT-allocated buffer.
        /// Shape is read once; no managed float[] is created.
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