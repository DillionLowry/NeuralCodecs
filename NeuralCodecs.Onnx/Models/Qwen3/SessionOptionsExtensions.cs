using Microsoft.ML.OnnxRuntime;

namespace NeuralCodecs.Onnx.Models.Qwen3
{
    /// <summary>
    /// Extension methods for SessionOptions configuration.
    /// </summary>
    public static class SessionOptionsExtensions
    {
        /// <summary>
        /// Adds ONNX Runtime execution providers to the session options.
        /// </summary>
        public static void AddProviders(this SessionOptions opts, params string[] providers)
        {
            foreach (var p in providers)
            {
                switch (p)
                {

                    case "CUDAExecutionProvider": opts.AppendExecutionProvider_CUDA(); break;
                    case "CPUExecutionProvider": opts.AppendExecutionProvider_CPU(); break;
                    case "OpenVINOExecutionProvider": opts.AppendExecutionProvider_OpenVINO(); break;
                    case "DirectMLExecutionProvider": opts.AppendExecutionProvider_DML(); break;
                    case "ROCMExecutionProvider": opts.AppendExecutionProvider_ROCm(); break;

                    default:
                        break;
                }
            }
        }
    }
}