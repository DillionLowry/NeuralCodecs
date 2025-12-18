using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace NeuralCodecs.Onnx.Models
{
    public class ChatterboxTTS : IDisposable
    {
        // Constants
        private const string ModelId = "ResembleAI/chatterbox-turbo-ONNX";
        private const int SampleRate = 24000;
        private const int StartSpeechToken = 6561;
        private const int StopSpeechToken = 6562;
        private const int SilenceToken = 4299;
        private const int NumKvHeads = 16;
        private const int HeadDim = 64;

        // Sessions
        private readonly InferenceSession _speechEncoderSession;
        private readonly InferenceSession _embedTokensSession;
        private readonly InferenceSession _languageModelSession;
        private readonly InferenceSession _condDecoderSession;
        private readonly LlamaTokenizer _tokenizer;

        // Metadata for KV Cache
        private readonly List<string> _pastKeyNames;
        private readonly List<string> _pastValueNames;
        private readonly List<string> _presentOutputNames;
        private readonly bool _isFp16;

        public ChatterboxTTS(string modelCachePath = "./models")
        {
            Directory.CreateDirectory(modelCachePath);

            // 1. Download Models
            Console.WriteLine("Downloading models...");
            //string speechEncoderPath = DownloadModel("speech_encoder", "fp32", modelCachePath);
            //string embedTokensPath = DownloadModel("embed_tokens", "fp32", modelCachePath);
            //string languageModelPath = DownloadModel("language_model", "fp32", modelCachePath);
            //string condDecoderPath = DownloadModel("conditional_decoder", "fp32", modelCachePath);
            string speechEncoderPath = @"models\chatterbox-ONNX\onnx\speech_encoder.onnx";
            string embedTokensPath = @"models\chatterbox-ONNX\onnx\embed_tokens.onnx";
            string languageModelPath = @"models\chatterbox-ONNX\onnx\language_model.onnx";
            string condDecoderPath = @"models\chatterbox-ONNX\onnx\conditional_decoder.onnx";
            // 2. Initialize ONNX Sessions
            Console.WriteLine("Loading sessions...");
            var sessionOptions = new SessionOptions();
            sessionOptions.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

            _speechEncoderSession = new InferenceSession(speechEncoderPath, sessionOptions);
            _embedTokensSession = new InferenceSession(embedTokensPath, sessionOptions);
            _languageModelSession = new InferenceSession(languageModelPath, sessionOptions);
            _condDecoderSession = new InferenceSession(condDecoderPath, sessionOptions);

            // 3. Prepare KV Cache Metadata
            var inputs = _languageModelSession.InputMetadata;
            var outputs = _languageModelSession.OutputMetadata;

            _pastKeyNames = new List<string>();
            _pastValueNames = new List<string>();

            foreach (var input in inputs)
            {
                if (input.Key.Contains("past_key_values") && input.Key.Contains("key"))
                    _pastKeyNames.Add(input.Key);
                else if (input.Key.Contains("past_key_values") && input.Key.Contains("value"))
                    _pastValueNames.Add(input.Key);
            }

            _presentOutputNames = outputs.Where(o => o.Key != "logits").Select(o => o.Key).ToList();
            
            // Determine if model uses FP16
            _isFp16 = _pastKeyNames.Count > 0 && 
                      inputs[_pastKeyNames[0]].ElementDataType == TensorElementType.Float16;

            // 4. Initialize Tokenizer
            Console.WriteLine("Loading tokenizer...");
            //var tokenizerPath = Path.Combine(modelCachePath, "tokenizer.json");
            //if (!File.Exists(tokenizerPath))
            //{
            //    using (var client = new HttpClient())
            //    {
            //        var url = $"https://huggingface.co/{ModelId}/resolve/main/tokenizer.json";
            //        var data = client.GetByteArrayAsync(url).GetAwaiter().GetResult();
            //        File.WriteAllBytes(tokenizerPath, data);
            //    }
            //}

            var tokenizerPath = @"models\chatterbox-ONNX\tokenizer.json";

            using var tokenizerStream = File.OpenRead(tokenizerPath);
            _tokenizer = LlamaTokenizer.Create(tokenizerStream, true, true);
        }

        public void Generate(string text, string audioReferencePath, string outputPath, int maxTokens = 1024, float repetitionPenalty = 1.2f)
        {
            // --- Prepare Audio Input ---
            Console.WriteLine("Processing reference audio...");
            float[] audioArray = AudioHelper.LoadWav(audioReferencePath, targetSampleRate: SampleRate);
            
            using var audioValues = OrtValue.CreateTensorValueFromMemory(audioArray, new long[] { 1, audioArray.Length });

            // --- Prepare Text Input ---
            Console.WriteLine("Tokenizing text...");
            var encoded = _tokenizer.EncodeToIds(text);
            var inputIdsArray = encoded.Select(id => (long)id).ToArray();
            
            using var inputIds = OrtValue.CreateTensorValueFromMemory(inputIdsArray, new long[] { 1, inputIdsArray.Length });

            // --- Generation Loop Setup ---
            var generateTokens = new List<long> { StartSpeechToken };

            // Initial Embeddings
            var inputsEmbeds = RunEmbedTokens(inputIds);

            // Variables to hold state (OrtValue references)
            OrtValue? condEmb = null;
            OrtValue? promptToken = null;
            OrtValue? speakerEmbeddings = null;
            OrtValue? speakerFeatures = null;

            // KV Cache Dictionary (Holding OrtValue references)
            var pastKeyValues = new Dictionary<string, OrtValue>();

            int batchSize = 1;
            int seqLen = 0;

            try
            {
                Console.WriteLine("Sampling...");
                for (int i = 0; i < maxTokens; i++)
                {
                    if (i == 0)
                    {
                        // --- Step 0: Prepare Audio and Initial State ---
                        var encoderInputs = new Dictionary<string, OrtValue>
                        {
                            ["audio_values"] = audioValues
                        };
                        
                        using var encoderResults = _speechEncoderSession.Run(
                            new RunOptions(), 
                            encoderInputs, 
                            _speechEncoderSession.OutputNames);

                        // Extract encoder outputs - these need to persist beyond this scope
                        condEmb = CloneOrtValue(encoderResults[0]);
                        promptToken = CloneOrtValue(encoderResults[1]);
                        speakerEmbeddings = CloneOrtValue(encoderResults[2]);
                        speakerFeatures = CloneOrtValue(encoderResults[3]);

                        // Concatenate condEmb and inputsEmbeds
                        var concatenated = ConcatTensors(condEmb, inputsEmbeds, axis: 1);
                        inputsEmbeds.Dispose();
                        inputsEmbeds = concatenated;
                        
                        var embedShape = inputsEmbeds.GetTensorTypeAndShape().Shape;
                        seqLen = (int)embedShape[1];

                        // Initialize Past Key Values (Empty tensors)
                        var zeroDim = new long[] { batchSize, NumKvHeads, 0, HeadDim };

                        pastKeyValues.Clear();
                        foreach (var name in _pastKeyNames.Concat(_pastValueNames))
                        {
                            pastKeyValues[name] = OrtValue.CreateAllocatedTensorValue(
                                OrtAllocator.DefaultInstance, 
                                _isFp16 ? TensorElementType.Float16 : TensorElementType.Float, 
                                zeroDim);
                        }
                    }
                    else
                    {
                        // --- Subsequent Steps: Embed last token ---
                        var lastTokenArray = new long[] { generateTokens[generateTokens.Count - 1] };
                        using var lastTokenTensor = OrtValue.CreateTensorValueFromMemory(lastTokenArray, new long[] { 1, 1 });
                        
                        inputsEmbeds.Dispose();
                        inputsEmbeds = RunEmbedTokens(lastTokenTensor);
                    }

                    // --- Prepare Inputs for Language Model ---
                    using var attentionMask = CreateAttentionMask(batchSize, seqLen);
                    using var positionIds = CreatePositionIds(batchSize, seqLen);
                    
                    var runInputs = new Dictionary<string, OrtValue>
                    {
                        ["inputs_embeds"] = inputsEmbeds,
                        ["attention_mask"] = attentionMask,
                        ["position_ids"] = positionIds
                    };

                    // Add Past Key Values
                    foreach (var kvp in pastKeyValues)
                    {
                        runInputs[kvp.Key] = kvp.Value;
                    }

                    // Run Inference
                    using var runResults = _languageModelSession.Run(
                        new RunOptions(), 
                        runInputs, 
                        _languageModelSession.OutputNames);

                    // --- Extract Outputs ---
                    // 1. Get logits for the last token
                    var lastLogits = GetLastTokenLogits(runResults[0]);

                    // 2. Update KV Cache (Present -> Past)
                    int presentIdx = 0;
                    foreach (var inputName in _pastKeyNames.Concat(_pastValueNames))
                    {
                        // Dispose old and replace with new (clone since runResults will be disposed)
                        pastKeyValues[inputName]?.Dispose();
                        pastKeyValues[inputName] = CloneOrtValue(runResults[presentIdx + 1]);
                        presentIdx++;
                    }

                    // --- Post-Process Logits ---
                    ApplyRepetitionPenalty(lastLogits, generateTokens, repetitionPenalty);

                    // --- Sample Next Token ---
                    long nextToken = ArgMax(lastLogits);
                    generateTokens.Add(nextToken);

                    if (nextToken == StopSpeechToken) break;

                    seqLen++;
                }

                // --- Decode Audio ---
                Console.WriteLine("Decoding audio...");
                var speechTokensList = generateTokens.Skip(1).Take(generateTokens.Count - 2).ToList();
                speechTokensList.AddRange(Enumerable.Repeat<long>(SilenceToken, 3));

                // Get prompt tokens from OrtValue
                var promptTokenSpan = promptToken!.GetTensorDataAsSpan<long>();
                var finalTokensList = new long[promptTokenSpan.Length + speechTokensList.Count];
                promptTokenSpan.CopyTo(finalTokensList.AsSpan());
                for (int t = 0; t < speechTokensList.Count; t++)
                {
                    finalTokensList[promptTokenSpan.Length + t] = speechTokensList[t];
                }

                using var speechTokensOrt = OrtValue.CreateTensorValueFromMemory(finalTokensList, new long[] { 1, finalTokensList.Length });

                var decoderInputs = new Dictionary<string, OrtValue>
                {
                    ["speech_tokens"] = speechTokensOrt,
                    ["speaker_embeddings"] = speakerEmbeddings!,
                    ["speaker_features"] = speakerFeatures!
                };

                using var decoderResults = _condDecoderSession.Run(
                    new RunOptions(), 
                    decoderInputs, 
                    _condDecoderSession.OutputNames);
                    
                var wav = decoderResults[0].GetTensorDataAsSpan<float>().ToArray();

                AudioHelper.SaveWav(outputPath, wav, SampleRate);
                Console.WriteLine($"Done! Saved to {outputPath}");
            }
            finally
            {
                // Cleanup
                inputsEmbeds?.Dispose();
                condEmb?.Dispose();
                promptToken?.Dispose();
                speakerEmbeddings?.Dispose();
                speakerFeatures?.Dispose();
                
                foreach (var kvp in pastKeyValues)
                {
                    kvp.Value?.Dispose();
                }
                pastKeyValues.Clear();
            }
        }

        // --- Helpers for API Compatibility ---

        private OrtValue RunEmbedTokens(OrtValue inputIds)
        {
            var inputs = new Dictionary<string, OrtValue> { ["input_ids"] = inputIds };
            using var results = _embedTokensSession.Run(new RunOptions(), inputs, _embedTokensSession.OutputNames);
            return CloneOrtValue(results[0]);
        }

        private OrtValue CreateAttentionMask(int batch, int seqLen)
        {
            var mask = new long[batch * seqLen];
            Array.Fill(mask, 1L);
            return OrtValue.CreateTensorValueFromMemory(mask, new long[] { batch, seqLen });
        }

        private OrtValue CreatePositionIds(int batch, int seqLen)
        {
            var pos = new long[batch * seqLen];
            for (int i = 0; i < seqLen; i++) 
                pos[i] = i;
            return OrtValue.CreateTensorValueFromMemory(pos, new long[] { batch, seqLen });
        }

        /// <summary>
        /// Clones an OrtValue by copying its data to a new tensor.
        /// </summary>
        private OrtValue CloneOrtValue(OrtValue source)
        {
            var typeAndShape = source.GetTensorTypeAndShape();
            var shape = typeAndShape.Shape;
            var elementType = typeAndShape.ElementDataType;

            if (elementType == TensorElementType.Float)
            {
                var data = source.GetTensorDataAsSpan<float>().ToArray();
                return OrtValue.CreateTensorValueFromMemory(data, shape);
            }
            else if (elementType == TensorElementType.Int64)
            {
                var data = source.GetTensorDataAsSpan<long>().ToArray();
                return OrtValue.CreateTensorValueFromMemory(data, shape);
            }
            else if (elementType == TensorElementType.Float16)
            {
                var data = source.GetTensorDataAsSpan<ushort>().ToArray();
                return OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, data.AsMemory(), shape);
            }
            
            throw new NotSupportedException($"Unsupported element type: {elementType}");
        }

        /// <summary>
        /// Concatenates two 3D tensors along the specified axis.
        /// </summary>
        private OrtValue ConcatTensors(OrtValue t1, OrtValue t2, int axis)
        {
            if (axis != 1)
                throw new NotImplementedException("Only axis=1 implemented");

            var shape1 = t1.GetTensorTypeAndShape().Shape;
            var shape2 = t2.GetTensorTypeAndShape().Shape;
            
            int dim0 = (int)shape1[0];
            int len1 = (int)shape1[1];
            int len2 = (int)shape2[1];
            int dimLast = (int)shape1[2];

            var span1 = t1.GetTensorDataAsSpan<float>();
            var span2 = t2.GetTensorDataAsSpan<float>();

            var resultData = new float[dim0 * (len1 + len2) * dimLast];
            var resultSpan = resultData.AsSpan();

            for (int b = 0; b < dim0; b++)
            {
                // Copy from t1
                var src1Offset = b * len1 * dimLast;
                var dstOffset = b * (len1 + len2) * dimLast;
                span1.Slice(src1Offset, len1 * dimLast).CopyTo(resultSpan.Slice(dstOffset, len1 * dimLast));

                // Copy from t2
                var src2Offset = b * len2 * dimLast;
                dstOffset += len1 * dimLast;
                span2.Slice(src2Offset, len2 * dimLast).CopyTo(resultSpan.Slice(dstOffset, len2 * dimLast));
            }

            return OrtValue.CreateTensorValueFromMemory(resultData, new long[] { dim0, len1 + len2, dimLast });
        }

        /// <summary>
        /// Gets the logits for the last token from a [Batch, Seq, Vocab] tensor.
        /// Returns a mutable array copy of the last token logits.
        /// </summary>
        private float[] GetLastTokenLogits(OrtValue logits)
        {
            var fullSpan = logits.GetTensorDataAsSpan<float>();
            var dims = logits.GetTensorTypeAndShape().Shape;
            int seq = (int)dims[1];
            int vocab = (int)dims[2];

            int offset = (seq - 1) * vocab;
            return fullSpan.Slice(offset, vocab).ToArray();
        }

        private void ApplyRepetitionPenalty(float[] logits, List<long> history, float penalty)
        {
            foreach (var token in history)
            {
                if (token < logits.Length)
                {
                    float score = logits[(int)token];
                    logits[(int)token] = score < 0 ? score * penalty : score / penalty;
                }
            }
        }

        private long ArgMax(float[] logits)
        {
            long maxIndex = 0;
            float maxVal = logits[0];
            for (int i = 1; i < logits.Length; i++)
            {
                if (logits[i] > maxVal)
                {
                    maxVal = logits[i];
                    maxIndex = i;
                }
            }
            return maxIndex;
        }

        private string DownloadModel(string name, string dtype, string cacheDir)
        {
            string filename = $"{name}.onnx";
            string dataFilename = $"{filename}.data";
            string localPath = Path.Combine(cacheDir, filename);
            string localDataPath = Path.Combine(cacheDir, dataFilename);

            if (!File.Exists(localPath) || !File.Exists(localDataPath))
            {
                using (var client = new HttpClient())
                {
                    string url = $"https://huggingface.co/{ModelId}/resolve/main/onnx/{filename}";
                    Console.WriteLine($"Downloading {url}...");
                    var bytes = client.GetByteArrayAsync(url).GetAwaiter().GetResult();
                    File.WriteAllBytes(localPath, bytes);

                    string dataUrl = $"https://huggingface.co/{ModelId}/resolve/main/onnx/{dataFilename}";
                    Console.WriteLine($"Downloading {dataUrl}...");
                    var dataBytes = client.GetByteArrayAsync(dataUrl).GetAwaiter().GetResult();
                    File.WriteAllBytes(localDataPath, dataBytes);
                }
            }
            return localPath;
        }

        public void Dispose()
        {
            _speechEncoderSession?.Dispose();
            _embedTokensSession?.Dispose();
            _languageModelSession?.Dispose();
            _condDecoderSession?.Dispose();
        }
    }

    public static class TensorHelper
    {
        public static float[] GetLastTokenLogits(OrtValue logits)
        {
            var fullSpan = logits.GetTensorDataAsSpan<float>();
            var dims = logits.GetTensorTypeAndShape().Shape;
            int seq = (int)dims[1];
            int vocab = (int)dims[2];

            int offset = (seq - 1) * vocab;
            return fullSpan.Slice(offset, vocab).ToArray();
        }
    }

    public static class AudioHelper
    {
        public static float[] LoadWav(string path, int targetSampleRate)
        {
            using var fs = File.OpenRead(path);
            using var br = new BinaryReader(fs);
            
            // Read RIFF header
            br.ReadBytes(12);
            br.ReadBytes(8);
            br.ReadInt16(); // fmt
            br.ReadInt16(); // channels
            int sampleRate = br.ReadInt32();
            br.ReadBytes(6);
            short bitsPerSample = br.ReadInt16();
            
            // Find data chunk
            while (true)
            {
                var chunkId = new string(br.ReadChars(4));
                if (chunkId == "data")
                    break;
                var chunkSize = br.ReadInt32();
                br.ReadBytes(chunkSize);
            }

            int dataSize = br.ReadInt32();
            int bytesPerSample = bitsPerSample / 8;
            int samples = dataSize / bytesPerSample;
            var buffer = new List<float>();

            for (int i = 0; i < samples; i++)
            {
                float val = 0;
                if (bitsPerSample == 16) val = br.ReadInt16() / 32768f;
                else if (bitsPerSample == 32) val = br.ReadSingle();

                if (sampleRate == targetSampleRate) buffer.Add(val);
                else throw new ArgumentException($"Audio sample rate {sampleRate} != {targetSampleRate}");

                if (br.BaseStream.Position + bytesPerSample > fs.Length) break; // Safety
            }
            return buffer.ToArray();
        }

        public static void SaveWav(string path, float[] data, int sampleRate)
        {
            using var fs = File.Create(path);
            using var bw = new BinaryWriter(fs);
            
            bw.Write("RIFF".ToCharArray());
            bw.Write(36 + data.Length * 2);
            bw.Write("WAVE".ToCharArray());
            bw.Write("fmt ".ToCharArray());
            bw.Write(16);
            bw.Write((short)1);
            bw.Write((short)1);
            bw.Write(sampleRate);
            bw.Write(sampleRate * 2);
            bw.Write((short)2);
            bw.Write((short)16);
            bw.Write("data".ToCharArray());
            bw.Write(data.Length * 2);
            foreach (var sample in data)
            {
                short s = (short)Math.Max(-32768, Math.Min(32767, sample * 32767));
                bw.Write(s);
            }
        }
    }
}