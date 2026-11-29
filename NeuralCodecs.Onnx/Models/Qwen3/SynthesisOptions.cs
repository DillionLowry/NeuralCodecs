using NeuralCodecs.Onnx.Config;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

namespace NeuralCodecs.Onnx.Models.Qwen3;

    #region Synthesis Options

    /// <summary>
    /// Options controlling audio generation behavior.
    /// </summary>
    public class SynthesisOptions : SamplingOptions
    {
        /// <summary>
        /// Creates options with the defaults for this model: temperature 0.9, top-k 50, top-p 1.0
        /// and repetition penalty 1.05.
        /// </summary>
        public SynthesisOptions() : base(temperature: 0.9f, topK: 50, topP: 1.0f, repetitionPenalty: 1.05f)
        {
        }

        /// <summary>Text to synthesize.</summary>
        public string Text { get; set; } = "";

        /// <summary>Reference audio samples (mono float PCM).</summary>
        public float[]? ReferenceAudio { get; set; }

        /// <summary>Sample rate of the reference audio.</summary>
        public int ReferenceSampleRate { get; set; } = 24000;

        /// <summary>Transcript of the reference audio (required for ICL/voice-clone mode).</summary>
        public string? ReferenceText { get; set; }

        /// <summary>
        /// "auto" or a language the model lists, such as "english" or "chinese", in any case.
        /// Dialect keys such as "beijing_dialect" are accepted. Other values are rejected.
        /// </summary>
        public string Language { get; set; } = "auto";

        /// <summary>Built-in speaker name. Requires a CustomVoice model.</summary>
        public string? Speaker { get; set; }

        /// <summary>Natural-language voice or style instruction. Requires a VoiceDesign or CustomVoice model.</summary>
        public string? Instruct { get; set; }

        /// <summary>If true, only uses speaker embedding (x-vector) without reference codes (ICL).</summary>
        public bool XVectorOnly { get; set; } = false;

        /// <summary>Maximum number of codec tokens to generate.</summary>
        public int MaxNewTokens { get; set; } = 1024;

        /// <summary>Whether to use sampling for sub-talker code groups.</summary>
        public bool SubtalkerDoSample { get; set; } = true;

        /// <summary>Top-K sampling for sub-talker.</summary>
        public int SubtalkerTopK { get; set; } = 50;

        /// <summary>Top-P sampling for sub-talker.</summary>
        public float SubtalkerTopP { get; set; } = 1.0f;

        /// <summary>Temperature for sub-talker.</summary>
        public float SubtalkerTemperature { get; set; } = 0.9f;

        /// <summary>
        /// Checks the sampling settings of the talker and the sub-talker,
        /// <see cref="MaxNewTokens"/> (greater than 0), and <see cref="ReferenceSampleRate"/>
        /// (greater than 0 when <see cref="ReferenceAudio"/> is set).
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
        public override void Validate()
        {
            base.Validate();
            OptionChecks.Positive(MaxNewTokens, nameof(MaxNewTokens));
            OptionChecks.Sampling(SubtalkerDoSample, SubtalkerTemperature, SubtalkerTopK, SubtalkerTopP, "Subtalker");
            if (ReferenceAudio?.Length > 0)
                OptionChecks.Positive(ReferenceSampleRate, nameof(ReferenceSampleRate));
        }

        /// <summary>Returns a copy of these options with <see cref="Text"/> replaced.</summary>
        internal SynthesisOptions WithText(string text)
        {
            var copy = (SynthesisOptions)MemberwiseClone();
            copy.Text = text;
            return copy;
        }

        /// <summary>
        /// Returns streaming options for <paramref name="text"/>. Streaming settings are kept when these
        /// options are already <see cref="StreamingOptions"/>, and use their defaults otherwise.
        /// </summary>
        internal StreamingOptions ToStreaming(string text)
        {
            if (this is StreamingOptions streaming)
            {
                var clone = (StreamingOptions)streaming.MemberwiseClone();
                clone.Text = text;
                return clone;
            }

            return new StreamingOptions
            {
                Text = text,
                ReferenceAudio = ReferenceAudio,
                ReferenceSampleRate = ReferenceSampleRate,
                ReferenceText = ReferenceText,
                Language = Language,
                Speaker = Speaker,
                Instruct = Instruct,
                XVectorOnly = XVectorOnly,
                MaxNewTokens = MaxNewTokens,
                SubtalkerDoSample = SubtalkerDoSample,
                SubtalkerTopK = SubtalkerTopK,
                SubtalkerTopP = SubtalkerTopP,
                SubtalkerTemperature = SubtalkerTemperature,
                Temperature = Temperature,
                TopK = TopK,
                TopP = TopP,
                RepetitionPenalty = RepetitionPenalty,
                DoSample = DoSample,
                Seed = Seed
            };
        }
    }

    /// <summary>
    /// Extended options for streaming audio generation.
    /// </summary>
    public class StreamingOptions : SynthesisOptions
    {
    /// <summary>
    /// Number of codec frames per streaming chunk. Lower values reduce latency
    /// but increase overhead. At 12 Hz, each frame is ~83 ms. Default: 10 frames.
    /// </summary>
    public int ChunkSizeFrames { get; set; } = 10;

        /// <summary>
        /// If true, each <see cref="StreamingChunk"/> includes decoded audio.
        /// If false, only raw codec codes are yielded (caller must decode).
        /// Default: true.
        /// </summary>
        public bool DecodeChunks { get; set; } = true;

        /// <summary>
        /// Number of codec frames from the previous chunk to include as overlap context
        /// when decoding each streaming chunk. The overlapping audio regions are
        /// crossfaded to eliminate boundary artifacts caused by the codec decoder's
        /// convolutional receptive field.
        /// <para>
        /// Set to 0 to disable overlap (original behavior - may produce audible clicks
        /// at chunk boundaries). Values of 2–3 typically eliminate artifacts without
        /// significant latency cost. Must be less than <see cref="ChunkSizeFrames"/>.
        /// </para>
        /// Default: 3 frames.
        /// </summary>
        public int OverlapFrames { get; set; } = 3;

        /// <summary>
        /// Checks the synthesis settings, that <see cref="ChunkSizeFrames"/> is greater than 0,
        /// and that <see cref="OverlapFrames"/> is 0 or more and less than <see cref="ChunkSizeFrames"/>.
        /// </summary>
        /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
        public override void Validate()
        {
            base.Validate();
            OptionChecks.Positive(ChunkSizeFrames, nameof(ChunkSizeFrames));
            if (OverlapFrames < 0 || OverlapFrames >= ChunkSizeFrames)
                throw new ArgumentOutOfRangeException(nameof(OverlapFrames), OverlapFrames,
                    $"OverlapFrames must be 0 or more and less than ChunkSizeFrames ({ChunkSizeFrames}).");
        }
    }

    /// <summary>
    /// Options for batch generation of multiple texts.
    /// </summary>
    public class BatchSynthesisOptions
    {
        /// <summary>List of per-item synthesis options. Each item is processed in parallel within the model.</summary>
        public IReadOnlyList<SynthesisOptions> Items { get; set; } = [];

        /// <summary>
        /// Maximum new tokens across all items. Shorter sequences are padded to this length
        /// unless they hit EOS earlier. If null, uses the max of all individual MaxNewTokens.
        /// </summary>
        public int? MaxNewTokens { get; set; }
    }
#endregion