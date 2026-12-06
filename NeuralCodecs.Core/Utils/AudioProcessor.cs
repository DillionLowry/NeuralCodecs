using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using NAudio.Extras;
using System.IO;

namespace NeuralCodecs.Orpheus
{
    /// <summary>
    /// Provides audio processing capabilities for enhancing TTS output.
    /// </summary>
    public class AudioProcessor
    {
        // Cache of breathing sound samples
        private readonly Dictionary<BreathingType, byte[]> _breathingAudioCache = new Dictionary<BreathingType, byte[]>();
        private readonly Random _random = new Random();
        private readonly Dictionary<string, byte[]> _audioEffectsCache = new();
        private readonly Dictionary<string, byte[]> _backgroundMusicCache = new();
        
        /// <summary>
        /// Initializes a new instance of the AudioProcessor class.
        /// </summary>
        public AudioProcessor()
        {
            LoadDefaultAudioEffects();
        }
        
        /// <summary>
        /// Loads default audio effects into the cache
        /// </summary>
        private void LoadDefaultAudioEffects()
        {
            // This method would normally load audio effects from a resource directory
            // For now, it's just a placeholder
        }
        
        ///// <summary>
        ///// Applies audio processing effects based on TTS options.
        ///// </summary>
        ///// <param name="audioData">Raw audio byte data (16-bit PCM)</param>
        ///// <param name="options">TTS options specifying which effects to apply</param>
        ///// <returns>Processed audio byte data</returns>
        //public byte[] ProcessAudio(byte[] audioData, TTSOptions options)
        //{
        //    if (audioData == null || audioData.Length == 0)
        //        return Array.Empty<byte>();
                
        //    // Apply volume adjustment
        //    if (options.Volume != 100)
        //    {
        //        audioData = AdjustVolume(audioData, options.Volume / 100.0f);
        //    }
            
        //    // Apply pitch shifting
        //    if (Math.Abs(options.PitchFactor - 1.0f) > 0.01f)
        //    {
        //        audioData = AdjustPitch(audioData, options.PitchFactor);
        //    }
            
        //    // Apply speech rate adjustment
        //    if (Math.Abs(options.SpeechRate - 1.0f) > 0.01f)
        //    {
        //        audioData = AdjustSpeechRate(audioData, options.SpeechRate);
        //    }
            
        //    // Apply background music if enabled
        //    if (options.EnableBackgroundMusic && !string.IsNullOrEmpty(options.BackgroundMusicPath))
        //    {
        //        audioData = AddBackgroundMusic(audioData, options.BackgroundMusicPath, options.BackgroundMusicVolume / 100.0f);
        //    }
            
        //    // Apply additional audio effects
        //    if (options.EnableAudioEffects && options.AudioEffects != null && options.AudioEffects.Count > 0)
        //    {
        //        foreach (var effect in options.AudioEffects)
        //        {
        //            audioData = ApplyAudioEffect(audioData, effect);
        //        }
        //    }
            
        //    return audioData;
        //}
        
        ///// <summary>
        ///// Adds breathing effects to audio at appropriate places.
        ///// </summary>
        ///// <param name="text">Input text for analysis</param>
        ///// <param name="audioData">Raw audio data</param>
        ///// <param name="sampleRate">Audio sample rate</param>
        ///// <param name="options">TTS options</param>
        ///// <returns>Audio data with breathing effects added</returns>
        //public byte[] AddBreathingEffects(string text, byte[] audioData, int sampleRate, TTSOptions options)
        //{
        //    if (string.IsNullOrEmpty(text) || audioData == null || audioData.Length == 0)
        //        return audioData ?? Array.Empty<byte>();
                
        //    byte[] breathingSound = GetBreathingSample();
        //    if (breathingSound == null || breathingSound.Length == 0)
        //        return audioData;
                
        //    // Simple heuristic: add a breath at the beginning of speech
        //    using (var outputStream = new MemoryStream())
        //    {
        //        // Write breathing sound (attenuated)
        //        breathingSound = AdjustVolume(breathingSound, 0.7f); // Soften breathing
        //        outputStream.Write(breathingSound, 0, breathingSound.Length);
                
        //        // Write original audio
        //        outputStream.Write(audioData, 0, audioData.Length);
                
        //        return outputStream.ToArray();
        //    }
        //}
        
        /// <summary>
        /// Gets a breathing sound sample of the specified type.
        /// </summary>
        private byte[] GetBreathingSample()
        {

            // For now, we'll generate a simple "breath" sound synthetically
            
            // Generate 0.3 seconds of white noise with a fade-in/fade-out envelope
            int sampleRate = 24000;
            int length = (int)(sampleRate * 0.3); // 0.3 seconds
            float[] samples = new float[length];
            
            // Fill with white noise
            Random random = new Random();
            for (int i = 0; i < length; i++)
            {
                // Apply envelope (fade in and out)
                float envelope = 1.0f;
                if (i < length * 0.3f) // Fade in
                    envelope = i / (length * 0.3f);
                else if (i > length * 0.7f) // Fade out
                    envelope = (length - i) / (length * 0.3f);
                    
                // White noise with envelope
                samples[i] = (float)((random.NextDouble() * 2 - 1) * 0.1f * envelope);
            }
            
            // Convert to 16-bit PCM
            byte[] result = new byte[samples.Length * 2];
            for (int i = 0; i < samples.Length; i++)
            {
                // Convert float to Int16
                short value = (short)(samples[i] * short.MaxValue);
                byte[] bytes = BitConverter.GetBytes(value);
                result[i * 2] = bytes[0];
                result[i * 2 + 1] = bytes[1];
            }
            
            return result;
        }
        
        /// <summary>
        /// Adjusts the volume of audio data.
        /// </summary>
        /// <param name="audioData">Raw PCM audio data</param>
        /// <param name="volumeFactor">Volume factor (1.0 = no change)</param>
        /// <returns>Volume-adjusted audio data</returns>
        public byte[] AdjustVolume(byte[] audioData, float volumeFactor)
        {
            if (audioData == null || audioData.Length < 2)
                return audioData ?? Array.Empty<byte>();
                
            if (Math.Abs(volumeFactor - 1.0f) < 0.01f)
                return audioData;
                
            // Assuming 16-bit PCM
            byte[] result = new byte[audioData.Length];
            
            for (int i = 0; i < audioData.Length; i += 2)
            {
                short sample = BitConverter.ToInt16(audioData, i);
                float adjusted = sample * volumeFactor;
                
                // Clamp to prevent overflow
                adjusted = Math.Clamp(adjusted, short.MinValue, short.MaxValue);
                
                byte[] bytes = BitConverter.GetBytes((short)adjusted);
                result[i] = bytes[0];
                result[i + 1] = bytes[1];
            }
            
            return result;
        }
        
        /// <summary>
        /// Adjusts the pitch of audio data.
        /// </summary>
        /// <param name="audioData">Raw PCM audio data</param>
        /// <param name="pitchFactor">Pitch factor (1.0 = no change)</param>
        /// <returns>Pitch-shifted audio data</returns>
        public byte[] AdjustPitch(byte[] audioData, float pitchFactor)
        {
            if (audioData == null || audioData.Length < 2)
                return audioData ?? Array.Empty<byte>();
                
            if (Math.Abs(pitchFactor - 1.0f) < 0.01f)
                return audioData;
                
            // Convert byte array to float samples for processing
            float[] floatSamples = ConvertToFloatSamples(audioData);
            
            // Create source provider from float array
            var sourceProvider = new SampleProviderFromArray(floatSamples, 24000, 1);
            
            // Apply pitch shifting
            var pitchProvider = new PitchShiftingSampleProvider(sourceProvider, pitchFactor);
            
            // Read the processed samples
            float[] outputSamples = new float[floatSamples.Length];
            int samplesRead = pitchProvider.Read(outputSamples, 0, outputSamples.Length);
            
            // Convert back to bytes
            return ConvertToByteArray(outputSamples, samplesRead);
        }
        
        /// <summary>
        /// Adjusts the speech rate without affecting pitch.
        /// </summary>
        /// <param name="audioData">Raw PCM audio data</param>
        /// <param name="rateRatio">Rate ratio (1.0 = no change)</param>
        /// <returns>Rate-adjusted audio data</returns>
        public byte[] AdjustSpeechRate(byte[] audioData, float rateRatio)
        {
            if (audioData == null || audioData.Length < 2)
                return audioData ?? Array.Empty<byte>();
                
            if (Math.Abs(rateRatio - 1.0f) < 0.01f)
                return audioData;
                
            // For speech rate adjustment, we'll use a basic approach:
            // 1. If speeding up, skip samples
            // 2. If slowing down, duplicate samples
            
            // Assuming 16-bit PCM
            if (rateRatio > 1.0f)
            {
                // Speed up: take samples at intervals
                int newLength = (int)(audioData.Length / rateRatio);
                newLength = newLength - (newLength % 2); // Ensure even length for 16-bit samples
                
                byte[] result = new byte[newLength];
                
                for (int i = 0; i < newLength; i += 2)
                {
                    int sourceIdx = (int)(i * rateRatio);
                    if (sourceIdx < audioData.Length - 1)
                    {
                        result[i] = audioData[sourceIdx];
                        result[i + 1] = audioData[sourceIdx + 1];
                    }
                }
                
                return result;
            }
            else
            {
                // Slow down: duplicate samples
                int newLength = (int)(audioData.Length / rateRatio);
                newLength = newLength - (newLength % 2); // Ensure even length for 16-bit samples
                
                byte[] result = new byte[newLength];
                
                for (int i = 0; i < newLength; i += 2)
                {
                    int sourceIdx = (int)(i * rateRatio);
                    if (sourceIdx < audioData.Length - 1)
                    {
                        result[i] = audioData[sourceIdx];
                        result[i + 1] = audioData[sourceIdx + 1];
                    }
                }
                
                return result;
            }
        }
        
        /// <summary>
        /// Reads an audio file, averages its channels to mono, and resamples it with
        /// <see cref="NeuralCodecs.Core.Audio.AudioResampler.Resample(float[], int, int)"/>.
        /// </summary>
        /// <param name="path">Path to an audio file NAudio can read</param>
        /// <param name="targetSampleRate">Output sample rate in Hz</param>
        /// <returns>Mono samples at <paramref name="targetSampleRate"/></returns>
        private static float[] LoadMonoAudio(string path, int targetSampleRate)
        {
            using var reader = new AudioFileReader(path);
            int channels = reader.WaveFormat.Channels;
            int sourceRate = reader.WaveFormat.SampleRate;
            var samples = new List<float>();
            var buffer = new float[8192 * channels];
            int read;
            while ((read = reader.Read(buffer, 0, buffer.Length)) > 0)
                samples.AddRange(buffer.AsSpan(0, read));

            var mono = channels > 1
                ? NeuralCodecs.Core.Utils.AudioUtils.ConvertToMono(samples.ToArray(), channels)
                : samples.ToArray();
            return NeuralCodecs.Core.Audio.AudioResampler.Resample(mono, sourceRate, targetSampleRate);
        }

        /// <summary>
        /// Mixes the TTS audio with background music.
        /// </summary>
        /// <param name="speechProvider">TTS speech audio provider</param>
        /// <param name="musicPath">Path to background music file</param>
        /// <param name="musicVolume">Volume of the music (0.0 to 1.0)</param>
        /// <returns>Mixed audio with speech and music</returns>
        public byte[] AddBackgroundMusic(byte[] audioData, string musicPath, float musicVolume)
        {
            if (audioData == null || audioData.Length < 2)
                return audioData ?? Array.Empty<byte>();
                
            if (string.IsNullOrEmpty(musicPath) || musicVolume <= 0)
                return audioData;
                
            // Try to get from cache first
            byte[] musicData;
            if (_backgroundMusicCache.TryGetValue(musicPath, out var cachedMusic))
            {
                musicData = cachedMusic;
            }
            else
            {
                // Load music file
                try
                {
                    // Convert to 16-bit mono PCM at the speech sample rate
                    var music = LoadMonoAudio(musicPath, 24000);
                    for (int i = 0; i < music.Length; i++)
                        music[i] = Math.Clamp(music[i], -1f, 1f);
                    musicData = NeuralCodecs.Core.Utils.AudioUtils.FloatArrayToAudioBytes(music, 16, 1);

                    // Cache for future use
                    _backgroundMusicCache[musicPath] = musicData;
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Error loading background music: {ex.Message}");
                    return audioData;
                }
            }
            
            // If we have background music, mix it with speech
            if (musicData != null && musicData.Length > 0)
            {
                return MixAudio(audioData, musicData, musicVolume);
            }
            
            return audioData;
        }
        
        /// <summary>
        /// Applies a specific audio effect to the speech.
        /// </summary>
        /// <param name="audioData">Raw PCM audio data</param>
        /// <param name="effect">The effect to apply</param>
        /// <returns>Audio with effect applied</returns>
        public byte[] ApplyAudioEffect(byte[] audioData, string effect)
        {
            if (audioData == null || audioData.Length == 0)
                return Array.Empty<byte>();
                
            if (string.IsNullOrEmpty(effect))
                return audioData;
                
            // Apply different effects based on name
            return effect.ToLower() switch
            {
                "echo" => ApplyEchoEffect(audioData),
                "reverb" => ApplyReverbEffect(audioData),
                "telephone" => ApplyTelephoneEffect(audioData),
                "radio" => ApplyRadioEffect(audioData),
                _ => audioData
            };
        }
        
        /// <summary>
        /// Applies an echo effect to the audio.
        /// </summary>
        /// <param name="audioData">Raw PCM audio data</param>
        /// <returns>Audio with echo effect</returns>
        private byte[] ApplyEchoEffect(byte[] audioData)
        {
            if (audioData == null || audioData.Length < 4)
                return audioData ?? Array.Empty<byte>();
                
            // Simple echo implementation: add delayed version at lower volume
            int delaySamples = 8000; // ~0.33 sec at 24kHz
            float echoVolume = 0.3f;
            
            byte[] result = new byte[audioData.Length];
            Array.Copy(audioData, result, audioData.Length);
            
            // Assuming 16-bit PCM
            for (int i = delaySamples * 2; i < audioData.Length; i += 2)
            {
                short originalSample = BitConverter.ToInt16(result, i);
                short delaySample = BitConverter.ToInt16(audioData, i - delaySamples * 2);
                
                float mixed = originalSample + delaySample * echoVolume;
                mixed = Math.Clamp(mixed, short.MinValue, short.MaxValue);
                
                byte[] bytes = BitConverter.GetBytes((short)mixed);
                result[i] = bytes[0];
                result[i + 1] = bytes[1];
            }
            
            return result;
        }
        
        /// <summary>
        /// Applies a reverb effect to the audio.
        /// </summary>
        /// <param name="audioData">Raw PCM audio data</param>
        /// <returns>Audio with reverb effect</returns>
        private byte[] ApplyReverbEffect(byte[] audioData)
        {
            if (audioData == null || audioData.Length < 4)
                return audioData ?? Array.Empty<byte>();
                
            // Simplified reverb: multiple echoes at different delays and volumes
            int[] delays = { 1000, 2000, 3500, 5000 }; // Delay times in samples
            float[] volumes = { 0.3f, 0.2f, 0.1f, 0.05f }; // Corresponding volumes
            
            byte[] result = new byte[audioData.Length];
            Array.Copy(audioData, result, audioData.Length);
            
            // For each delay component
            for (int d = 0; d < delays.Length; d++)
            {
                int delay = delays[d];
                float volume = volumes[d];
                
                // Assuming 16-bit PCM
                for (int i = delay * 2; i < audioData.Length; i += 2)
                {
                    short originalSample = BitConverter.ToInt16(result, i);
                    short delaySample = BitConverter.ToInt16(audioData, i - delay * 2);
                    
                    float mixed = originalSample + delaySample * volume;
                    mixed = Math.Clamp(mixed, short.MinValue, short.MaxValue);
                    
                    byte[] bytes = BitConverter.GetBytes((short)mixed);
                    result[i] = bytes[0];
                    result[i + 1] = bytes[1];
                }
            }
            
            return result;
        }
        
        /// <summary>
        /// Applies a telephone effect (narrow band) to the audio.
        /// </summary>
        /// <param name="audioData">Raw PCM audio data</param>
        /// <returns>Audio with telephone effect</returns>
        private byte[] ApplyTelephoneEffect(byte[] audioData)
        {
            if (audioData == null || audioData.Length < 4)
                return audioData ?? Array.Empty<byte>();
                
            // Simple telephone effect: bandpass filter + slight distortion
            // Convert to float samples
            float[] samples = ConvertToFloatSamples(audioData);
            
            // Apply bandpass filter (300-3400 Hz typical for telephone)
            // This is a simplified approximation
            float[] filtered = new float[samples.Length];
            float a = 0.2f; // Filter coefficient
            
            filtered[0] = samples[0] * a;
            for (int i = 1; i < samples.Length; i++)
            {
                filtered[i] = a * samples[i] + (1 - a) * filtered[i - 1];
            }
            
            // Add slight distortion
            for (int i = 0; i < filtered.Length; i++)
            {
                filtered[i] = Math.Clamp(filtered[i] * 1.2f, -0.9f, 0.9f);
            }
            
            // Convert back to bytes
            return ConvertToByteArray(filtered, filtered.Length);
        }
        
        /// <summary>
        /// Applies a radio effect to the audio.
        /// </summary>
        /// <param name="audioData">Raw PCM audio data</param>
        /// <returns>Audio with radio effect</returns>
        private byte[] ApplyRadioEffect(byte[] audioData)
        {
            if (audioData == null || audioData.Length < 4)
                return audioData ?? Array.Empty<byte>();
                
            // Radio effect: bandpass filter + noise + distortion
            // Convert to float samples
            float[] samples = ConvertToFloatSamples(audioData);
            
            // Apply bandpass filter
            float[] filtered = new float[samples.Length];
            float a = 0.3f; // Filter coefficient
            
            filtered[0] = samples[0] * a;
            for (int i = 1; i < samples.Length; i++)
            {
                filtered[i] = a * samples[i] + (1 - a) * filtered[i - 1];
            }
            
            // Add noise and distortion
            Random random = new Random();
            for (int i = 0; i < filtered.Length; i++)
            {
                // Add noise
                float noise = (float)((random.NextDouble() * 2 - 1) * 0.05f);
                
                // Apply distortion and mix with noise
                filtered[i] = (float)((Math.Tanh(filtered[i] * 1.5f) * 0.7f) + noise);
            }
            
            // Convert back to bytes
            return ConvertToByteArray(filtered, filtered.Length);
        }
        
        /// <summary>
        /// Mixes two audio streams with specified volume for the second stream.
        /// </summary>
        /// <param name="primary">Primary audio data (speech)</param>
        /// <param name="secondary">Secondary audio data (music)</param>
        /// <param name="secondaryVolume">Volume for secondary audio</param>
        /// <returns>Mixed audio data</returns>
        private byte[] MixAudio(byte[] primary, byte[] secondary, float secondaryVolume)
        {
            if (primary == null || primary.Length == 0)
                return primary ?? Array.Empty<byte>();
                
            if (secondary == null || secondary.Length == 0 || secondaryVolume <= 0)
                return primary;
                
            byte[] result = new byte[primary.Length];
            int secondaryOffset = 0;
            
            // Assuming 16-bit PCM
            for (int i = 0; i < primary.Length; i += 2)
            {
                short primarySample = BitConverter.ToInt16(primary, i);
                
                // Get secondary sample (loop if needed)
                short secondarySample = 0;
                if (secondaryOffset < secondary.Length - 1)
                {
                    secondarySample = BitConverter.ToInt16(secondary, secondaryOffset);
                    secondaryOffset += 2;
                }
                else
                {
                    secondaryOffset = 0;
                    secondarySample = BitConverter.ToInt16(secondary, secondaryOffset);
                    secondaryOffset += 2;
                }
                
                // Mix samples
                float mixed = primarySample + secondarySample * secondaryVolume;
                mixed = Math.Clamp(mixed, short.MinValue, short.MaxValue);
                
                byte[] bytes = BitConverter.GetBytes((short)mixed);
                result[i] = bytes[0];
                result[i + 1] = bytes[1];
            }
            
            return result;
        }
        
        /// <summary>
        /// Converts PCM byte array to float array for processing.
        /// </summary>
        /// <param name="audioData">Raw PCM audio data</param>
        /// <returns>Float samples array</returns>
        private float[] ConvertToFloatSamples(byte[] audioData)
        {
            if (audioData == null || audioData.Length < 2)
                return Array.Empty<float>();
                
            // Assuming 16-bit PCM
            int sampleCount = audioData.Length / 2;
            float[] result = new float[sampleCount];
            
            for (int i = 0; i < sampleCount; i++)
            {
                short sample = BitConverter.ToInt16(audioData, i * 2);
                result[i] = sample / (float)short.MaxValue;
            }
            
            return result;
        }
        
        /// <summary>
        /// Converts float array back to PCM byte array.
        /// </summary>
        /// <param name="samples">Float samples</param>
        /// <param name="length">Number of samples to convert</param>
        /// <returns>Raw PCM audio data</returns>
        private byte[] ConvertToByteArray(float[] samples, int length)
        {
            if (samples == null || length <= 0)
                return Array.Empty<byte>();
                
            length = Math.Min(length, samples.Length);
            byte[] result = new byte[length * 2];
            
            for (int i = 0; i < length; i++)
            {
                // Clamp to [-1.0, 1.0]
                float clamped = Math.Clamp(samples[i], -1.0f, 1.0f);
                
                // Convert to Int16
                short value = (short)(clamped * short.MaxValue);
                byte[] bytes = BitConverter.GetBytes(value);
                
                result[i * 2] = bytes[0];
                result[i * 2 + 1] = bytes[1];
            }
            
            return result;
        }
        
        /// <summary>
        /// Simple sample provider that reads samples from an array.
        /// </summary>
        private class SampleProviderFromArray : ISampleProvider
        {
            private readonly float[] _samples;
            private readonly int _sampleRate;
            private readonly int _channels;
            private int _position;
            
            public SampleProviderFromArray(float[] samples, int sampleRate, int channels)
            {
                _samples = samples ?? throw new ArgumentNullException(nameof(samples));
                _sampleRate = sampleRate;
                _channels = channels;
                _position = 0;
            }
            
            public WaveFormat WaveFormat => WaveFormat.CreateIeeeFloatWaveFormat(_sampleRate, _channels);
            
            public int Read(float[] buffer, int offset, int count)
            {
                int samplesAvailable = Math.Min(count, _samples.Length - _position);
                if (samplesAvailable > 0)
                {
                    Array.Copy(_samples, _position, buffer, offset, samplesAvailable);
                    _position += samplesAvailable;
                }
                return samplesAvailable;
            }
        }
        
        /// <summary>
        /// Applies a simple reverb effect to the audio.
        /// </summary>
        /// <param name="source">Input audio sample provider</param>
        /// <param name="reverbAmount">Reverb amount from 0.0 to 1.0</param>
        /// <returns>Audio with reverb effect applied</returns>
        private ISampleProvider ApplyReverbEffect(ISampleProvider source, float reverbAmount)
        {
            // A very simple implementation of reverb using delay and feedback
            float delayMs = 30 + reverbAmount * 100; // 30-130ms delay
            float decay = 0.2f + reverbAmount * 0.6f; // 0.2-0.8 decay factor
            
            // Create a simple feedback delay
            var delayProvider = new DelayFeedbackSampleProvider(source, delayMs, decay);
            
            // Mix original and delayed signals
            float wetRatio = reverbAmount * 0.5f; // Limit wet signal to 50% max
            var mixer = new MixingSampleProvider(new[] { 
                new VolumeSampleProvider(source) { Volume = 1.0f - wetRatio },
                new VolumeSampleProvider(delayProvider) { Volume = wetRatio }
            });
            
            return mixer;
        }
        
        /// <summary>
        /// Mixes the TTS audio with background music.
        /// </summary>
        /// <param name="speechProvider">TTS speech audio provider</param>
        /// <param name="musicPath">Path to background music file</param>
        /// <param name="musicVolume">Volume of the music (0.0 to 1.0)</param>
        /// <returns>Mixed audio with speech and music</returns>
        private ISampleProvider MixWithBackgroundMusic(ISampleProvider speechProvider, string musicPath, 
            float musicVolume)
        {
            // Load the music file
            AudioFileReader musicReader = new AudioFileReader(musicPath);
            
            // Adjust to match the speech format
            var musicProvider = musicReader.ToSampleProvider();
            if (musicProvider.WaveFormat.Channels != speechProvider.WaveFormat.Channels ||
                musicProvider.WaveFormat.SampleRate != speechProvider.WaveFormat.SampleRate)
            {
                musicReader.Dispose();
                var targetRate = speechProvider.WaveFormat.SampleRate;
                musicProvider = new NeuralCodecs.Core.Utils.NAudioUtils.FloatArraySampleProvider(
                    WaveFormat.CreateIeeeFloatWaveFormat(targetRate, 1), LoadMonoAudio(musicPath, targetRate));
            }
            
            // Make music loop if it's shorter than speech
            var loopingMusicProvider = new LoopingSampleProvider(musicProvider)
            {
                EnableLooping = true
            };
            
            // Apply volume adjustment to music
            var volumeAdjustedMusic = new VolumeSampleProvider(loopingMusicProvider)
            {
                Volume = musicVolume
            };
            
            // Mix speech and music
            var mixer = new MixingSampleProvider(new[] { speechProvider, volumeAdjustedMusic });
            
            return mixer;
        }
        
        
        /// <summary>
        /// Detects potential points in the text where breathing would naturally occur.
        /// </summary>
        private List<int> DetectPausePoints(string text, int audioLength)
        {
            List<int> points = new List<int>();
            
            // Simple implementation: find punctuation and consider these as breathing points
            if (string.IsNullOrEmpty(text))
                return points;
                
            // Find all punctuation occurrences
            var matches = System.Text.RegularExpressions.Regex.Matches(text, @"[,.;:!?]");
            
            foreach (System.Text.RegularExpressions.Match match in matches)
            {
                // Estimate position in audio
                double position = (double)match.Index / text.Length;
                int audioPosition = (int)(position * audioLength);
                
                // Add as a potential breathing point
                points.Add(audioPosition);
            }
            
            return points;
        }
    }

    /// <summary>
    /// Types of breathing sounds for TTS synthesis.
    /// </summary>
    public enum BreathingType
    {
        InhaleNormal,
        ExhaleNormal,
        InhaleDeep,
        ExhaleDeep,
        InhaleSoft,
        ExhaleSoft,
    }
    
    /// <summary>
    /// Provides a delay effect with feedback for reverb simulation.
    /// </summary>
    internal class DelayFeedbackSampleProvider : ISampleProvider
    {
        private readonly ISampleProvider _source;
        private readonly int _delaySamples;
        private readonly float _feedback;
        private readonly float[] _delayBuffer;
        private int _delayPosition;
        
        /// <summary>
        /// Initializes a new instance of the DelayFeedbackSampleProvider class.
        /// </summary>
        /// <param name="source">The source sample provider</param>
        /// <param name="delayMilliseconds">Delay time in milliseconds</param>
        /// <param name="feedback">Feedback coefficient (0.0 to 1.0)</param>
        public DelayFeedbackSampleProvider(ISampleProvider source, float delayMilliseconds, float feedback)
        {
            _source = source ?? throw new ArgumentNullException(nameof(source));
            _feedback = Math.Max(0, Math.Min(0.95f, feedback)); // Limit feedback to avoid runaway
            
            // Calculate delay in samples
            _delaySamples = (int)(source.WaveFormat.SampleRate * delayMilliseconds / 1000);
            _delayBuffer = new float[_delaySamples];
            _delayPosition = 0;
        }
        
        /// <summary>
        /// Gets the WaveFormat of this sample provider.
        /// </summary>
        public WaveFormat WaveFormat => _source.WaveFormat;
        
        /// <summary>
        /// Reads from this provider.
        /// </summary>
        public int Read(float[] buffer, int offset, int count)
        {
            // Read from source
            int samplesRead = _source.Read(buffer, offset, count);
            
            // Apply delay and feedback
            for (int i = 0; i < samplesRead; i++)
            {
                // Get the delayed sample
                float delaySample = _delayBuffer[_delayPosition];
                
                // Mix source with feedback
                float sample = buffer[offset + i];
                buffer[offset + i] += delaySample;
                
                // Update delay buffer with feedback
                _delayBuffer[_delayPosition] = sample + delaySample * _feedback;
                
                // Move to next delay position
                _delayPosition = (_delayPosition + 1) % _delaySamples;
            }
            
            return samplesRead;
        }
    }
    
    /// <summary>
    /// Provides a looping sample source for background music.
    /// </summary>
    internal class LoopingSampleProvider : ISampleProvider
    {
        private readonly ISampleProvider _source;
        private readonly float[] _sourceBuffer;
        private int _position;
        private readonly int _sourceLength;
        private bool _enableLooping;
        
        /// <summary>
        /// Initializes a new instance of the LoopingSampleProvider class.
        /// </summary>
        public LoopingSampleProvider(ISampleProvider source)
        {
            _source = source ?? throw new ArgumentNullException(nameof(source));
            
            // Read the entire source into memory for looping
            using (var memoryStream = new MemoryStream())
            {
                WaveFileWriter.WriteWavFileToStream(memoryStream, source.ToWaveProvider16());
                memoryStream.Position = 0;
                
                // Skip WAV header
                memoryStream.Seek(44, SeekOrigin.Begin);
                
                // Read samples
                var buffer = new byte[memoryStream.Length - 44];
                memoryStream.Read(buffer, 0, buffer.Length);
                
                // Convert to float array
                _sourceBuffer = new float[buffer.Length / 2];
                for (int i = 0; i < _sourceBuffer.Length; i++)
                {
                    short sample = BitConverter.ToInt16(buffer, i * 2);
                    _sourceBuffer[i] = sample / 32768f;
                }
                
                _sourceLength = _sourceBuffer.Length;
                _position = 0;
            }
        }
        
        /// <summary>
        /// Gets or sets a value indicating whether looping is enabled.
        /// </summary>
        public bool EnableLooping { get => _enableLooping; set => _enableLooping = value; }
        
        /// <summary>
        /// Gets the WaveFormat of this sample provider.
        /// </summary>
        public WaveFormat WaveFormat => _source.WaveFormat;
        
        /// <summary>
        /// Reads from this provider.
        /// </summary>
        public int Read(float[] buffer, int offset, int count)
        {
            int outputCount = 0;
            
            while (outputCount < count)
            {
                if (_position >= _sourceLength)
                {
                    if (!_enableLooping)
                    {
                        // End of source and not looping
                        break;
                    }
                    
                    // Reset to start for loop
                    _position = 0;
                }
                
                // Copy from source buffer
                int toCopy = Math.Min(count - outputCount, _sourceLength - _position);
                Array.Copy(_sourceBuffer, _position, buffer, offset + outputCount, toCopy);
                
                _position += toCopy;
                outputCount += toCopy;
            }
            
            return outputCount;
        }
    }
}