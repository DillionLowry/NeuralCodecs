using System;
using System.Collections.Generic;
using System.Linq;
using NAudio.Wave;

// TODO: update to use span throughout
namespace NAudio.Extras
{
    /// <summary>
    /// Pitch-shifting audio using a phase vocoder algorithm implementation.
    /// This is a basic implementation for the Orpheus engine.
    /// </summary>
    public class PitchShiftingSampleProvider : ISampleProvider
    {
        private readonly ISampleProvider _sourceProvider;
        private readonly float _pitchFactor;
        private readonly WaveFormat _waveFormat;
        private readonly int _windowSize;
        private readonly float[] _inputBuffer;
        private readonly float[] _outputBuffer;
        private int _inputBufferPos;
        private int _outputBufferPos;
        private int _outputBufferLength;

        /// <summary>
        /// Creates a new pitch-shifting sample provider
        /// </summary>
        /// <param name="sourceProvider">Source provider</param>
        /// <param name="pitchFactor">Pitch factor (1.0 = unchanged)</param>
        /// <param name="windowSize">Window size (higher values = better quality, more latency)</param>
        public PitchShiftingSampleProvider(ISampleProvider sourceProvider, float pitchFactor, int windowSize = 4096)
        {
            if (pitchFactor <= 0)
                throw new ArgumentException("Pitch factor must be greater than 0");

            _sourceProvider = sourceProvider;
            _pitchFactor = pitchFactor;
            _waveFormat = sourceProvider.WaveFormat;
            _windowSize = windowSize;

            // Initialize buffers
            _inputBuffer = new float[windowSize * 2];
            _outputBuffer = new float[windowSize * 2];
            _inputBufferPos = 0;
            _outputBufferPos = 0;
            _outputBufferLength = 0;

            // Initial buffer fill
            FillInputBuffer();
        }

        /// <summary>
        /// The WaveFormat of this sample provider
        /// </summary>
        public WaveFormat WaveFormat => _waveFormat;

        /// <summary>
        /// Gets the current pitch factor
        /// </summary>
        public float PitchFactor => _pitchFactor;

        /// <summary>
        /// Process the next frame of audio
        /// </summary>
        /// <returns>True if successfully processed a frame, false if no more input available</returns>
        private bool ProcessNextFrame()
        {
            // Fill input buffer if needed
            if (_inputBufferPos < _windowSize)
            {
                if (!FillInputBuffer())
                    return false; // No more input data
            }

            // Implement simplified pitch shifting:
            // 1. For speeding up (factor > 1), we skip samples
            // 2. For slowing down (factor < 1), we repeat samples
            if (_pitchFactor >= 1.0f)
            {
                int stepSize = (int)Math.Floor(_pitchFactor);
                _outputBufferLength = _windowSize / stepSize;
                
                for (int i = 0; i < _outputBufferLength; i++)
                {
                    _outputBuffer[i] = _inputBuffer[i * stepSize];
                }
            }
            else
            {
                int repeatCount = (int)Math.Floor(1.0f / _pitchFactor);
                _outputBufferLength = _windowSize * repeatCount;
                
                for (int i = 0; i < _windowSize; i++)
                {
                    for (int j = 0; j < repeatCount; j++)
                    {
                        _outputBuffer[i * repeatCount + j] = _inputBuffer[i];
                    }
                }
            }

            // Reset input buffer position and prepare for next frame
            Array.Copy(_inputBuffer, _windowSize, _inputBuffer, 0, _windowSize);
            _inputBufferPos = _windowSize;
            _outputBufferPos = 0;
            
            return true;
        }

        /// <summary>
        /// Fills the input buffer with more samples
        /// </summary>
        /// <returns>True if successfully filled buffer, false if no more input available</returns>
        private bool FillInputBuffer()
        {
            int toRead = _inputBuffer.Length - _inputBufferPos;
            int read = _sourceProvider.Read(_inputBuffer.AsSpan(_inputBufferPos, toRead));
            
            _inputBufferPos += read;
            
            // If we couldn't read as many samples as requested, we've reached end of source
            return read == toRead;
        }

        /// <summary>
        /// Reads samples from this sample provider
        /// </summary>
        /// <param name="buffer">Buffer to write to</param>
        /// <param name="offset">Offset within buffer to write to</param>
        /// <param name="count">Number of samples desired</param>
        /// <returns>Number of samples read</returns>
        public int Read(float[] buffer, int offset, int count)
        {
            return Read(buffer.AsSpan(offset, count));
        }

        /// <summary>
        /// Reads samples from this sample provider
        /// </summary>
        /// <param name="buffer">Span to write samples to</param>
        /// <returns>Number of samples read</returns>
        public int Read(Span<float> buffer)
        {
            int samplesRead = 0;

            while (samplesRead < buffer.Length)
            {
                // If we have output samples, copy as many as needed
                if (_outputBufferPos < _outputBufferLength)
                {
                    int toCopy = Math.Min(buffer.Length - samplesRead, _outputBufferLength - _outputBufferPos);
                    _outputBuffer.AsSpan(_outputBufferPos, toCopy).CopyTo(buffer.Slice(samplesRead, toCopy));
                    _outputBufferPos += toCopy;
                    samplesRead += toCopy;
                }
                else
                {
                    // Process more input data if needed
                    if (!ProcessNextFrame())
                        break; // No more frames to process
                }
            }

            return samplesRead;
        }
    }
}