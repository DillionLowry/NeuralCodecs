using System;
using TorchSharp;
using static TorchSharp.torch;

/// <summary>
/// Audio format conversion for arrays and tensors
/// </summary>
public static class AudioFormatConverter
{
    #region Array-Based Implementations

    /// <summary>
    /// Converts 1D interleaved audio [LRLRLR] to 1D non-interleaved [LLLLRRRR]
    /// </summary>
    /// <param name="interleavedAudio">1D float array with interleaved audio samples</param>
    /// <returns>1D float array with non-interleaved audio samples</returns>
    //public static float[] ConvertInterleaved1DToNonInterleaved1D(float[] interleavedAudio)
    //{
    //    if (interleavedAudio == null)
    //        throw new ArgumentNullException(nameof(interleavedAudio));

    //    if (interleavedAudio.Length % 2 != 0)
    //        throw new ArgumentException("Interleaved audio must have an even number of samples for stereo audio", nameof(interleavedAudio));

    //    int totalSamples = interleavedAudio.Length;
    //    int samplesPerChannel = totalSamples / 2;
    //    float[] result = new float[totalSamples];

    //    // Extract channel samples
    //    for (int i = 0; i < samplesPerChannel-1; i++)
    //    {
    //        result[i] = interleavedAudio[i * 2];
    //        result[samplesPerChannel + i] = interleavedAudio[i * 2 + 1];

    //    }

    //    return result;
    //}
    public static float[] ConvertInterleavedToNonInterleaved1D(float[] interleavedData, int channels = 2)
    {
        int totalSamples = interleavedData.Length;
        if (totalSamples % channels != 0)
        {
            throw new ArgumentException($"Audio data length {totalSamples} is not divisible by channel count {channels}");
        }

        int samplesPerChannel = totalSamples / channels;
        float[] result = new float[totalSamples];

        ReadOnlySpan<float> sourceSpan = interleavedData;
        Span<float> destSpan = result;

        // Process each channel in a single pass through the data
        for (int i = 0; i < samplesPerChannel; i++)
        {
            for (int ch = 0; ch < channels; ch++)
            {
                destSpan[ch * samplesPerChannel + i] = sourceSpan[i * channels + ch];
            }
        }

        return result;
    }
    /// <summary>
    /// Converts a 1D interleaved audio array [LRLRLR] to a 1D non-interleaved array [LLLRRR]
    /// </summary>
    /// <param name="interleavedData">The interleaved audio array</param>
    /// <param name="channels">Number of audio channels (default: 2)</param>
    /// <returns>A non-interleaved 1D array with samples grouped by channel</returns>
    //public static float[] ConvertInterleavedToNonInterleaved1D(float[] interleavedData, int channels = 2)
    //{
    //    int totalSamples = interleavedData.Length;
    //    if (totalSamples % channels != 0)
    //    {
    //        throw new ArgumentException($"Audio data length {totalSamples} is not divisible by channel count {channels}");
    //    }

    //    int samplesPerChannel = totalSamples / channels;
    //    float[] result = new float[totalSamples];

    //    // Deinterleave: Store all samples of each channel together
    //    for (int i = 0; i < samplesPerChannel; i++)
    //    {
    //        // Extract samples for all channels at position i
    //        for (int ch = 0; ch < channels; ch++)
    //        {
    //            result[ch * samplesPerChannel + i] = interleavedData[i * channels + ch];
    //        }
    //    }

    //    return result;
    //}
    /// <summary>
    /// Converts 1D non-interleaved audio [LLLLRRRR] to 1D interleaved [LRLRLR]
    /// </summary>
    /// <param name="nonInterleavedAudio">1D float array with non-interleaved audio samples</param>
    /// <returns>1D float array with interleaved audio samples</returns>
    //public static float[] ConvertNonInterleaved1DToInterleaved1D(float[] nonInterleavedAudio)
    //{
    //    if (nonInterleavedAudio == null)
    //        throw new ArgumentNullException(nameof(nonInterleavedAudio));

    //    if (nonInterleavedAudio.Length % 2 != 0)
    //        throw new ArgumentException("Non-interleaved audio must have an even number of samples for stereo audio", nameof(nonInterleavedAudio));

    //    int totalSamples = nonInterleavedAudio.Length;
    //    int samplesPerChannel = totalSamples / 2;
    //    float[] result = new float[totalSamples];

    //    for (int i = 0; i < samplesPerChannel; i++)
    //    {
    //        // Left channel sample
    //        result[i * 2] = nonInterleavedAudio[i];

    //        // Right channel sample
    //        result[i * 2 + 1] = nonInterleavedAudio[samplesPerChannel + i];
    //    }

    //    return result;
    //}
    public static float[] ConvertNonInterleavedToInterleaved1D(float[] nonInterleavedData, int channels = 2)
    {
        int totalSamples = nonInterleavedData.Length;
        if (totalSamples % channels != 0)
        {
            throw new ArgumentException($"Audio data length {totalSamples} is not divisible by channel count {channels}");
        }

        int samplesPerChannel = totalSamples / channels;
        float[] result = new float[totalSamples];

        // Use Span<T> for more efficient memory access
        ReadOnlySpan<float> sourceSpan = nonInterleavedData;
        Span<float> destSpan = result;

        for (int i = 0; i < samplesPerChannel; i++)
        {
            for (int ch = 0; ch < channels; ch++)
            {
                destSpan[i * channels + ch] = sourceSpan[ch * samplesPerChannel + i];
            }
        }

        return result;
    }
    /// <summary>
    /// Converts 2D interleaved audio [LRLRLR][LRLRLR] to 2D non-interleaved [LLLLLL][RRRRRR]
    /// </summary>
    /// <param name="interleavedAudio">2D float array with interleaved audio samples per row</param>
    /// <returns>2D float array with non-interleaved audio samples</returns>
    public static float[,] ConvertInterleaved2DToNonInterleaved2D(float[,] interleavedAudio)
    {
        if (interleavedAudio == null)
            throw new ArgumentNullException(nameof(interleavedAudio));

        int rows = interleavedAudio.GetLength(0);
        int cols = interleavedAudio.GetLength(1);

        if (cols % 2 != 0)
            throw new ArgumentException("Each row of interleaved audio must have an even number of samples", nameof(interleavedAudio));

        int samplesPerChannelPerRow = cols / 2;
        float[,] result = new float[2, rows * samplesPerChannelPerRow];

        for (int r = 0; r < rows; r++)
        {
            for (int i = 0; i < samplesPerChannelPerRow; i++)
            {
                // Left channel (row 0)
                result[0, r * samplesPerChannelPerRow + i] = interleavedAudio[r, i * 2];

                // Right channel (row 1)
                result[1, r * samplesPerChannelPerRow + i] = interleavedAudio[r, i * 2 + 1];
            }
        }

        return result;
    }

    /// <summary>
    /// Converts 2D non-interleaved audio [LLLLLL][RRRRRR] to 2D interleaved [LRLRLR][LRLRLR]
    /// </summary>
    /// <param name="nonInterleavedAudio">2D float array with non-interleaved audio samples</param>
    /// <returns>2D float array with interleaved audio samples</returns>
    public static float[,] ConvertNonInterleaved2DToInterleaved2D(float[,] nonInterleavedAudio)
    {
        if (nonInterleavedAudio == null)
            throw new ArgumentNullException(nameof(nonInterleavedAudio));

        if (nonInterleavedAudio.GetLength(0) != 2)
            throw new ArgumentException("First dimension of non-interleaved audio must be 2 for stereo", nameof(nonInterleavedAudio));

        int channels = nonInterleavedAudio.GetLength(0);  // Should be 2
        int samplesPerChannel = nonInterleavedAudio.GetLength(1);

        // Calculate how many rows we need in the output
        int outputRows = (int)Math.Ceiling(samplesPerChannel / (double)int.MaxValue);
        int samplesPerRow = samplesPerChannel / outputRows;

        // Handle edge case for extremely large audio files
        if (samplesPerRow == 0)
            samplesPerRow = 1;

        float[,] result = new float[outputRows, samplesPerRow * 2]; // Interleaved format doubles the columns

        for (int row = 0; row < outputRows; row++)
        {
            int startSample = row * samplesPerRow;
            int endSample = Math.Min(startSample + samplesPerRow, samplesPerChannel);
            int outputCol = 0;

            for (int i = startSample; i < endSample; i++)
            {
                // Left channel
                result[row, outputCol++] = nonInterleavedAudio[0, i];

                // Right channel
                result[row, outputCol++] = nonInterleavedAudio[1, i];
            }
        }

        return result;
    }
    /// <summary>
    /// Converts 1D interleaved audio [LRLRLRLRLR] to 2D non-interleaved [LLLLLLLL][RRRRRRR]
    /// </summary>
    public static float[,] Convert1DInterleavedTo2DNonInterleaved_prev(float[] interleavedAudio)
    {
        if (interleavedAudio == null)
            throw new ArgumentNullException(nameof(interleavedAudio));

        if (interleavedAudio.Length % 2 != 0)
            throw new ArgumentException("Interleaved audio must have an even number of samples", nameof(interleavedAudio));

        int totalSamples = interleavedAudio.Length;
        int samplesPerChannel = totalSamples / 2;

        float[,] result = new float[2, samplesPerChannel]; // 2 channels

        // Extract left channel samples (even indices)
        for (int i = 0; i < samplesPerChannel; i++)
        {
            result[0, i] = interleavedAudio[i * 2];
        }

        // Extract right channel samples (odd indices)
        for (int i = 0; i < samplesPerChannel; i++)
        {
            result[1, i] = interleavedAudio[i * 2 + 1];
        }

        return result;
    }
    /// <summary>
    /// Converts a 1D interleaved array [LRLRLR] to a 2D non-interleaved array where each row is a channel
    /// </summary>
    /// <param name="interleavedData">The interleaved audio array</param>
    /// <param name="channels">Number of audio channels (default: 2)</param>
    /// <returns>A 2D array with dimensions [channel, sample]</returns>
    public static float[,] Convert1DInterleavedTo2DNonInterleaved(float[] interleavedData, int channels = 2)
    {
        int totalSamples = interleavedData.Length;
        if (totalSamples % channels != 0)
        {
            throw new ArgumentException($"Audio data length {totalSamples} is not divisible by channel count {channels}");
        }

        int samplesPerChannel = totalSamples / channels;
        float[,] result = new float[channels, samplesPerChannel];
        ReadOnlySpan<float> sourceSpan = interleavedData;

        for (int i = 0; i < samplesPerChannel; i++)
        {
            for (int ch = 0; ch < channels; ch++)
            {
                result[ch, i] = sourceSpan[i * channels + ch];
            }
        }

        return result;
    }
    /// <summary>
    /// Converts 2D non-interleaved [LLLLLLLL][RRRRRRR] to 1D interleaved audio [LRLRLRLRLR]
    /// </summary>
    public static float[] Convert2DNonInterleavedTo1DInterleaved_prev(float[,] nonInterleavedAudio)
    {
        if (nonInterleavedAudio == null)
            throw new ArgumentNullException(nameof(nonInterleavedAudio));

        if (nonInterleavedAudio.GetLength(0) != 2)
            throw new ArgumentException("First dimension must have size 2 for stereo audio", nameof(nonInterleavedAudio));

        int samplesPerChannel = nonInterleavedAudio.GetLength(1);
        int totalSamples = samplesPerChannel * 2;

        float[] result = new float[totalSamples];

        for (int i = 0; i < samplesPerChannel; i++)
        {
            // Left channel
            result[i * 2] = nonInterleavedAudio[0, i];

            // Right channel
            result[i * 2 + 1] = nonInterleavedAudio[1, i];
        }

        return result;
    }

    /// <summary>
    /// Converts a 2D non-interleaved array to a 1D interleaved array
    /// </summary>
    /// <param name="nonInterleavedData">The 2D non-interleaved array with dimensions [channel, sample]</param>
    /// <returns>A 1D interleaved array with alternating samples</returns>
    public static float[] Convert2DNonInterleavedTo1DInterleaved(float[,] nonInterleavedData)
    {
        int channels = nonInterleavedData.GetLength(0);
        int samplesPerChannel = nonInterleavedData.GetLength(1);
        int totalSamples = channels * samplesPerChannel;
        float[] result = new float[totalSamples];
        Span<float> destSpan = result;

        // Interleave from 2D to 1D
        for (int i = 0; i < samplesPerChannel; i++)
        {
            for (int ch = 0; ch < channels; ch++)
            {
                destSpan[i * channels + ch] = nonInterleavedData[ch, i];
            }
        }

        return result;
    }
    /// <summary>
    /// Converts 1D interleaved audio [LRLRLRLRLR] to 2D interleaved audio [LRLRLR][LRLRLR]
    /// </summary>
    public static float[,] Convert1DInterleavedTo2DInterleaved(float[] interleavedAudio, int samplesPerRow)
    {
        if (interleavedAudio == null)
            throw new ArgumentNullException(nameof(interleavedAudio));

        if (interleavedAudio.Length % 2 != 0)
            throw new ArgumentException("Interleaved audio must have an even number of samples", nameof(interleavedAudio));

        if (samplesPerRow <= 0 || samplesPerRow % 2 != 0)
            throw new ArgumentException("Samples per row must be positive and even", nameof(samplesPerRow));

        int totalSamples = interleavedAudio.Length;
        int rows = (int)Math.Ceiling((double)totalSamples / samplesPerRow);

        float[,] result = new float[rows, samplesPerRow];

        for (int row = 0; row < rows; row++)
        {
            int startIdx = row * samplesPerRow;
            int samplesInThisRow = Math.Min(samplesPerRow, totalSamples - startIdx);

            for (int i = 0; i < samplesInThisRow; i++)
            {
                result[row, i] = interleavedAudio[startIdx + i];
            }

            // Zero-pad any remaining samples in the last row
            for (int i = samplesInThisRow; i < samplesPerRow; i++)
            {
                result[row, i] = 0.0f;
            }
        }

        return result;
    }

    /// <summary>
    /// Converts 2D interleaved audio [LRLRLR][LRLRLR] to 1D interleaved audio [LRLRLRLRLR]
    /// </summary>
    public static float[] Convert2DInterleavedTo1DInterleaved(float[,] interleavedAudio)
    {
        if (interleavedAudio == null)
            throw new ArgumentNullException(nameof(interleavedAudio));

        int rows = interleavedAudio.GetLength(0);
        int samplesPerRow = interleavedAudio.GetLength(1);

        if (samplesPerRow % 2 != 0)
            throw new ArgumentException("Samples per row must be even", nameof(interleavedAudio));

        int totalSamples = rows * samplesPerRow;
        float[] result = new float[totalSamples];

        for (int row = 0; row < rows; row++)
        {
            int startIdx = row * samplesPerRow;

            for (int i = 0; i < samplesPerRow; i++)
            {
                result[startIdx + i] = interleavedAudio[row, i];
            }
        }

        return result;
    }

    /// <summary>
    /// Converts 1D non-interleaved audio [LLLLLRRRRR] to 2D interleaved audio [LRLRLR][LRLRLR]
    /// </summary>
    public static float[,] Convert1DNonInterleavedTo2DInterleaved(float[] nonInterleavedAudio, int samplesPerRow)
    {
        if (nonInterleavedAudio == null)
            throw new ArgumentNullException(nameof(nonInterleavedAudio));

        if (nonInterleavedAudio.Length % 2 != 0)
            throw new ArgumentException("Non-interleaved audio must have an even number of samples", nameof(nonInterleavedAudio));

        if (samplesPerRow <= 0 || samplesPerRow % 2 != 0)
            throw new ArgumentException("Samples per row must be positive and even", nameof(samplesPerRow));

        int totalSamples = nonInterleavedAudio.Length;
        int samplesPerChannel = totalSamples / 2;
        int framesPerRow = samplesPerRow / 2; // Each frame has L+R samples
        int rows = (int)Math.Ceiling((double)samplesPerChannel / framesPerRow);

        float[,] result = new float[rows, samplesPerRow];

        for (int row = 0; row < rows; row++)
        {
            int startFrame = row * framesPerRow;
            int framesInThisRow = Math.Min(framesPerRow, samplesPerChannel - startFrame);

            for (int frame = 0; frame < framesInThisRow; frame++)
            {
                // Left channel
                result[row, frame * 2] = nonInterleavedAudio[startFrame + frame];

                // Right channel
                result[row, frame * 2 + 1] = nonInterleavedAudio[samplesPerChannel + startFrame + frame];
            }

            // Zero-pad any remaining samples in the last row
            for (int frame = framesInThisRow; frame < framesPerRow; frame++)
            {
                result[row, frame * 2] = 0.0f;
                result[row, frame * 2 + 1] = 0.0f;
            }
        }

        return result;
    }

    /// <summary>
    /// Converts 2D interleaved audio [LRLRLR][LRLRLR] to 1D non-interleaved audio [LLLLLRRRRR]
    /// </summary>
    public static float[] Convert2DInterleavedTo1DNonInterleaved(float[,] interleavedAudio)
    {
        if (interleavedAudio == null)
            throw new ArgumentNullException(nameof(interleavedAudio));

        int rows = interleavedAudio.GetLength(0);
        int samplesPerRow = interleavedAudio.GetLength(1);

        if (samplesPerRow % 2 != 0)
            throw new ArgumentException("Samples per row must be even", nameof(interleavedAudio));

        int framesPerRow = samplesPerRow / 2; // Each frame has L+R
        int totalFrames = rows * framesPerRow;
        int totalSamples = totalFrames * 2;

        float[] result = new float[totalSamples];

        for (int row = 0; row < rows; row++)
        {
            int startFrame = row * framesPerRow;

            for (int frame = 0; frame < framesPerRow; frame++)
            {
                // Left channel
                result[startFrame + frame] = interleavedAudio[row, frame * 2];

                // Right channel
                result[totalFrames + startFrame + frame] = interleavedAudio[row, frame * 2 + 1];
            }
        }

        return result;
    }

    #endregion

    #region Tensor-Based Implementations
    /// <summary>
    /// Converts 1D interleaved audio Tensor [LRLRLR] to 1D non-interleaved [LLLLRRRR]
    /// </summary>
    /// <param name="interleavedAudio">1D Tensor with interleaved audio samples</param>
    /// <returns>1D Tensor with non-interleaved audio samples</returns>
    public static Tensor ConvertInterleaved1DToNonInterleaved1D(Tensor interleavedAudio)
    {
        if (interleavedAudio.IsInvalid)
            throw new ArgumentNullException(nameof(interleavedAudio));

        if (interleavedAudio.dim() != 1)
            throw new ArgumentException("Input tensor must be 1-dimensional", nameof(interleavedAudio));

        long totalSamples = interleavedAudio.shape[0];

        if (totalSamples % 2 != 0)
            throw new ArgumentException("Interleaved audio must have an even number of samples for stereo audio", nameof(interleavedAudio));

        long samplesPerChannel = totalSamples / 2;

        // Use indexing to extract even and odd indices efficiently
        var evenIndices = torch.arange(0, totalSamples, 2, dtype: torch.int64, device: interleavedAudio.device);
        var oddIndices = torch.arange(1, totalSamples, 2, dtype: torch.int64, device: interleavedAudio.device);

        // Extract left and right channels
        var leftChannel = torch.index_select(interleavedAudio, 0, evenIndices);
        var rightChannel = torch.index_select(interleavedAudio, 0, oddIndices);

        // Concatenate channels in sequence
        return torch.cat(new[] { leftChannel, rightChannel }, 0);
    }

    /// <summary>
    /// Converts 1D non-interleaved audio Tensor [LLLLRRRR] to 1D interleaved [LRLRLR]
    /// </summary>
    /// <param name="nonInterleavedAudio">1D Tensor with non-interleaved audio samples</param>
    /// <returns>1D Tensor with interleaved audio samples</returns>
    public static Tensor ConvertNonInterleaved1DToInterleaved1D(Tensor nonInterleavedAudio)
    {
        if (nonInterleavedAudio.IsInvalid)
            throw new ArgumentNullException(nameof(nonInterleavedAudio));

        if (nonInterleavedAudio.dim() != 1)
            throw new ArgumentException("Input tensor must be 1-dimensional", nameof(nonInterleavedAudio));

        long totalSamples = nonInterleavedAudio.shape[0];

        if (totalSamples % 2 != 0)
            throw new ArgumentException("Non-interleaved audio must have an even number of samples for stereo audio", nameof(nonInterleavedAudio));

        long samplesPerChannel = totalSamples / 2;

        // Split into left and right channels
        var leftChannel = nonInterleavedAudio.narrow(0, 0, samplesPerChannel);
        var rightChannel = nonInterleavedAudio.narrow(0, samplesPerChannel, samplesPerChannel);

        // Create result tensor of the right size
        var result = torch.zeros(totalSamples, dtype: nonInterleavedAudio.dtype, device: nonInterleavedAudio.device);

        // Create index tensors for proper interleaving
        var leftIndices = torch.arange(0, totalSamples, 2, dtype: torch.int64, device: nonInterleavedAudio.device);
        var rightIndices = torch.arange(1, totalSamples, 2, dtype: torch.int64, device: nonInterleavedAudio.device);

        // Place left and right channel values at their respective indices
        result.index_put_(leftChannel, leftIndices);
        result.index_put_(rightChannel, rightIndices);

        return result;
    }

    public static Tensor Convert2DInterleavedTo2DNonInterleavedTensor_permutecuttinginhalf(Tensor interleavedTensor, int outputChannels = 2)
    {
        // Get tensor dimensions
        long batch = interleavedTensor.size(0);
        long samples = interleavedTensor.size(-1);

        if (samples % outputChannels != 0)
        {
            throw new ArgumentException($"Tensor samples dimension {samples} is not divisible by output channel count {outputChannels}");
        }

        // Select first channel from input tensor
        var interleavedData = interleavedTensor.select(1, 0);

        // Reshape to [batch, samplesPerChannel, outputChannels]
        // This separates samples into groups of outputChannels
        var reshaped = interleavedData.reshape(batch, samples, outputChannels);

        // Transpose the last two dimensions to get [batch, outputChannels, samplesPerChannel]
        return reshaped.permute(0, 2, 1);
    }
    public static Tensor Convert2DInterleavedTo2DNonInterleaved(Tensor interleavedTensor, int outputChannels = 2)
    {
        // Get tensor dimensions
        long batch = interleavedTensor.size(0);
        long inputChannels = interleavedTensor.size(1);
        long samples = interleavedTensor.size(2);

        // Create result tensor with the same shape
        var result = torch.zeros(new long[] { batch, outputChannels, samples });

        // We'll use the first channel's data from the input tensor
        // (since all channels contain the same interleaved data)
        var sourceChannel = interleavedTensor.select(1, 0);

        // For each output channel
        for (int ch = 0; ch < outputChannels; ch++)
        {
            // Get every outputChannels'th sample starting from position ch
            // This creates a view that selects elements with stride=outputChannels
            var chData = sourceChannel.index(
                new TensorIndex[] {
                TensorIndex.Colon,  // All batches
                TensorIndex.Slice(ch, null, outputChannels)  // Start at ch, step by outputChannels
                }
            );

            // Place these samples in the output tensor's channel
            // We need to repeat the data to fill the full channel
            for (long pos = 0; pos < samples; pos += samples / outputChannels)
            {
                // Copy the strided data into the appropriate segment of the output channel
                result.select(1, ch).narrow(1, pos, Math.Min(samples / outputChannels, samples - pos))
                    .copy_(chData.narrow(1, 0, Math.Min(samples / outputChannels, samples - pos)));
            }
        }

        return result;
    }
    /// <summary>
    /// Converts 2D non-interleaved audio Tensor [2, samples] to 2D interleaved [batch, LRLRLR]
    /// </summary>
    /// <param name="nonInterleavedAudio">2D Tensor with non-interleaved audio samples</param>
    /// <param name="batchSize">Number of batches to divide the output into</param>
    /// <returns>2D Tensor with interleaved audio samples</returns>
    public static Tensor ConvertNonInterleaved2DToInterleaved2D(Tensor nonInterleavedAudio, long batchSize = 1)
    {
        if (nonInterleavedAudio.IsInvalid)
            throw new ArgumentNullException(nameof(nonInterleavedAudio));

        if (nonInterleavedAudio.dim() != 2)
            throw new ArgumentException("Input tensor must be 2-dimensional", nameof(nonInterleavedAudio));

        if (nonInterleavedAudio.shape[0] != 2)
            throw new ArgumentException("First dimension must be 2 for stereo audio", nameof(nonInterleavedAudio));

        long totalSamplesPerChannel = nonInterleavedAudio.shape[1];

        // Calculate samples per batch (rounded up)
        long samplesPerBatch = (long)Math.Ceiling((double)totalSamplesPerChannel / batchSize);

        // Adjust batchSize if necessary for the data size
        if (samplesPerBatch == 0)
        {
            samplesPerBatch = 1;
            batchSize = totalSamplesPerChannel;
        }

        // Reshape to [2, batch_size, samples_per_batch]
        var reshaped = nonInterleavedAudio.reshape(2, batchSize, samplesPerBatch);

        // Permute to arrange dimensions for interleaving
        var permuted = reshaped.permute(1, 2, 0);

        // Reshape to get interleaved format
        return permuted.reshape(batchSize, samplesPerBatch * 2);
    }

    /// <summary>
    /// Converts 1D interleaved audio [LRLRLRLRLR] to 2D non-interleaved [LLLLLLLL][RRRRRRR]
    /// </summary>
    public static Tensor Convert1DInterleavedTo2DNonInterleaved(Tensor interleavedAudio)
    {
        if (interleavedAudio.IsInvalid)
            throw new ArgumentNullException(nameof(interleavedAudio));

        if (interleavedAudio.dim() != 1)
            throw new ArgumentException("Input tensor must be 1-dimensional", nameof(interleavedAudio));

        long totalSamples = interleavedAudio.shape[0];

        if (totalSamples % 2 != 0)
            throw new ArgumentException("Interleaved audio must have an even number of samples", nameof(interleavedAudio));

        long samplesPerChannel = totalSamples / 2;

        // Create indices for even (left) and odd (right) samples
        var leftIndices = torch.arange(0, totalSamples, 2, dtype: torch.int64, device: interleavedAudio.device);
        var rightIndices = torch.arange(1, totalSamples, 2, dtype: torch.int64, device: interleavedAudio.device);

        // Extract left and right channels
        var leftChannel = torch.index_select(interleavedAudio, 0, leftIndices);
        var rightChannel = torch.index_select(interleavedAudio, 0, rightIndices);

        // Stack channels to form [2, samplesPerChannel] tensor
        return torch.stack(new[] { leftChannel, rightChannel }, 0);
    }

    /// <summary>
    /// Converts 2D non-interleaved [LLLLLLLL][RRRRRRR] to 1D interleaved audio [LRLRLRLRLR]
    /// </summary>
    public static Tensor Convert2DNonInterleavedTo1DInterleaved(Tensor nonInterleavedAudio)
    {
        if (nonInterleavedAudio.IsInvalid)
            throw new ArgumentNullException(nameof(nonInterleavedAudio));

        if (nonInterleavedAudio.dim() != 2)
            throw new ArgumentException("Input tensor must be 2-dimensional", nameof(nonInterleavedAudio));

        if (nonInterleavedAudio.shape[0] != 2)
            throw new ArgumentException("First dimension must have size 2 for stereo audio", nameof(nonInterleavedAudio));

        long samplesPerChannel = nonInterleavedAudio.shape[1];
        long totalSamples = samplesPerChannel * 2;

        // Create result tensor
        var result = torch.zeros(totalSamples, dtype: nonInterleavedAudio.dtype, device: nonInterleavedAudio.device);

        // Extract left and right channels
        var leftChannel = nonInterleavedAudio[0];
        var rightChannel = nonInterleavedAudio[1];

        // Create indices for interleaving
        var leftIndices = torch.arange(0, totalSamples, 2, dtype: torch.int64, device: nonInterleavedAudio.device);
        var rightIndices = torch.arange(1, totalSamples, 2, dtype: torch.int64, device: nonInterleavedAudio.device);

        // Place channels at their respective indices
        result.index_put_(leftChannel, leftIndices);
        result.index_put_(rightChannel, rightIndices);

        return result;
    }

    /// <summary>
    /// Converts 1D interleaved audio [LRLRLRLRLR] to 2D interleaved audio [LRLRLR][LRLRLR]
    /// </summary>
    public static Tensor Convert1DInterleavedTo2DInterleaved(Tensor interleavedAudio, long samplesPerRow)
    {
        if (interleavedAudio.IsInvalid)
            throw new ArgumentNullException(nameof(interleavedAudio));

        if (interleavedAudio.dim() != 1)
            throw new ArgumentException("Input tensor must be 1-dimensional", nameof(interleavedAudio));

        long totalSamples = interleavedAudio.shape[0];

        if (totalSamples % 2 != 0)
            throw new ArgumentException("Interleaved audio must have an even number of samples", nameof(interleavedAudio));

        if (samplesPerRow <= 0 || samplesPerRow % 2 != 0)
            throw new ArgumentException("Samples per row must be positive and even", nameof(samplesPerRow));

        // Calculate rows needed
        long rows = (long)Math.Ceiling((double)totalSamples / samplesPerRow);

        // Create result tensor
        var result = torch.zeros(new long[] { rows, samplesPerRow },
                               dtype: interleavedAudio.dtype,
                               device: interleavedAudio.device);

        // Process each row
        for (int row = 0; row < rows; row++)
        {
            long startIdx = row * samplesPerRow;
            long samplesInThisRow = Math.Min(samplesPerRow, totalSamples - startIdx);

            if (samplesInThisRow <= 0)
                break;

            // Copy samples to this row
            result[row].narrow(0, 0, samplesInThisRow)
                      .copy_(interleavedAudio.narrow(0, startIdx, samplesInThisRow));
        }

        return result;
    }

    /// <summary>
    /// Converts 2D interleaved audio [LRLRLR][LRLRLR] to 1D interleaved audio [LRLRLRLRLR]
    /// </summary>
    public static Tensor Convert2DInterleavedTo1DInterleaved(Tensor interleavedAudio)
    {
        if (interleavedAudio.IsInvalid)
            throw new ArgumentNullException(nameof(interleavedAudio));

        if (interleavedAudio.dim() != 2)
            throw new ArgumentException("Input tensor must be 2-dimensional", nameof(interleavedAudio));

        long rows = interleavedAudio.shape[0];
        long samplesPerRow = interleavedAudio.shape[1];

        if (samplesPerRow % 2 != 0)
            throw new ArgumentException("Samples per row must be even", nameof(interleavedAudio));

        // Reshape to flatten all rows while preserving interleaved pattern
        return interleavedAudio.reshape(-1);
    }

    /// <summary>
    /// Converts 1D non-interleaved audio [LLLLLRRRRR] to 2D interleaved audio [LRLRLR][LRLRLR]
    /// </summary>
    public static Tensor Convert1DNonInterleavedTo2DInterleaved(Tensor nonInterleavedAudio, long samplesPerRow)
    {
        if (nonInterleavedAudio.IsInvalid)
            throw new ArgumentNullException(nameof(nonInterleavedAudio));

        if (nonInterleavedAudio.dim() != 1)
            throw new ArgumentException("Input tensor must be 1-dimensional", nameof(nonInterleavedAudio));

        long totalSamples = nonInterleavedAudio.shape[0];

        if (totalSamples % 2 != 0)
            throw new ArgumentException("Non-interleaved audio must have an even number of samples", nameof(nonInterleavedAudio));

        if (samplesPerRow <= 0 || samplesPerRow % 2 != 0)
            throw new ArgumentException("Samples per row must be positive and even", nameof(samplesPerRow));

        long samplesPerChannel = totalSamples / 2;
        long framesPerRow = samplesPerRow / 2; // Each frame has L+R samples
        long rows = (long)Math.Ceiling((double)samplesPerChannel / framesPerRow);

        // Create result tensor
        var result = torch.zeros(new long[] { rows, samplesPerRow },
                               dtype: nonInterleavedAudio.dtype,
                               device: nonInterleavedAudio.device);

        // Extract left and right channels
        var leftChannel = nonInterleavedAudio.narrow(0, 0, samplesPerChannel);
        var rightChannel = nonInterleavedAudio.narrow(0, samplesPerChannel, samplesPerChannel);

        // Process each row
        for (int row = 0; row < rows; row++)
        {
            long startFrame = row * framesPerRow;
            long framesInThisRow = Math.Min(framesPerRow, samplesPerChannel - startFrame);

            if (framesInThisRow <= 0)
                break;

            for (long frame = 0; frame < framesInThisRow; frame++)
            {
                // Get corresponding samples and place them in interleaved pattern
                long leftIndex = startFrame + frame;
                long outputIndex = frame * 2;

                // Set left and right channel samples
                result[row][outputIndex] = leftChannel[leftIndex];
                result[row][outputIndex + 1] = rightChannel[leftIndex];
            }
        }

        return result;
    }

    /// <summary>
    /// Converts 2D interleaved audio [LRLRLR][LRLRLR] to 1D non-interleaved audio [LLLLLRRRRR]
    /// </summary>
    public static Tensor Convert2DInterleavedTo1DNonInterleaved(Tensor interleavedAudio)
    {
        if (interleavedAudio.IsInvalid)
            throw new ArgumentNullException(nameof(interleavedAudio));

        if (interleavedAudio.dim() != 2)
            throw new ArgumentException("Input tensor must be 2-dimensional", nameof(interleavedAudio));

        long rows = interleavedAudio.shape[0];
        long samplesPerRow = interleavedAudio.shape[1];

        if (samplesPerRow % 2 != 0)
            throw new ArgumentException("Samples per row must be even", nameof(interleavedAudio));

        long framesPerRow = samplesPerRow / 2;
        long totalFrames = rows * framesPerRow;

        // Create tensors for left and right channels
        var leftChannel = torch.zeros(totalFrames, dtype: interleavedAudio.dtype, device: interleavedAudio.device);
        var rightChannel = torch.zeros(totalFrames, dtype: interleavedAudio.dtype, device: interleavedAudio.device);

        // Extract left and right channels from each row
        for (int row = 0; row < rows; row++)
        {
            long rowOffset = row * framesPerRow;

            // Create indices for left and right channels in this row
            var leftIndices = torch.arange(0, samplesPerRow, 2, dtype: torch.int64, device: interleavedAudio.device);
            var rightIndices = torch.arange(1, samplesPerRow, 2, dtype: torch.int64, device: interleavedAudio.device);

            // Extract left and right samples
            var rowLeftSamples = torch.index_select(interleavedAudio[row], 0, leftIndices);
            var rowRightSamples = torch.index_select(interleavedAudio[row], 0, rightIndices);

            // Number of frames in this row
            long validFrames = Math.Min(framesPerRow, rowLeftSamples.shape[0]);

            // Add to result tensors
            if (validFrames > 0)
            {
                leftChannel.narrow(0, rowOffset, validFrames).copy_(rowLeftSamples.narrow(0, 0, validFrames));
                rightChannel.narrow(0, rowOffset, validFrames).copy_(rowRightSamples.narrow(0, 0, validFrames));
            }
        }

        // Concatenate left and right channels
        return torch.cat(new[] { leftChannel, rightChannel }, 0);
    }

    /// <summary>
    /// Converts audio to mono by averaging channels
    /// Works for 1D interleaved audio [LRLRLRLRLR]
    /// </summary>
    public static Tensor ConvertInterleavedToMono(Tensor audio, int channels)
    {
        if (audio.IsInvalid)
            throw new ArgumentNullException(nameof(audio));

        if (audio.dim() != 1)
            throw new ArgumentException("Input tensor must be 1-dimensional", nameof(audio));

        if (channels <= 1)
            return audio; // Already mono or invalid

        long length = audio.shape[0];

        if (length % channels != 0)
            throw new ArgumentException($"Audio length ({length}) must be divisible by number of channels ({channels})", nameof(audio));

        long monoLength = length / channels;

        // Create output tensor
        var result = torch.zeros(monoLength, dtype: audio.dtype, device: audio.device);

        for (int ch = 0; ch < channels; ch++)
        {
            // Create indices for this channel (every channels-th sample starting at ch)
            var indices = torch.arange(ch, length, channels, dtype: torch.int64, device: audio.device);

            // Extract this channel's samples and add to result
            result.add_(torch.index_select(audio, 0, indices));
        }

        // Divide by number of channels to get average
        result.div_(channels);

        return result;
    }
    #endregion

}