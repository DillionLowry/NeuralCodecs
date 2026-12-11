using NAudio.Wave;
using System.Buffers.Binary;
using System.Text;

namespace NeuralCodecs.Core.Audio;

/// <summary>
/// Sample encoding of a written WAV file.
/// </summary>
public enum WavSampleFormat
{
    /// <summary>
    /// 16-bit signed PCM. Samples are clamped to [-1, 1].
    /// </summary>
    Pcm16,

    /// <summary>
    /// 32-bit IEEE float, written without clamping.
    /// </summary>
    Float32
}

/// <summary>Reads and writes audio files for the models in this library.</summary>
/// <remarks>The WAV reader and writer are self-contained and behave the same on every platform. <see cref="Load"/> uses NAudio, so it also reads the compressed formats NAudio supports on the current platform.</remarks>
public static class AudioFile
{
    private const ushort FormatPcm = 1;
    private const ushort FormatIeeeFloat = 3;
    private const ushort FormatExtensible = 0xFFFE;

    /// <summary>Reads a WAV file. Supports 8, 16, 24 and 32-bit PCM and 32-bit float, including WAVE_FORMAT_EXTENSIBLE headers.</summary>
    /// <param name="path">Path to the WAV file</param>
    /// <returns>Interleaved samples in [-1, 1], the sample rate, and the channel count</returns>
    /// <exception cref="InvalidDataException">The file is not a readable WAV file</exception>
    /// <exception cref="NotSupportedException">The sample format is not supported</exception>
    public static (float[] Samples, int SampleRate, int Channels) ReadWav(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        using var reader = new BinaryReader(File.OpenRead(path));
        if (Encoding.ASCII.GetString(reader.ReadBytes(4)) != "RIFF")
            throw new InvalidDataException($"{path} is not a RIFF file.");
        reader.ReadUInt32();
        if (Encoding.ASCII.GetString(reader.ReadBytes(4)) != "WAVE")
            throw new InvalidDataException($"{path} is not a WAVE file.");

        int format = 0, channels = 0, sampleRate = 0, bits = 0;
        byte[]? data = null;
        while (reader.BaseStream.Position + 8 <= reader.BaseStream.Length)
        {
            var id = Encoding.ASCII.GetString(reader.ReadBytes(4));
            var size = reader.ReadUInt32();
            var next = reader.BaseStream.Position + size + (size & 1);
            if (id == "fmt ")
            {
                format = reader.ReadUInt16();
                channels = reader.ReadUInt16();
                sampleRate = reader.ReadInt32();
                reader.ReadInt32();
                reader.ReadUInt16();
                bits = reader.ReadUInt16();
                if (format == FormatExtensible && size >= 40)
                {
                    reader.ReadBytes(8);
                    format = reader.ReadUInt16();
                }
            }
            else if (id == "data")
            {
                var available = reader.BaseStream.Length - reader.BaseStream.Position;
                data = reader.ReadBytes((int)Math.Min(size, available));
            }
            reader.BaseStream.Seek(Math.Min(next, reader.BaseStream.Length), SeekOrigin.Begin);
        }

        if (data is null || channels <= 0 || sampleRate <= 0)
            throw new InvalidDataException($"{path} has no readable audio data.");
        if (format is not (FormatPcm or FormatIeeeFloat)
            || (format == FormatIeeeFloat && bits != 32)
            || (format == FormatPcm && bits is not (8 or 16 or 24 or 32)))
        {
            throw new NotSupportedException($"{path} uses unsupported WAV format {format} with {bits} bits.");
        }

        var bytesPerSample = bits / 8;
        var count = data.Length / (bytesPerSample * channels) * channels;
        var samples = new float[count];
        DecodeSamples(data.AsSpan(0, count * bytesPerSample), samples, format, bits);
        return (samples, sampleRate, channels);
    }

    /// <summary>
    /// Reads a WAV file as mono. Multichannel audio is averaged across channels.
    /// </summary>
    /// <param name="path">Path to the WAV file.</param>
    /// <returns>Mono samples in [-1, 1] and the sample rate.</returns>
    public static (float[] Samples, int SampleRate) ReadWavMono(string path)
    {
        var (samples, sampleRate, channels) = ReadWav(path);
        if (channels == 1)
            return (samples, sampleRate);

        var frames = samples.Length / channels;
        var mono = new float[frames];
        for (var frame = 0; frame < frames; frame++)
        {
            var sum = 0f;
            for (var channel = 0; channel < channels; channel++)
                sum += samples[frame * channels + channel];
            mono[frame] = sum / channels;
        }
        return (mono, sampleRate);
    }

    /// <summary>Reads a WAV file as mono and resamples it with <see cref="AudioResampler.Resample(float[], int, int)"/>.</summary>
    /// <param name="path">Path to the WAV file</param>
    /// <param name="targetSampleRate">Output sample rate in Hz</param>
    /// <returns>Mono samples at <paramref name="targetSampleRate"/></returns>
    public static float[] ReadWavMono(string path, int targetSampleRate)
    {
        var (samples, sampleRate) = ReadWavMono(path);
        return AudioResampler.Resample(samples, sampleRate, targetSampleRate);
    }

    /// <summary>Writes a WAV file.</summary>
    /// <param name="path">Output path. An existing file is replaced</param>
    /// <param name="samples">Interleaved samples, nominally in [-1, 1]</param>
    /// <param name="sampleRate">Sample rate in Hz</param>
    /// <param name="format">Sample encoding. <see cref="WavSampleFormat.Pcm16"/> clamps to [-1, 1]</param>
    /// <param name="channels">Channel count of <paramref name="samples"/></param>
    public static void WriteWav(
        string path,
        ReadOnlySpan<float> samples,
        int sampleRate,
        WavSampleFormat format = WavSampleFormat.Pcm16,
        int channels = 1)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);

        var bytesPerSample = format == WavSampleFormat.Float32 ? 4 : 2;
        var dataSize = samples.Length * bytesPerSample;
        var buffer = new byte[44 + dataSize];
        var span = buffer.AsSpan();

        "RIFF"u8.CopyTo(span);
        BinaryPrimitives.WriteInt32LittleEndian(span[4..], 36 + dataSize);
        "WAVE"u8.CopyTo(span[8..]);
        "fmt "u8.CopyTo(span[12..]);
        BinaryPrimitives.WriteInt32LittleEndian(span[16..], 16);
        BinaryPrimitives.WriteUInt16LittleEndian(span[20..], format == WavSampleFormat.Float32 ? FormatIeeeFloat : FormatPcm);
        BinaryPrimitives.WriteUInt16LittleEndian(span[22..], (ushort)channels);
        BinaryPrimitives.WriteInt32LittleEndian(span[24..], sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(span[28..], sampleRate * channels * bytesPerSample);
        BinaryPrimitives.WriteUInt16LittleEndian(span[32..], (ushort)(channels * bytesPerSample));
        BinaryPrimitives.WriteUInt16LittleEndian(span[34..], (ushort)(bytesPerSample * 8));
        "data"u8.CopyTo(span[36..]);
        BinaryPrimitives.WriteInt32LittleEndian(span[40..], dataSize);

        var body = span[44..];
        if (format == WavSampleFormat.Float32)
        {
            for (var i = 0; i < samples.Length; i++)
                BinaryPrimitives.WriteSingleLittleEndian(body[(i * 4)..], samples[i]);
        }
        else
        {
            for (var i = 0; i < samples.Length; i++)
            {
                var clamped = Math.Clamp(samples[i], -1f, 1f);
                BinaryPrimitives.WriteInt16LittleEndian(body[(i * 2)..], (short)(clamped * short.MaxValue));
            }
        }

        File.WriteAllBytes(path, buffer);
    }

    /// <summary>Loads any audio file NAudio can read on this platform as mono at <paramref name="targetSampleRate"/>. Channels are averaged, then the audio is resampled with <see cref="AudioResampler.Resample(float[], int, int)"/>.</summary>
    /// <param name="path">Path to the audio file</param>
    /// <param name="targetSampleRate">Output sample rate in Hz</param>
    /// <returns>Mono samples at <paramref name="targetSampleRate"/></returns>
    public static float[] Load(string path, int targetSampleRate)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetSampleRate);

        using var audioFile = new AudioFileReader(path);
        ISampleProvider provider = audioFile;
        if (provider.WaveFormat.Channels > 1)
            provider = new DownmixSampleProvider(provider);

        var estimate = audioFile.Length / Math.Max(1, audioFile.WaveFormat.BlockAlign);
        var samples = new List<float>((int)Math.Min(int.MaxValue, estimate + 1));
        var buffer = new float[8192];
        int read;
        while ((read = provider.Read(buffer.AsSpan())) > 0)
            samples.AddRange(buffer.AsSpan(0, read));
        return AudioResampler.Resample([.. samples], provider.WaveFormat.SampleRate, targetSampleRate);
    }

    /// <summary>Loads an audio file on the thread pool. See <see cref="Load"/>.</summary>
    /// <param name="path">Path to the audio file</param>
    /// <param name="targetSampleRate">Output sample rate in Hz</param>
    /// <param name="cancellationToken">Cancels the load before it starts</param>
    /// <returns>Mono samples at <paramref name="targetSampleRate"/></returns>
    public static Task<float[]> LoadAsync(string path, int targetSampleRate, CancellationToken cancellationToken = default) =>
        Task.Run(() => Load(path, targetSampleRate), cancellationToken);

    /// <summary>Writes a WAV file on the thread pool. See <see cref="WriteWav"/>.</summary>
    /// <param name="path">Output path. An existing file is replaced</param>
    /// <param name="samples">Interleaved samples</param>
    /// <param name="sampleRate">Sample rate in Hz</param>
    /// <param name="format">Sample encoding</param>
    /// <param name="channels">Channel count of <paramref name="samples"/></param>
    /// <param name="cancellationToken">Cancels the write before it starts</param>
    public static Task WriteWavAsync(
        string path,
        float[] samples,
        int sampleRate,
        WavSampleFormat format = WavSampleFormat.Pcm16,
        int channels = 1,
        CancellationToken cancellationToken = default) =>
        Task.Run(() => WriteWav(path, samples, sampleRate, format, channels), cancellationToken);

    private static void DecodeSamples(ReadOnlySpan<byte> data, Span<float> samples, int format, int bits)
    {
        if (format == FormatIeeeFloat)
        {
            for (var i = 0; i < samples.Length; i++)
                samples[i] = BinaryPrimitives.ReadSingleLittleEndian(data[(i * 4)..]);
            return;
        }

        switch (bits)
        {
            case 8:
                for (var i = 0; i < samples.Length; i++)
                    samples[i] = (data[i] - 128) / 128f;
                break;
            case 16:
                for (var i = 0; i < samples.Length; i++)
                    samples[i] = BinaryPrimitives.ReadInt16LittleEndian(data[(i * 2)..]) / 32768f;
                break;
            case 24:
                for (var i = 0; i < samples.Length; i++)
                {
                    var o = i * 3;
                    samples[i] = ((data[o] << 8 | data[o + 1] << 16 | data[o + 2] << 24) >> 8) / 8388608f;
                }
                break;
            default:
                for (var i = 0; i < samples.Length; i++)
                    samples[i] = BinaryPrimitives.ReadInt32LittleEndian(data[(i * 4)..]) / 2147483648f;
                break;
        }
    }

    /// <summary>
    /// Averages all channels into one, for any channel count.
    /// </summary>
    private sealed class DownmixSampleProvider : ISampleProvider
    {
        private readonly ISampleProvider _source;
        private readonly int _channels;
        private float[] _buffer = [];

        public DownmixSampleProvider(ISampleProvider source)
        {
            _source = source;
            _channels = source.WaveFormat.Channels;
            WaveFormat = WaveFormat.CreateIeeeFloatWaveFormat(source.WaveFormat.SampleRate, 1);
        }

        public WaveFormat WaveFormat { get; }

        public int Read(Span<float> buffer)
        {
            var needed = buffer.Length * _channels;
            if (_buffer.Length < needed)
                _buffer = new float[needed];
            var read = _source.Read(_buffer.AsSpan(0, needed));
            var frames = read / _channels;
            for (var frame = 0; frame < frames; frame++)
            {
                var sum = 0f;
                for (var channel = 0; channel < _channels; channel++)
                    sum += _buffer[frame * _channels + channel];
                buffer[frame] = sum / _channels;
            }
            return frames;
        }
    }
}