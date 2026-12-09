using NAudio.Wave;

namespace NeuralCodecs.Core.Utils;

/// <summary>
/// Specifies the audio output backend to use for playback.
/// </summary>
public enum AudioOutputType
{
    /// <summary>
    /// WaveOut API (WinMM). Most compatible, higher latency (~100 ms typical).
    /// </summary>
    WaveOut,

    /// <summary>
    /// WASAPI shared mode. Lower latency (~20-50 ms), available on Vista+. The audio engine may
    /// resample if the device sample rate differs.
    /// </summary>
    WasapiShared,

    /// <summary>
    /// WASAPI exclusive mode. Lowest latency, but locks the device for exclusive use. The sample
    /// rate must match the device's native rate or playback will fail.
    /// </summary>
    WasapiExclusive
}

/// <summary>
/// Realtime audio player for streaming TTS output.
/// </summary>
/// <remarks>
/// Accepts chunks as they arrive and plays them with low latency. Thread-safe, so audio can be fed
/// from any thread. Windows only, using the WinMM and WASAPI output devices.
/// </remarks>
[System.Runtime.Versioning.SupportedOSPlatform("windows")]
public sealed class RealtimeAudioPlayer : IDisposable
{
    private readonly IWavePlayer _outputDevice;
    private readonly BufferedWaveProvider _bufferedProvider;
    private readonly WaveFormat _waveFormat;
    private readonly object _lock = new();

    private readonly TimeSpan? _prefillDelay;
    private readonly TimeSpan? _prefillBufferDuration;
    private DateTime? _firstSampleTime;
    private volatile bool _prefillSatisfied;

    private volatile bool _disposed;
    private volatile bool _finished;
    private TaskCompletionSource? _drainTcs;

    /// <summary>
    /// Fired when playback actually stops (buffer drained after <see cref="FinishAsync"/> or
    /// explicit stop).
    /// </summary>
    public event EventHandler? PlaybackStopped;

    /// <summary>
    /// Creates a realtime audio player for streaming TTS output.
    /// </summary>
    /// <param name="sampleRate">Sample rate of the incoming audio, e.g. 24000 for many TTS models</param>
    /// <param name="channels">Channel count, 1 for mono or 2 for stereo. Default 1</param>
    /// <param name="desiredLatencyMs">
    /// Playback latency in milliseconds. Lower values reduce delay but risk glitches. Default 100
    /// </param>
    /// <param name="bufferDurationSeconds">
    /// Maximum buffered audio in seconds. Default 30. When full, the oldest data is discarded
    /// </param>
    /// <param name="prefillDelay">
    /// Wall-clock wait after the first sample before playback starts. Null means no wait
    /// </param>
    /// <param name="prefillBufferDuration">
    /// Minimum buffered audio before playback starts, e.g. <c>TimeSpan.FromMilliseconds(500)</c>.
    /// Null starts immediately
    /// </param>
    /// <param name="outputType">
    /// Audio output backend. Default <see cref="AudioOutputType.WasapiShared"/> for lower latency.
    /// Use <see cref="AudioOutputType.WaveOut"/> for maximum compatibility
    /// </param>
    public RealtimeAudioPlayer(
        int sampleRate = 24000,
        int channels = 1,
        int desiredLatencyMs = 50,
        int bufferDurationSeconds = 30,
        TimeSpan? prefillDelay = null,
        TimeSpan? prefillBufferDuration = null,
        AudioOutputType outputType = AudioOutputType.WasapiShared)
    {
        if (sampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Sample rate must be positive.");
        if (channels <= 0)
            throw new ArgumentOutOfRangeException(nameof(channels), "Channel count must be positive.");
        if (desiredLatencyMs <= 0)
            throw new ArgumentOutOfRangeException(nameof(desiredLatencyMs), "Latency must be positive.");

        OutputType = outputType;
        _waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(sampleRate, channels);

        _bufferedProvider = new BufferedWaveProvider(_waveFormat, TimeSpan.FromSeconds(bufferDurationSeconds))
        {
            DiscardOnBufferOverflow = true,
            ReadFully = true // pad with silence when buffer is empty to avoid crackling
        };

        _outputDevice = CreateOutputDevice(outputType, desiredLatencyMs);
        _outputDevice.Init(_bufferedProvider);
        _outputDevice.PlaybackStopped += OnPlaybackStopped;

        _prefillDelay = prefillDelay;
        _prefillBufferDuration = prefillBufferDuration;
        _prefillSatisfied = (prefillDelay == null && prefillBufferDuration == null);
    }

    /// <summary>
    /// The audio output backend in use.
    /// </summary>
    public AudioOutputType OutputType { get; }

    /// <summary>
    /// The WaveFormat being used for playback.
    /// </summary>
    public WaveFormat WaveFormat => _waveFormat;

    /// <summary>
    /// The current playback state.
    /// </summary>
    public PlaybackState PlaybackState => _outputDevice.PlaybackState;

    /// <summary>
    /// Gets or sets the playback volume (0.0 to 1.0).
    /// </summary>
    public float Volume
    {
        get => _outputDevice.Volume;
        set
        {
            if (value < 0f || value > 1f)
                throw new ArgumentOutOfRangeException(nameof(value), "Volume must be between 0.0 and 1.0.");
            _outputDevice.Volume = value;
        }
    }

    /// <summary>
    /// Whether the prefill conditions have been met and playback has been (or can be) started.
    /// </summary>
    public bool PrefillSatisfied => _prefillSatisfied;

    /// <summary>
    /// Amount of audio currently buffered.
    /// </summary>
    public TimeSpan BufferedDuration => _bufferedProvider.BufferedDuration;

    /// <summary>
    /// Number of buffered bytes waiting to be played.
    /// </summary>
    public int BufferedBytes => _bufferedProvider.BufferedBytes;

    /// <summary>
    /// Starts playback immediately, bypassing any prefill conditions. Also called implicitly by
    /// <see cref="AddSamples(float[])"/> once prefill is satisfied.
    /// </summary>
    public void Play()
    {
        ThrowIfDisposed();
        _prefillSatisfied = true;
        if (_outputDevice.PlaybackState != PlaybackState.Playing)
        {
            _outputDevice.Play();
        }
    }

    /// <summary>
    /// Pauses playback. Buffered audio is preserved.
    /// </summary>
    public void Pause()
    {
        ThrowIfDisposed();
        if (_outputDevice.PlaybackState == PlaybackState.Playing)
        {
            _outputDevice.Pause();
        }
    }

    /// <summary>
    /// Resumes playback after a pause.
    /// </summary>
    public void Resume()
    {
        ThrowIfDisposed();
        if (_outputDevice.PlaybackState == PlaybackState.Paused)
        {
            _outputDevice.Play();
        }
    }

    /// <summary>
    /// Stops playback immediately and clears the buffer.
    /// </summary>
    public void Stop()
    {
        ThrowIfDisposed();
        _outputDevice.Stop();
        _bufferedProvider.ClearBuffer();
        CompleteDrain();
    }

    /// <summary>
    /// Feeds float samples to the player and starts playback if needed.
    /// </summary>
    /// <param name="samples">Float samples in the range -1.0 to 1.0</param>
    public void AddSamples(float[] samples)
    {
        ThrowIfDisposed();
        if (samples == null || samples.Length == 0) return;

        byte[] bytes = new byte[samples.Length * sizeof(float)];
        Buffer.BlockCopy(samples, 0, bytes, 0, bytes.Length);
        _bufferedProvider.AddSamples(bytes, 0, bytes.Length);

        TryAutoStart();
    }

    /// <summary>
    /// Feeds a span of float samples to the player and starts playback if needed.
    /// </summary>
    /// <param name="samples">Float samples in the range -1.0 to 1.0</param>
    public void AddSamples(ReadOnlySpan<float> samples)
    {
        ThrowIfDisposed();
        if (samples.IsEmpty) return;

        byte[] bytes = new byte[samples.Length * sizeof(float)];
        System.Runtime.InteropServices.MemoryMarshal.AsBytes(samples).CopyTo(bytes);
        _bufferedProvider.AddSamples(bytes, 0, bytes.Length);

        TryAutoStart();
    }

    /// <summary>
    /// Feeds raw IEEE float bytes to the player.
    /// </summary>
    /// <param name="buffer">Buffer containing IEEE float audio</param>
    /// <param name="offset">Offset into the buffer</param>
    /// <param name="count">Number of bytes to add</param>
    public void AddSamples(byte[] buffer, int offset, int count)
    {
        ThrowIfDisposed();
        if (buffer == null || count == 0) return;

        _bufferedProvider.AddSamples(buffer, offset, count);

        TryAutoStart();
    }

    /// <summary>
    /// Signals that no more audio will be added and waits until all buffered audio has been played.
    /// </summary>
    /// <param name="cancellationToken">Optional cancellation token.</param>
    /// <returns>
    /// A task that completes when all buffered audio has been played or playback is stopped.
    /// </returns>
    public async Task FinishAsync(CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        _finished = true;

        // Bypass prefill - the producer is done, play whatever we have
        _prefillSatisfied = true;

        // If nothing buffered and not playing, we're already done
        if (_bufferedProvider.BufferedBytes == 0 && _outputDevice.PlaybackState != PlaybackState.Playing)
        {
            return;
        }

        // Ensure playback is running so the buffer can drain
        if (_outputDevice.PlaybackState != PlaybackState.Playing)
        {
            _outputDevice.Play();
        }

        Task drainTask;
        lock (_lock)
        {
            _drainTcs ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            drainTask = _drainTcs.Task;
        }

        // Poll until the buffer is drained
        using var registration = cancellationToken.Register(() => CompleteDrain());
        while (_bufferedProvider.BufferedBytes > 0 && !cancellationToken.IsCancellationRequested)
        {
            await Task.Delay(50, CancellationToken.None).ConfigureAwait(false);
        }

        // Give a small grace period for the output device to finish playing the last samples
        if (!cancellationToken.IsCancellationRequested)
        {
            await Task.Delay(200, CancellationToken.None).ConfigureAwait(false);
        }

        _outputDevice.Stop();
        CompleteDrain();
    }

    /// <summary>
    /// Clears the playback buffer without stopping playback. Useful for cancelling queued audio
    /// while keeping the player active.
    /// </summary>
    public void ClearBuffer()
    {
        ThrowIfDisposed();
        _bufferedProvider.ClearBuffer();
    }

    /// <summary>
    /// Resets the player for reuse. Stops playback, clears the buffer, and resets the
    /// finished/prefill state.
    /// </summary>
    public void Reset()
    {
        ThrowIfDisposed();
        _outputDevice.Stop();
        _bufferedProvider.ClearBuffer();
        _finished = false;
        _firstSampleTime = null;
        _prefillSatisfied = (_prefillDelay == null && _prefillBufferDuration == null);
        CompleteDrain();
        lock (_lock)
        {
            _drainTcs = null;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _outputDevice.PlaybackStopped -= OnPlaybackStopped;
        try { _outputDevice.Stop(); } catch { }
        _outputDevice.Dispose();
        CompleteDrain();
    }

    private void OnPlaybackStopped(object? sender, StoppedEventArgs e)
    {
        if (_finished)
        {
            CompleteDrain();
        }

        PlaybackStopped?.Invoke(this, EventArgs.Empty);
    }

    private void CompleteDrain()
    {
        lock (_lock)
        {
            _drainTcs?.TrySetResult();
        }
    }

    /// <summary>
    /// Attempts to auto-start playback, respecting prefill conditions. Called after every
    /// AddSamples invocation.
    /// </summary>
    private void TryAutoStart()
    {
        if (_outputDevice.PlaybackState == PlaybackState.Playing)
            return;

        // Record when the very first sample arrived
        _firstSampleTime ??= DateTime.UtcNow;

        if (!_prefillSatisfied)
        {
            // Check wall-clock prefill delay
            if (_prefillDelay.HasValue)
            {
                var elapsed = DateTime.UtcNow - _firstSampleTime.Value;
                if (elapsed < _prefillDelay.Value)
                    return;
            }

            // Check buffered audio duration threshold
            if (_prefillBufferDuration.HasValue)
            {
                if (_bufferedProvider.BufferedDuration < _prefillBufferDuration.Value)
                    return;
            }

            _prefillSatisfied = true;
        }

        _outputDevice.Play();
    }

    private static IWavePlayer CreateOutputDevice(AudioOutputType outputType, int desiredLatencyMs)
    {
        return outputType switch
        {
            // WaveOutEvent was renamed to WaveOut in NAudio 3.0 and no longer has DesiredLatency;
            // total latency is now NumberOfBuffers * BufferMilliseconds.
            AudioOutputType.WaveOut => new WaveOut
            {
                NumberOfBuffers = 2,
                BufferMilliseconds = Math.Max(1, (desiredLatencyMs + 1) / 2)
            },
            AudioOutputType.WasapiShared => new WasapiPlayerBuilder()
                .WithSharedMode()
                .WithEventSync()
                .WithLatency(desiredLatencyMs)
                .Build(),
            AudioOutputType.WasapiExclusive => new WasapiPlayerBuilder()
                .WithExclusiveMode()
                .WithEventSync()
                .WithLatency(desiredLatencyMs)
                .Build(),
            _ => throw new ArgumentOutOfRangeException(nameof(outputType), outputType, "Unknown output type.")
        };
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
    }
}