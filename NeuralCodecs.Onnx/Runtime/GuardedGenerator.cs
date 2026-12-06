using Microsoft.ML.OnnxRuntimeGenAI;

namespace NeuralCodecs.Onnx.Runtime;

/// <summary>
/// A GenAI generator for streaming code that runs between yields, where the owner's
/// <see cref="LifetimeGuard"/> cannot be held for the whole call.
/// </summary>
/// <remarks>
/// The generator holds a <see cref="LifetimeGuard.Lease"/>, so the owner's model stays alive until
/// the generator is disposed, even when the owner is disposed first. Appending and each model step
/// throw <see cref="ObjectDisposedException"/> once the owner has been disposed. The owner must
/// dispose with <see cref="LifetimeGuard.TryDispose(Action)"/>.
/// </remarks>
internal sealed class GuardedGenerator : IDisposable
{
    private readonly LifetimeGuard _lifetime;
    private readonly LifetimeGuard.Lease _lease;
    private readonly GeneratorParams _params;

    private GuardedGenerator(LifetimeGuard lifetime, LifetimeGuard.Lease lease, GeneratorParams generatorParams, Generator generator)
    {
        _lifetime = lifetime;
        _lease = lease;
        _params = generatorParams;
        Generator = generator;
    }

    /// <summary>Gets the generator, for reads.</summary>
    public Generator Generator { get; }

    /// <summary>Creates parameters for <paramref name="model"/>, configures them and creates the generator.</summary>
    /// <exception cref="ObjectDisposedException">The owner has been disposed.</exception>
    public static GuardedGenerator Create(LifetimeGuard lifetime, Model model, Action<GeneratorParams> configure)
    {
        ArgumentNullException.ThrowIfNull(lifetime);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(configure);

        var lease = lifetime.AcquireLease();
        GeneratorParams? generatorParams = null;
        try
        {
            generatorParams = new GeneratorParams(model);
            configure(generatorParams);
            return new GuardedGenerator(lifetime, lease, generatorParams, new Generator(model, generatorParams));
        }
        catch
        {
            generatorParams?.Dispose();
            lease.Dispose();
            throw;
        }
    }

    /// <summary>Appends prompt tokens and runs the prompt through the model.</summary>
    /// <exception cref="ObjectDisposedException">The owner has been disposed.</exception>
    public void AppendTokens(ReadOnlySpan<int> tokens)
    {
        _lifetime.ThrowIfDisposed();
        Generator.AppendTokens(tokens);
    }

    /// <summary>Appends tokenized prompts and runs them through the model.</summary>
    /// <exception cref="ObjectDisposedException">The owner has been disposed.</exception>
    public void AppendTokenSequences(Sequences sequences)
    {
        _lifetime.ThrowIfDisposed();
        Generator.AppendTokenSequences(sequences);
    }

    /// <summary>Runs one model step.</summary>
    /// <exception cref="ObjectDisposedException">The owner has been disposed.</exception>
    public void GenerateNextToken()
    {
        _lifetime.ThrowIfDisposed();
        Generator.GenerateNextToken();
    }

    /// <summary>Gets whether generation has finished.</summary>
    public bool IsDone() => Generator.IsDone();

    /// <summary>Releases the generator, its parameters and then the lease.</summary>
    public void Dispose()
    {
        try
        {
            Generator.Dispose();
            _params.Dispose();
        }
        finally
        {
            _lease.Dispose();
        }
    }
}
