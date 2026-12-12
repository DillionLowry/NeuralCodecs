using NeuralCodecs.Torch.Config.Dia;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace NeuralCodecs.Torch.Modules.Dia;

/// <summary>
/// Attention module with support for Grouped Query Attention (GQA).
/// </summary>
public class Attention : Module<Tensor, Tensor, Tensor, int, Tensor>
{
    private readonly int _numQueryHeads;
    private readonly int _numKvHeads;
    private readonly int _headDim;
    private readonly bool _isCrossAttn;
    private readonly int _outputDim;
    private readonly int _projectedQueryDim;
    private readonly int _numGqaGroups;
    private readonly ScalarType _computeDtype;

    /// <summary>
    /// Query projection layer.
    /// </summary>
    public readonly DenseGeneral q_proj;

    /// <summary>
    /// Key projection layer.
    /// </summary>
    public readonly DenseGeneral k_proj;

    /// <summary>
    /// Value projection layer.
    /// </summary>
    public readonly DenseGeneral v_proj;

    /// <summary>
    /// Output projection layer.
    /// </summary>
    public readonly DenseGeneral o_proj;

    /// <summary>
    /// Rotary positional embedding layer.
    /// </summary>
    public readonly RotaryEmbedding _rotaryEmb;

    /// <summary>
    /// Creates a new Attention module.
    /// </summary>
    /// <param name="config">Model configuration</param>
    /// <param name="qEmbedDim">Query embedding dimension</param>
    /// <param name="kvEmbedDim">Key/value embedding dimension</param>
    /// <param name="numQueryHeads">Number of query heads</param>
    /// <param name="numKvHeads">Number of key/value heads</param>
    /// <param name="headDim">Dimension per head</param>
    /// <param name="computeDtype">Computation data type</param>
    /// <param name="isCrossAttn">Whether this is cross-attention</param>
    /// <param name="outEmbedDim">Output embedding dimension (if different from query)</param>
    public Attention(
        DiaConfig config,
        int qEmbedDim,
        int kvEmbedDim,
        int numQueryHeads,
        int numKvHeads,
        int headDim,
        ScalarType computeDtype,
        bool isCrossAttn = false,
        int? outEmbedDim = null)
        : base(nameof(Attention))
    {
        _numQueryHeads = numQueryHeads;
        _numKvHeads = numKvHeads;
        _headDim = headDim;
        _isCrossAttn = isCrossAttn;
        _outputDim = outEmbedDim ?? qEmbedDim;
        _projectedQueryDim = numQueryHeads * headDim;
        _computeDtype = computeDtype;
        if (numQueryHeads % numKvHeads != 0)
        {
            throw new ArgumentException(
                $"num_query_heads ({numQueryHeads}) must be divisible by num_kv_heads ({numKvHeads})");
        }

        _numGqaGroups = numQueryHeads / numKvHeads;

        // Projection layers
        q_proj = new DenseGeneral(
            inShapes: new[] { qEmbedDim },
            outFeatures: new[] { numQueryHeads, headDim },
            axis: new[] { -1 },
            weightDtype: computeDtype
        );

        k_proj = new DenseGeneral(
            inShapes: new[] { kvEmbedDim },
            outFeatures: new[] { numKvHeads, headDim },
            axis: new[] { -1 },
            weightDtype: computeDtype
        );

        v_proj = new DenseGeneral(
            inShapes: new[] { kvEmbedDim },
            outFeatures: new[] { numKvHeads, headDim },
            axis: new[] { -1 },
            weightDtype: computeDtype
        );

        o_proj = new DenseGeneral(
            inShapes: new[] { numQueryHeads, headDim },
            outFeatures: new[] { _outputDim },
            axis: new[] { -2, -1 },
            weightDtype: computeDtype
        );

        RegisterComponents();

        // Create Rotary embeddings after registering components
        // because they aren't in the model's state dict
        _rotaryEmb = new RotaryEmbedding(
            embeddingDims: headDim,
            minTimescale: config.Model.RopeMinTimescale,
            maxTimescale: config.Model.RopeMaxTimescale,
            computeDtype: computeDtype
        );
    }

    /// <summary>
    /// Repeats the key-value tensor along the head dimension.
    /// </summary>
    /// <param name="x">Tensor [batchSize, nKVHeads, seqLen, headDim].</param>
    /// <param name="nRep">Repetition count. 1 returns <paramref name="x"/> unchanged.</param>
    /// <returns>Tensor [batchSize, nKVHeads * nRep, seqLen, headDim].</returns>
    public static Tensor RepeatKV(Tensor x, int nRep)
    {
        if (nRep == 1)
        {
            return x;
        }
        var batchSize = x.shape[0];
        var nKVHeads = x.shape[1];
        var seqLen = x.shape[2];
        var headDim = x.shape[3];

        return WrappedTensorDisposeScope(() =>
        {
            var expanded = x.unsqueeze(2)
                           .expand(batchSize, nKVHeads, nRep, seqLen, headDim);
            return expanded.reshape(batchSize, nKVHeads * nRep, seqLen, headDim);
        });
    }

    /// <summary>
    /// Computes the forward pass of the model using the provided query tensor, key-value tensor,  query positions,
    /// and the current index.
    /// </summary>
    /// <param name="Xq">The query tensor, representing the input data for the query stream.</param>
    /// <param name="Xkv">The key-value tensor, representing the input data for the key-value stream.</param>
    /// <param name="qPositions">The tensor containing positional information for the query stream.</param>
    /// <param name="currentIndex">The current index in the sequence, used for processing the input data.</param>
    /// <returns>A <see cref="Tensor"/> representing the result of the forward pass computation.</returns>
    public override Tensor forward(Tensor Xq, Tensor Xkv, Tensor qPositions, int currentIndex)
        => forward(Xq, Xkv, qPositions, currentIndex, null, null, null, false, false);

    /// <summary>
    /// Computes self-attention or cross-attention output.
    /// </summary>
    /// <remarks>Self-attention computes keys and values from the input. Cross-attention reads them from
    /// <paramref name="cache"/>. The cache is updated when <paramref name="prefill"/> is
    /// <see langword="true"/> or when it is updated incrementally.</remarks>
    /// <param name="Xq">Query tensor [B, T, D]. T is typically 1 in auto-regressive generation.</param>
    /// <param name="Xkv">Key-value tensor [B, S, E]. S is typically 1 in auto-regressive generation.</param>
    /// <param name="qPositions">Query positions [B, T].</param>
    /// <param name="currentIndex">Cache write index in auto-regressive generation.</param>
    /// <param name="kvPositions">Key-value positions [B, S]. Defaults to
    /// <paramref name="qPositions"/>.</param>
    /// <param name="attnMask">Optional mask. Positions with <see langword="false"/> are masked out. Typically
    /// used for non-causal attention.</param>
    /// <param name="cache">Key-value cache for auto-regressive decoding. Required for
    /// cross-attention.</param>
    /// <param name="prefill">Whether to prefill the cache with the provided keys and values.</param>
    /// <param name="isCausal">Whether each position attends only to previous positions.</param>
    /// <returns>Attention output [B, T, D].</returns>
    /// <exception cref="ArgumentException">Thrown if <paramref name="cache"/> is <see langword="null"/> in
    /// cross-attention.</exception>
    public Tensor forward(
        Tensor Xq,  // [B, T, D] T = 1 in AR generation
        Tensor Xkv, // [B, S, E] S = 1 in AR generation
        Tensor qPositions,   // [B, T]
        int currentIndex,  // Current index for cache update
        Tensor? kvPositions,  // [B, S]
        Tensor? attnMask = null,  // None in Decoder Self Attention, Valid mask in others
        KVCache? cache = null,  // None in Encoder, KVCache in Decoder
        bool prefill = false,
        bool isCausal = false)
    {
        using var scope = NewDisposeScope();

        // Use qPositions for kvPositions if not provided
        kvPositions ??= qPositions;

        // Project queries, keys, and values
        var XqCompute = Xq.to(_computeDtype);
        Tensor XqBxTxNxH = q_proj.forward(XqCompute);  // [B, T, N_q, H]
        XqBxTxNxH = _rotaryEmb.forward(XqBxTxNxH, position: qPositions);  // Apply RoPE
        Tensor XqBxNxTxH = XqBxTxNxH.transpose(1, 2);  // [B, N_q, T, H]

        Tensor attnK;
        Tensor attnV;

        if (_isCrossAttn)
        {
            if (cache is null)
            {
                throw new ArgumentException(
                    "Cache must be provided for cross-attention. Use PrecomputeCrossAttnCache() to create it.");
            }
            attnK = cache.K;
            attnV = cache.V;
        }
        else
        {
            // For self-attention, compute KV and optionally update cache
            Tensor XkBxSxKxH = k_proj.forward(Xkv);  // [B, S, K, H]
            Tensor XvBxSxKxH = v_proj.forward(Xkv);  // [B, S, K, H]
            XkBxSxKxH = _rotaryEmb.forward(XkBxSxKxH, position: kvPositions);  // Apply RoPE

            Tensor XkBxKxSxH = XkBxSxKxH.transpose(1, 2);  // [B, K, S, H]
            Tensor XvBxKxSxH = XvBxSxKxH.transpose(1, 2);  // [B, K, S, H]

            if (cache == null)
            {
                attnK = XkBxKxSxH;
                attnV = XvBxKxSxH;
            }
            else
            {
                if (prefill)
                {
                    attnK = XkBxKxSxH;
                    attnV = XvBxKxSxH;
                    cache.Prefill(attnK, attnV);
                }
                else
                {
                    (attnK, attnV) = cache.Update(XkBxKxSxH, XvBxKxSxH, currentIndex);
                }
            }
        }
        if (_numGqaGroups > 1)
        {
            // Repeat keys and values for grouped query attention
            attnK = RepeatKV(attnK, _numGqaGroups);
            attnV = RepeatKV(attnV, _numGqaGroups);
        }

        var q = XqBxNxTxH;
        var k = attnK.to(_computeDtype, non_blocking: true);
        var v = attnV.to(_computeDtype, non_blocking: true);

        // Manual scaled dot-product attention is ~40% faster than torch.nn.functional.scaled_dot_product_attention
        var qk = matmul(q, k.transpose(-2, -1));

        if (isCausal)
        {
            var seqLen = qk.size(-1);
            var causalMask = triu(
               ones([seqLen, seqLen], dtype: @bool, device: qk.device),
               diagonal: 1
           );
            var fillMask = causalMask.logical_not();
            qk.masked_fill_(fillMask, float.NegativeInfinity);
        }
        else if (attnMask is not null)
        {
            qk.masked_fill_(attnMask.logical_not(), float.NegativeInfinity);
        }

        var attnWeights = softmax(qk, dim: -1);
        var attnOutput = matmul(attnWeights, v);
        var attnOutputTransposed = attnOutput.transpose(1, 2).contiguous();
        var output = o_proj.forward(attnOutputTransposed);

        return output.MoveToOuterDisposeScope();
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            q_proj?.Dispose();
            k_proj?.Dispose();
            v_proj?.Dispose();
            o_proj?.Dispose();
            _rotaryEmb?.Dispose();
        }

        base.Dispose(disposing);
    }
}