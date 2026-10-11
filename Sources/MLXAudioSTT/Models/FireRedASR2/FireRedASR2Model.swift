import Foundation
import HuggingFace
import MLX
import MLXAudioCore
import MLXLMCommon
import MLXNN

public final class FireRedASR2Conv2dSubsampling: Module {
    let subsampling: Int
    public let context: Int

    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "out") var out: Linear

    init(idim: Int, dModel: Int, outChannels: Int = 32) {
        self.subsampling = 4
        self.context = 7

        let subsampleIdim = ((idim - 1) / 2 - 1) / 2

        self._conv1.wrappedValue = Conv2d(
            inputChannels: 1,
            outputChannels: outChannels,
            kernelSize: 3,
            stride: 2
        )
        self._conv2.wrappedValue = Conv2d(
            inputChannels: outChannels,
            outputChannels: outChannels,
            kernelSize: 3,
            stride: 2
        )
        self._out.wrappedValue = Linear(outChannels * subsampleIdim, dModel)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = x.expandedDimensions(axis: 3)
        y = relu(conv1(y))
        y = relu(conv2(y))

        let batch = y.shape[0]
        let time = y.shape[1]
        let freq = y.shape[2]
        let channels = y.shape[3]

        y = y.transposed(0, 1, 3, 2)
        y = y.reshaped([batch, time, channels * freq])
        return out(y)
    }
}

public final class FireRedASR2RelPositionalEncoding {
    let pe: MLXArray

    init(dModel: Int, maxLen: Int = 5000) {
        let halfDim = dModel / 2
        var exponentValues = [Float](repeating: 0, count: halfDim)
        for i in 0..<halfDim {
            exponentValues[i] = Float(2 * i) * (-log(10000.0) / Float(dModel))
        }
        let divTerm = MLX.exp(MLXArray(exponentValues))

        // Row order: positive offsets maxLen-1...0, then negative -1...-(maxLen-1).
        var offsets = [Float]()
        offsets.reserveCapacity(2 * maxLen - 1)
        for position in stride(from: maxLen - 1, through: 0, by: -1) {
            offsets.append(Float(position))
        }
        for position in 1..<maxLen {
            offsets.append(Float(-position))
        }

        let angles = MLXArray(offsets).expandedDimensions(axis: 1)
            * divTerm.expandedDimensions(axis: 0)
        var encoding = MLX.stacked([MLX.sin(angles), MLX.cos(angles)], axis: -1)
            .reshaped([2 * maxLen - 1, 2 * halfDim])
        if 2 * halfDim != dModel {
            // Odd dModel: the final column stays zero, matching the original
            // element-wise loop which never writes it.
            let zeroColumn = MLXArray.zeros([2 * maxLen - 1, dModel - 2 * halfDim], type: Float.self)
            encoding = MLX.concatenated([encoding, zeroColumn], axis: -1)
        }
        self.pe = encoding.expandedDimensions(axis: 0)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let total = pe.shape[1]
        let length = x.shape[1]
        let start = total / 2 - length + 1
        let end = total / 2 + length
        return pe[0..., start..<end, 0...]
    }
}

final class FireRedASR2ConformerFeedForward: Module {
    @ModuleInfo(key: "net_0") var net0: LayerNorm
    @ModuleInfo(key: "net_1") var net1: Linear
    @ModuleInfo(key: "net_4") var net4: Linear

    init(dModel: Int) {
        self._net0.wrappedValue = LayerNorm(dimensions: dModel)
        self._net1.wrappedValue = Linear(dModel, dModel * 4)
        self._net4.wrappedValue = Linear(dModel * 4, dModel)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let residual = x
        var y = net0(x)
        y = net1(y)
        y = y * sigmoid(y)
        y = net4(y)
        return y + residual
    }
}

final class FireRedASR2ConformerConvolution: Module {
    @ModuleInfo(key: "pre_layer_norm") var preLayerNorm: LayerNorm
    @ModuleInfo(key: "pointwise_conv1") var pointwiseConv1: Linear
    @ModuleInfo(key: "depthwise_conv") var depthwiseConv: Conv1d
    @ModuleInfo(key: "batch_norm") var batchNorm: LayerNorm
    @ModuleInfo(key: "pointwise_conv2") var pointwiseConv2: Linear

    init(dModel: Int, kernelSize: Int = 33) {
        let padding = (kernelSize - 1) / 2

        self._preLayerNorm.wrappedValue = LayerNorm(dimensions: dModel)
        // Kernel-size-1 convolutions expressed as Linear (identical math on
        // channels-last [N, L, C] input) so weight quantization covers them.
        self._pointwiseConv1.wrappedValue = Linear(dModel, dModel * 4, bias: false)
        self._depthwiseConv.wrappedValue = Conv1d(
            inputChannels: dModel * 2,
            outputChannels: dModel * 2,
            kernelSize: kernelSize,
            padding: padding,
            groups: dModel * 2,
            bias: false
        )
        self._batchNorm.wrappedValue = LayerNorm(dimensions: dModel * 2)
        self._pointwiseConv2.wrappedValue = Linear(dModel * 2, dModel, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let residual = x
        var y = preLayerNorm(x)
        y = pointwiseConv1(y)
        let gluParts = MLX.split(y, parts: 2, axis: -1)
        y = gluParts[0] * sigmoid(gluParts[1])
        y = depthwiseConv(y)
        y = batchNorm(y)
        y = y * sigmoid(y)
        y = pointwiseConv2(y)
        return y + residual
    }
}

public final class FireRedASR2RelPosMultiHeadAttention: Module {
    let nHead: Int
    let dK: Int
    let scale: Float

    @ModuleInfo(key: "w_qs") var wQs: Linear
    @ModuleInfo(key: "w_ks") var wKs: Linear
    @ModuleInfo(key: "w_vs") var wVs: Linear
    @ModuleInfo(key: "layer_norm_q") var layerNormQ: LayerNorm
    @ModuleInfo(key: "layer_norm_k") var layerNormK: LayerNorm
    @ModuleInfo(key: "layer_norm_v") var layerNormV: LayerNorm
    @ModuleInfo(key: "fc") var fc: Linear
    @ModuleInfo(key: "linear_pos") var linearPos: Linear

    @ParameterInfo(key: "pos_bias_u") var posBiasU: MLXArray
    @ParameterInfo(key: "pos_bias_v") var posBiasV: MLXArray

    init(nHead: Int, dModel: Int) {
        self.nHead = nHead
        self.dK = dModel / nHead
        self.scale = 1.0 / sqrt(Float(self.dK))

        self._wQs.wrappedValue = Linear(dModel, nHead * dK, bias: false)
        self._wKs.wrappedValue = Linear(dModel, nHead * dK, bias: false)
        self._wVs.wrappedValue = Linear(dModel, nHead * dK, bias: false)
        self._layerNormQ.wrappedValue = LayerNorm(dimensions: dModel)
        self._layerNormK.wrappedValue = LayerNorm(dimensions: dModel)
        self._layerNormV.wrappedValue = LayerNorm(dimensions: dModel)
        self._fc.wrappedValue = Linear(nHead * dK, dModel, bias: false)
        self._linearPos.wrappedValue = Linear(dModel, nHead * dK, bias: false)
        self._posBiasU.wrappedValue = MLXArray.zeros([nHead, dK], type: Float.self)
        self._posBiasV.wrappedValue = MLXArray.zeros([nHead, dK], type: Float.self)
    }

    /// Gather indices implementing `relShift` on the `[B, nHead, T, 2T-1]`
    /// BD scores without the concat/reshape/slice data movement: the shifted
    /// band is `BD[i, j] = raw[i, j + (T-1) - i]`, a pure row-dependent gather
    /// whose indices are content-independent and shared by every encoder
    /// layer at a given T. Shape `[1, 1, T, T]`; `takeAlong` broadcasts it
    /// over the batch/head axes. (Verified element-for-element against the
    /// original concat/reshape relShift — an earlier `j + T - i` version was
    /// off by one frame and subtly degraded encoder outputs.)
    public static func relShiftIndices(_ t: Int) -> MLXArray {
        let r = MLXArray((0..<t).map { Int32($0) })
        // idx[i, j] = j + (T-1) - i
        let idx = r.expandedDimensions(axis: 0)
            + (MLXArray(Int32(t - 1)) - r).expandedDimensions(axis: 1)
        return idx.reshaped([1, 1, t, t])
    }

    /// `bdIndices` is the output of ``relShiftIndices(_:)` for the current
    /// frame count, precomputed once per encoder forward by the caller.
    func callAsFunction(
        _ q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        posEmb: MLXArray,
        bdIndices: MLXArray
    ) -> MLXArray {
        let batch = q.shape[0]
        let time = q.shape[1]
        let residual = q

        let qProj = wQs(layerNormQ(q)).reshaped([batch, time, nHead, dK]).transposed(0, 2, 1, 3)
        let kProj = wKs(layerNormK(k)).reshaped([batch, k.shape[1], nHead, dK]).transposed(0, 2, 1, 3)
        let vProj = wVs(layerNormV(v)).reshaped([batch, v.shape[1], nHead, dK]).transposed(0, 2, 1, 3)
        let pProj = linearPos(posEmb).reshaped([posEmb.shape[0], posEmb.shape[1], nHead, dK]).transposed(0, 2, 1, 3)

        // Add the per-head positional biases directly in [B, nHead, T, dK]
        // layout instead of transposing back and forth.
        let qWithBiasU = qProj + posBiasU.reshaped([1, nHead, 1, dK])
        // Fold the softmax scale into the position-bias branch: SDPA applies
        // `scale` to the content term (q·k) itself, so the additive mask
        // must carry BD * scale.
        let qWithBiasV = (qProj + posBiasV.reshaped([1, nHead, 1, dK])) * MLXArray(scale)

        // BD scores [B, nHead, T, 2T-1], then gather the relShifted band to
        // [B, nHead, T, T] and feed it to SDPA as the additive mask — fusing
        // the softmax and the ·V matmul into one kernel.
        let bdRaw = qWithBiasV.matmul(pProj.transposed(0, 1, 3, 2))
        let additiveMask = takeAlong(bdRaw, bdIndices, axis: -1)

        let attended = MLXFast.scaledDotProductAttention(
            queries: qWithBiasU,
            keys: kProj,
            values: vProj,
            scale: scale,
            mask: additiveMask
        )
        var output = attended
        output = output.transposed(0, 2, 1, 3).reshaped([batch, time, nHead * dK])
        output = fc(output)
        return output + residual
    }
}

public final class FireRedASR2ConformerBlock: Module {
    @ModuleInfo(key: "ffn1") var ffn1: FireRedASR2ConformerFeedForward
    @ModuleInfo(key: "mhsa") var mhsa: FireRedASR2RelPosMultiHeadAttention
    @ModuleInfo(key: "conv") var conv: FireRedASR2ConformerConvolution
    @ModuleInfo(key: "ffn2") var ffn2: FireRedASR2ConformerFeedForward
    @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm

    init(dModel: Int, nHead: Int, kernelSize: Int = 33) {
        self._ffn1.wrappedValue = FireRedASR2ConformerFeedForward(dModel: dModel)
        self._mhsa.wrappedValue = FireRedASR2RelPosMultiHeadAttention(nHead: nHead, dModel: dModel)
        self._conv.wrappedValue = FireRedASR2ConformerConvolution(dModel: dModel, kernelSize: kernelSize)
        self._ffn2.wrappedValue = FireRedASR2ConformerFeedForward(dModel: dModel)
        self._layerNorm.wrappedValue = LayerNorm(dimensions: dModel)
    }

    public func callAsFunction(_ x: MLXArray, posEmb: MLXArray, bdIndices: MLXArray) -> MLXArray {
        var y = MLXArray(Float(0.5)) * x + MLXArray(Float(0.5)) * ffn1(x)
        y = mhsa(y, k: y, v: y, posEmb: posEmb, bdIndices: bdIndices)
        y = conv(y)
        y = MLXArray(Float(0.5)) * y + MLXArray(Float(0.5)) * ffn2(y)
        return layerNorm(y)
    }
}

public final class FireRedASR2Encoder: Module {
    @ModuleInfo(key: "input_preprocessor") public var inputPreprocessor: FireRedASR2Conv2dSubsampling
    @ModuleInfo(key: "layer_stack") public var layerStack: [FireRedASR2ConformerBlock]

    public let positionalEncoding: FireRedASR2RelPositionalEncoding

    init(config: FireRedASR2Config) {
        self._inputPreprocessor.wrappedValue = FireRedASR2Conv2dSubsampling(
            idim: config.idim,
            dModel: config.encoder.dModel
        )
        self._layerStack.wrappedValue = (0..<config.encoder.nLayers).map { _ in
            FireRedASR2ConformerBlock(
                dModel: config.encoder.dModel,
                nHead: config.encoder.nHead,
                kernelSize: config.encoder.kernelSize
            )
        }
        self.positionalEncoding = FireRedASR2RelPositionalEncoding(
            dModel: config.encoder.dModel,
            maxLen: config.encoder.peMaxlen
        )
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.shape[0]
        let padRight = MLXArray.zeros(
            [batch, inputPreprocessor.context - 1, x.shape[2]],
            type: Float.self
        )
        var y = MLX.concatenated([x, padRight], axis: 1)
        y = inputPreprocessor(y)
        let posEmb = positionalEncoding(y)
        // Content-independent relShift gather indices, built once per forward
        // and shared by all layers (see FireRedASR2RelPosMultiHeadAttention).
        let bdIndices = FireRedASR2RelPosMultiHeadAttention.relShiftIndices(y.shape[1])
        for layer in layerStack {
            y = layer(y, posEmb: posEmb, bdIndices: bdIndices)
        }
        return y
    }
}

final class FireRedASR2PositionalEncoding {
    let pe: MLXArray

    init(dModel: Int, maxLen: Int = 5000) {
        let halfDim = dModel / 2
        var exponentValues = [Float](repeating: 0, count: halfDim)
        for i in 0..<halfDim {
            exponentValues[i] = Float(2 * i) * (-log(10000.0) / Float(dModel))
        }
        let divTerm = MLX.exp(MLXArray(exponentValues))

        let positions = MLXArray((0..<maxLen).map { Float($0) })
        let angles = positions.expandedDimensions(axis: 1)
            * divTerm.expandedDimensions(axis: 0)
        var encoding = MLX.stacked([MLX.sin(angles), MLX.cos(angles)], axis: -1)
            .reshaped([maxLen, 2 * halfDim])
        if 2 * halfDim != dModel {
            let zeroColumn = MLXArray.zeros([maxLen, dModel - 2 * halfDim], type: Float.self)
            encoding = MLX.concatenated([encoding, zeroColumn], axis: -1)
        }
        self.pe = encoding.expandedDimensions(axis: 0)
    }

    func callAsFunction(length: Int, offset: Int = 0) -> MLXArray {
        pe[0..., offset..<(offset + length), 0...]
    }
}

/// Cast to fp16 unless already fp16. The incremental decode loop keeps its
/// hidden states in fp16 end to end (see `decodeOneStepBuffered`), so the
/// cast is a no-op there and only fires for fp32 callers (cross-KV
/// projection from the fp32 encoder output, the one-shot training-style
/// forward, the opt-in compiled step).
private func asFP16IfNeeded(_ x: MLXArray) -> MLXArray {
    x.dtype == .float16 ? x : x.asType(.float16)
}

/// Cross-attention K/V storage for a decode run. `dense` is the fp16
/// form ([B, nHead, T, dK]); `quantized` packs both tensors with
/// `MLX.quantized`:
/// - K keeps its natural `[B, nHead, T, dK]` layout, packed along dK
///   (per-token scales), used via `quantizedMM(q, kW, transpose: true)`
/// - V is stored transposed `[B, nHead, dK, T]`, packed along T
///   (per-token-group scales), used via `quantizedMM(probs, vW,
///   transpose: true)` = `probs @ V`
///
/// T is padded up to a multiple of the group size (zero rows); callers
/// must mask t >= T with the additive cross mask.
enum FireRedASR2CrossKVStorage {
    case dense(keys: MLXArray, values: MLXArray)
    case quantized(
        kW: MLXArray, kScales: MLXArray, kBiases: MLXArray?,
        vW: MLXArray, vScales: MLXArray, vBiases: MLXArray?,
        bits: Int, groupSize: Int)
}

final class FireRedASR2DecoderMultiHeadAttention: Module {
    let nHead: Int
    let dK: Int
    let scale: Float

    @ModuleInfo(key: "w_qs") var wQs: Linear
    @ModuleInfo(key: "w_ks") var wKs: Linear
    @ModuleInfo(key: "w_vs") var wVs: Linear
    @ModuleInfo(key: "fc") var fc: Linear

    init(dModel: Int, nHead: Int) {
        self.nHead = nHead
        self.dK = dModel / nHead
        self.scale = 1.0 / sqrt(Float(self.dK))

        self._wQs.wrappedValue = Linear(dModel, nHead * dK)
        self._wKs.wrappedValue = Linear(dModel, nHead * dK, bias: false)
        self._wVs.wrappedValue = Linear(dModel, nHead * dK)
        self._fc.wrappedValue = Linear(nHead * dK, dModel)
    }

    // Cross-attention projections. fp16 outputs: keys/values are cached and
    // re-read every decode step (halving that traffic), and SDPA requires
    // query/key/value in one dtype.
    func projectQueries(_ q: MLXArray) -> MLXArray {
        asFP16IfNeeded(wQs(q).reshaped([q.shape[0], q.shape[1], nHead, dK]).transposed(0, 2, 1, 3))
    }

    func projectKeys(_ k: MLXArray) -> MLXArray {
        asFP16IfNeeded(wKs(k).reshaped([k.shape[0], k.shape[1], nHead, dK]).transposed(0, 2, 1, 3))
    }

    func projectValues(_ v: MLXArray) -> MLXArray {
        asFP16IfNeeded(wVs(v).reshaped([v.shape[0], v.shape[1], nHead, dK]).transposed(0, 2, 1, 3))
    }

    /// Attention over pre-projected queries/keys/values in [B, nHead, T, dK]
    /// layout; returns [B, Tq, dModel] after the output projection.
    /// `mask` is a boolean [B, Tk] valid-position mask; `additiveMask` is the
    /// precomputed additive equivalent ([B, 1, 1, Tk], 0 / -1e9) — pass it to
    /// skip rebuilding the additive mask on every call in a decode loop.
    /// `beamFold` > 1 means the query batch dim is (segment x beam) in
    /// segment-major order while keys/values/mask carry one copy per segment:
    /// beams are folded into the query *sequence* axis (never the head axis —
    /// a flattened head*beam axis would take SDPA's slow fallback, while
    /// querySequenceLength = beam <= 8 dispatches to the fast vector kernel
    /// with gqa_factor = nHead), so each segment's KV is read once per step
    /// instead of once per beam.
    func attend(
        queries qProj: MLXArray,
        keys kProj: MLXArray,
        values vProj: MLXArray,
        mask: MLXArray? = nil,
        additiveMask: MLXArray? = nil,
        beamFold: Int = 1
    ) -> MLXArray {
        let batch = qProj.shape[0]

        let additive = additiveMask ?? mask.map {
            let zero = MLXArray.zeros($0.shape, dtype: qProj.dtype)
            let negInf = MLXArray.full($0.shape, values: MLXArray(Float(-1e9)), dtype: qProj.dtype)
            return MLX.where($0, zero, negInf).expandedDimensions(axis: 1)
        }
        var attended: MLXArray
        if beamFold > 1 {
            let segCount = batch / beamFold
            let tq = qProj.shape[2]
            // [S*B, H, Tq, dK] -> [S, B, H, Tq, dK] -> [S, H, B*Tq, dK]:
            // beams become extra query *positions* (rank stays 4, plain
            // gqa_factor=1 SDPA — Tq*beamFold <= 8 keeps the fast vector
            // kernel), so each segment's KV is read once per step instead
            // of once per beam.
            let folded = qProj
                .reshaped([segCount, beamFold, nHead, tq, dK])
                .transposed(0, 2, 1, 3, 4)
                .reshaped([segCount, nHead, beamFold * tq, dK])
            let out = MLXFast.scaledDotProductAttention(
                queries: folded,
                keys: kProj,
                values: vProj,
                scale: scale,
                mask: additive
            )
            // [S, H, B*Tq, dK] -> [S, H, B, Tq, dK] -> [S, B, H, Tq, dK]
            // -> [S*B, H, Tq, dK]
            attended = out
                .reshaped([segCount, nHead, beamFold, tq, dK])
                .transposed(0, 2, 1, 3, 4)
                .reshaped(qProj.shape)
        } else {
            attended = MLXFast.scaledDotProductAttention(
                queries: qProj,
                keys: kProj,
                values: vProj,
                scale: scale,
                mask: additive
            )
        }
        var output = attended
        output = output.transposed(0, 2, 1, 3).reshaped([batch, qProj.shape[2], nHead * dK])
        return fc(output)
    }

    /// Quantized-KV variant of ``attend(queries:keys:values:mask:additiveMask:beamFold:)``.
    /// Same math, but the two attention matmuls run as `quantizedMM` against
    /// int8-packed K/V, halving the per-step cross-KV read traffic (the
    /// decode loop is bandwidth-bound). Trades SDPA's fused softmax for two
    /// quantized GEMMs + an explicit softmax; the softmax runs in fp32 and
    /// the probs are cast back so the V matmul stays fp16. Beam folding is
    /// identical to the dense path.
    func attendQuantized(
        queries qProj: MLXArray,
        kW: MLXArray, kScales: MLXArray, kBiases: MLXArray?,
        vW: MLXArray, vScales: MLXArray, vBiases: MLXArray?,
        bits: Int, groupSize: Int,
        additiveMask: MLXArray? = nil,
        beamFold: Int = 1
    ) -> MLXArray {
        let batch = qProj.shape[0]
        let tq = qProj.shape[2]

        var q = qProj
        var segCount = batch
        if beamFold > 1 {
            segCount = batch / beamFold
            // [S*B, H, Tq, dK] -> [S, H, B*Tq, dK]: beams become extra query
            // positions (see attend's beamFold comment).
            q = q
                .reshaped([segCount, beamFold, nHead, tq, dK])
                .transposed(0, 2, 1, 3, 4)
                .reshaped([segCount, nHead, beamFold * tq, dK])
        }

        // scores = q @ K^T * scale (+ additive mask); K is [S, H, T, dK]
        // packed along dK, so transpose: true gives [S, H, B*Tq, T].
        var scores = quantizedMM(
            q, kW, scales: kScales, biases: kBiases,
            transpose: true, groupSize: groupSize, bits: bits)
        scores = scores * MLXArray(scale)
        if let additiveMask {
            scores = scores + additiveMask
        }
        // fp32 softmax for the same numerical headroom SDPA's internal
        // accumulation has, then back to fp16 for the V matmul.
        let probs = softmax(scores.asType(.float32), axis: -1).asType(.float16)
        // V is stored transposed ([S, H, dK, T], packed along T), so
        // transpose: true computes probs @ V -> [S, H, B*Tq, dK].
        var attended = quantizedMM(
            probs, vW, scales: vScales, biases: vBiases,
            transpose: true, groupSize: groupSize, bits: bits)

        if beamFold > 1 {
            attended = attended
                .reshaped([segCount, nHead, beamFold, tq, dK])
                .transposed(0, 2, 1, 3, 4)
                .reshaped(qProj.shape)
        }
        var output = attended
        output = output.transposed(0, 2, 1, 3).reshaped([batch, tq, nHead * dK])
        return fc(output)
    }

    func callAsFunction(
        _ q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        mask: MLXArray? = nil
    ) -> MLXArray {
        attend(
            queries: projectQueries(q),
            keys: projectKeys(k),
            values: projectValues(v),
            mask: mask
        )
    }
}

final class FireRedASR2PositionwiseFeedForward: Module {
    @ModuleInfo(key: "w_1") var w1: Linear
    @ModuleInfo(key: "w_2") var w2: Linear

    init(dModel: Int, dFF: Int) {
        self._w1.wrappedValue = Linear(dModel, dFF)
        self._w2.wrappedValue = Linear(dFF, dModel)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(gelu(w1(x)))
    }
}

/// Decoder self-attention with a fused QKV projection: one matmul per step
/// instead of three (w_qs/w_ks/w_vs are fused into `w_qkv` at load time —
/// see `FireRedASR2Model.sanitize`). Incremental decoding is dispatch-bound
/// (~350 tiny kernels per token at ~45 µs each), so every kernel removed
/// from the step is a direct win.
final class FireRedASR2DecoderSelfAttention: Module {
    let nHead: Int
    let dK: Int
    let scale: Float

    @ModuleInfo(key: "w_qkv") var wQkv: Linear
    @ModuleInfo(key: "fc") var fc: Linear

    init(dModel: Int, nHead: Int) {
        self.nHead = nHead
        self.dK = dModel / nHead
        self.scale = 1.0 / sqrt(Float(self.dK))

        self._wQkv.wrappedValue = Linear(dModel, 3 * nHead * dK)
        self._fc.wrappedValue = Linear(nHead * dK, dModel)
    }

    /// Project x to queries/keys/values with one matmul; each returned as
    /// [B, nHead, T, dK]. Outputs are fp16: the K/V land in fp16 caches and
    /// SDPA requires query/key/value to share a dtype (mixed dtypes get
    /// astype'd to a common one, materializing an fp32 copy of the KV on
    /// every step and defeating the fp16 cache's bandwidth savings). The
    /// cast is applied to the fused tensor once — casting after the split
    /// would cost three extra kernel dispatches per layer per step — and is
    /// skipped entirely when the decode loop already runs fp16 (see
    /// `decodeOneStepBuffered`).
    func projectQKV(_ x: MLXArray) -> (MLXArray, MLXArray, MLXArray) {
        let batch = x.shape[0]
        let time = x.shape[1]
        let fused = asFP16IfNeeded(wQkv(x))
        let dim = nHead * dK
        func splitHeads(_ y: MLXArray) -> MLXArray {
            y.reshaped([batch, time, nHead, dK]).transposed(0, 2, 1, 3)
        }
        return (
            splitHeads(fused[0..., 0..., 0..<dim]),
            splitHeads(fused[0..., 0..., dim..<(2 * dim)]),
            splitHeads(fused[0..., 0..., (2 * dim)...])
        )
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray? = nil) -> MLXArray {
        let (queries, keys, values) = projectQKV(x)
        return attend(queries: queries, keys: keys, values: values, mask: mask)
    }

    /// Attention over pre-projected queries/keys/values in [B, nHead, T, dK]
    /// layout; returns [B, Tq, dModel] after the output projection.
    func attend(
        queries qProj: MLXArray,
        keys kProj: MLXArray,
        values vProj: MLXArray,
        mask: MLXArray? = nil
    ) -> MLXArray {
        let batch = qProj.shape[0]

        let additiveMask = mask.map {
            let zero = MLXArray.zeros($0.shape, dtype: qProj.dtype)
            let negInf = MLXArray.full($0.shape, values: MLXArray(Float(-1e9)), dtype: qProj.dtype)
            return MLX.where($0, zero, negInf).expandedDimensions(axis: 1)
        }
        let attended = MLXFast.scaledDotProductAttention(
            queries: qProj,
            keys: kProj,
            values: vProj,
            scale: scale,
            mask: additiveMask
        )
        let output = attended.transposed(0, 2, 1, 3).reshaped([batch, qProj.shape[2], nHead * dK])
        return fc(output)
    }
}

/// Per-layer self-attention KV cache for incremental decoding. Keys/values
/// are stored post-projection in [B, nHead, T, dK] layout.
public struct FireRedASR2DecoderKVCache {
    public var keys: MLXArray
    public var values: MLXArray

    public init(keys: MLXArray, values: MLXArray) {
        self.keys = keys
        self.values = values
    }
}

/// Per-layer self-attention KV cache backed by a preallocated
/// `[B, nHead, capacity, dK]` buffer. Each decode step writes the new K/V via
/// slice assignment and attends over the valid prefix `0..<length`, avoiding
/// the per-step concatenation (full copy) of ``FireRedASR2DecoderKVCache``.
struct FireRedASR2DecoderKVBufferCache {
    var keys: MLXArray
    var values: MLXArray
    /// Number of valid positions written into the buffers.
    var length: Int

    init(batch: Int, nHead: Int, dK: Int, capacity: Int) {
        // fp16: the valid prefix is re-read in full on every decode step, so
        // the cache dtype directly sets per-step attention read traffic.
        self.keys = MLXArray.zeros([batch, nHead, capacity, dK], dtype: .float16)
        self.values = MLXArray.zeros([batch, nHead, capacity, dK], dtype: .float16)
        self.length = 0
    }
}

final class FireRedASR2DecoderLayer: Module {
    @ModuleInfo(key: "self_attn_norm") var selfAttnNorm: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: FireRedASR2DecoderSelfAttention
    @ModuleInfo(key: "cross_attn_norm") var crossAttnNorm: LayerNorm
    @ModuleInfo(key: "cross_attn") var crossAttn: FireRedASR2DecoderMultiHeadAttention
    @ModuleInfo(key: "mlp_norm") var mlpNorm: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: FireRedASR2PositionwiseFeedForward

    init(dModel: Int, nHead: Int) {
        self._selfAttnNorm.wrappedValue = LayerNorm(dimensions: dModel)
        self._selfAttn.wrappedValue = FireRedASR2DecoderSelfAttention(dModel: dModel, nHead: nHead)
        self._crossAttnNorm.wrappedValue = LayerNorm(dimensions: dModel)
        self._crossAttn.wrappedValue = FireRedASR2DecoderMultiHeadAttention(dModel: dModel, nHead: nHead)
        self._mlpNorm.wrappedValue = LayerNorm(dimensions: dModel)
        self._mlp.wrappedValue = FireRedASR2PositionwiseFeedForward(dModel: dModel, dFF: dModel * 4)
    }

    func callAsFunction(
        _ x: MLXArray,
        encoderOutput: MLXArray,
        selfAttnMask: MLXArray? = nil
    ) -> MLXArray {
        let xNorm = selfAttnNorm(x)
        var y = x + selfAttn(xNorm, mask: selfAttnMask)
        y = y + crossAttn(crossAttnNorm(y), k: encoderOutput, v: encoderOutput)
        y = y + mlp(mlpNorm(y))
        return y
    }

    /// Incremental decode step for a single new token (`x` is [B, 1, dModel]).
    /// Appends the token's self-attention K/V to `cache` and attends over the
    /// full cache; cross-attention reuses the precomputed encoder K/V. The
    /// single-position query sees all history, so no causal mask is needed.
    func step(
        _ x: MLXArray,
        crossKeys: MLXArray,
        crossValues: MLXArray,
        cache: FireRedASR2DecoderKVCache?
    ) -> (MLXArray, FireRedASR2DecoderKVCache) {
        let xNorm = selfAttnNorm(x)
        let (queries, newKeys, newValues) = selfAttn.projectQKV(xNorm)
        var keys = newKeys
        var values = newValues
        if let cache {
            keys = MLX.concatenated([cache.keys, keys], axis: 2)
            values = MLX.concatenated([cache.values, values], axis: 2)
        }

        var y = x + selfAttn.attend(queries: queries, keys: keys, values: values)
        y = y + crossAttn.attend(
            queries: crossAttn.projectQueries(crossAttnNorm(y)),
            keys: crossKeys,
            values: crossValues
        )
        y = y + mlp(mlpNorm(y))

        return (y, FireRedASR2DecoderKVCache(keys: keys, values: values))
    }

    /// Buffer-backed variant of ``step(_:crossKeys:crossValues:cache:)``:
    /// appends the token's self-attention K/V into the preallocated buffer
    /// via slice assignment and attends over the valid prefix, avoiding a
    /// full cache copy on every decode step. Same math as the concat path.
    func step(
        _ x: MLXArray,
        crossKV: FireRedASR2CrossKVStorage,
        bufferCache: inout FireRedASR2DecoderKVBufferCache,
        crossMask: MLXArray? = nil,
        crossBeamFold: Int = 1
    ) -> MLXArray {
        let xNorm = selfAttnNorm(x)
        let (queries, newKeys, newValues) = selfAttn.projectQKV(xNorm)

        let start = bufferCache.length
        let end = start + newKeys.shape[2]
        if bufferCache.keys.shape[2] < end {
            // Not reached in practice (capacity is sized to the decode
            // length), but grow instead of corrupting state.
            let capacity = max(bufferCache.keys.shape[2] * 2, end)
            let grownKeys = MLXArray.zeros(
                [bufferCache.keys.shape[0], bufferCache.keys.shape[1], capacity, bufferCache.keys.shape[3]],
                dtype: bufferCache.keys.dtype
            )
            let grownValues = MLXArray.zeros(
                [bufferCache.values.shape[0], bufferCache.values.shape[1], capacity, bufferCache.values.shape[3]],
                dtype: bufferCache.values.dtype
            )
            grownKeys[0..., 0..., 0..<start, 0...] = bufferCache.keys[0..., 0..., 0..<start, 0...]
            grownValues[0..., 0..., 0..<start, 0...] = bufferCache.values[0..., 0..., 0..<start, 0...]
            bufferCache.keys = grownKeys
            bufferCache.values = grownValues
        }
        bufferCache.keys[0..., 0..., start..<end, 0...] = newKeys
        bufferCache.values[0..., 0..., start..<end, 0...] = newValues
        bufferCache.length = end

        var y = x + selfAttn.attend(
            queries: queries,
            keys: bufferCache.keys[0..., 0..., 0..<end, 0...],
            values: bufferCache.values[0..., 0..., 0..<end, 0...]
        )
        let crossQueries = crossAttn.projectQueries(crossAttnNorm(y))
        switch crossKV {
        case .dense(let keys, let values):
            y = y + crossAttn.attend(
                queries: crossQueries,
                keys: keys,
                values: values,
                additiveMask: crossMask,
                beamFold: crossBeamFold
            )
        case .quantized(let kW, let kScales, let kBiases, let vW, let vScales, let vBiases, let bits, let groupSize):
            y = y + crossAttn.attendQuantized(
                queries: crossQueries,
                kW: kW, kScales: kScales, kBiases: kBiases,
                vW: vW, vScales: vScales, vBiases: vBiases,
                bits: bits, groupSize: groupSize,
                additiveMask: crossMask,
                beamFold: crossBeamFold
            )
        }
        y = y + mlp(mlpNorm(y))

        return y
    }
}

final class FireRedASR2TransformerDecoder: Module {
    let sosID: Int
    let eosID: Int
    let padID: Int
    let nLayers: Int
    let scale: Float

    @ModuleInfo(key: "tgt_word_emb") var tgtWordEmb: Embedding
    @ModuleInfo(key: "layer_stack") var layerStack: [FireRedASR2DecoderLayer]
    @ModuleInfo(key: "layer_norm_out") var layerNormOut: LayerNorm
    @ModuleInfo(key: "tgt_word_prj") var tgtWordPrj: Linear

    let positionalEncoding: FireRedASR2PositionalEncoding

    init(config: FireRedASR2Config) {
        self.sosID = config.sosID
        self.eosID = config.eosID
        self.padID = config.padID
        self.nLayers = config.decoder.nLayers
        self.scale = sqrt(Float(config.decoder.dModel))

        self._tgtWordEmb.wrappedValue = Embedding(
            embeddingCount: config.odim,
            dimensions: config.decoder.dModel
        )
        self.positionalEncoding = FireRedASR2PositionalEncoding(
            dModel: config.decoder.dModel,
            maxLen: config.decoder.peMaxlen
        )
        self._layerStack.wrappedValue = (0..<config.decoder.nLayers).map { _ in
            FireRedASR2DecoderLayer(
                dModel: config.decoder.dModel,
                nHead: config.decoder.nHead
            )
        }
        self._layerNormOut.wrappedValue = LayerNorm(dimensions: config.decoder.dModel)
        self._tgtWordPrj.wrappedValue = Linear(config.decoder.dModel, config.odim, bias: false)
    }

    private func causalMask(length: Int) -> MLXArray {
        let positions = MLXArray((0..<length).map(Int32.init))
        let row = positions.expandedDimensions(axis: 1)
        let col = positions.expandedDimensions(axis: 0)
        return (row .>= col).expandedDimensions(axis: 0)
    }

    static func topK(_ x: MLXArray, k: Int) -> (MLXArray, MLXArray) {
        let count = min(max(k, 1), x.shape[x.ndim - 1])
        let sortedIndices = MLX.argSort(-x, axis: -1)
        if x.ndim == 1 {
            let topIndices = sortedIndices[0..<count]
            return (take(x, topIndices, axis: -1), topIndices)
        }
        let topIndices = sortedIndices[0..., 0..<count]
        // takeAlong binds each index row to the matching input row; plain
        // `take` would broadcast the flattened indices across every row.
        return (takeAlong(x, topIndices, axis: -1), topIndices)
    }

    func callAsFunction(
        _ tokens: MLXArray,
        encoderOutput: MLXArray
    ) -> MLXArray {
        let seqLen = tokens.shape[1]
        let causal = causalMask(length: seqLen)

        var hiddenStates = tgtWordEmb(tokens) * MLXArray(scale) + positionalEncoding(length: seqLen)
        for layer in layerStack {
            hiddenStates = layer(
                hiddenStates,
                encoderOutput: encoderOutput,
                selfAttnMask: causal
            )
        }

        return tgtWordPrj(layerNormOut(hiddenStates))
    }

    /// Precompute the per-layer cross-attention K/V projections of the encoder
    /// output ([B, nHead, T, dK]) once, instead of re-projecting at every
    /// decode step.
    func crossAttnKV(encoderOutput: MLXArray) -> [(keys: MLXArray, values: MLXArray)] {
        layerStack.map {
            ($0.crossAttn.projectKeys(encoderOutput), $0.crossAttn.projectValues(encoderOutput))
        }
    }

    /// Cross-KV as ``FireRedASR2CrossKVStorage``. With `quantizedBits` set,
    /// K/V are int-quantized (see the storage enum for layouts); T is padded
    /// up to a multiple of `groupSize` with zero rows, so the caller's
    /// additive cross mask must cover the padded length.
    func crossAttnKVStorage(
        encoderOutput: MLXArray,
        quantizedBits: Int? = nil,
        groupSize: Int = 64
    ) -> [FireRedASR2CrossKVStorage] {
        layerStack.map { layer in
            var keys = layer.crossAttn.projectKeys(encoderOutput)
            var values = layer.crossAttn.projectValues(encoderOutput)
            guard let bits = quantizedBits else {
                return .dense(keys: keys, values: values)
            }
            let t = keys.shape[2]
            let tPadded = ((t + groupSize - 1) / groupSize) * groupSize
            if tPadded != t {
                let padShape = [keys.shape[0], keys.shape[1], tPadded - t, keys.shape[3]]
                let zeros = MLXArray.zeros(padShape, dtype: keys.dtype)
                keys = MLX.concatenated([keys, zeros], axis: 2)
                values = MLX.concatenated([values, zeros], axis: 2)
            }
            let kQ = quantized(keys, groupSize: groupSize, bits: bits)
            // V stored transposed ([B, H, dK, T]) so the output matmul can
            // also run as quantizedMM(..., transpose: true).
            let vQ = quantized(values.transposed(0, 1, 3, 2), groupSize: groupSize, bits: bits)
            return .quantized(
                kW: kQ.wq, kScales: kQ.scales, kBiases: kQ.biases,
                vW: vQ.wq, vScales: vQ.scales, vBiases: vQ.biases,
                bits: bits, groupSize: groupSize)
        }
    }

    /// Incremental decode step: `token` holds only the newest token(s)
    /// ([B, T] with T typically 1) at absolute position `offset`.
    func decodeOneStep(
        _ token: MLXArray,
        crossKV: [(keys: MLXArray, values: MLXArray)],
        cache: [FireRedASR2DecoderKVCache?],
        offset: Int
    ) -> (MLXArray, [FireRedASR2DecoderKVCache?]) {
        var hiddenStates = tgtWordEmb(token) * MLXArray(scale)
            + positionalEncoding(length: token.shape[1], offset: offset)
        var newCaches: [FireRedASR2DecoderKVCache?] = []
        newCaches.reserveCapacity(layerStack.count)

        for (index, layer) in layerStack.enumerated() {
            let (next, newCache) = layer.step(
                hiddenStates,
                crossKeys: crossKV[index].keys,
                crossValues: crossKV[index].values,
                cache: cache[safe: index] ?? nil
            )
            hiddenStates = next
            newCaches.append(newCache)
        }

        hiddenStates = layerNormOut(hiddenStates)
        let logits = tgtWordPrj(hiddenStates[0..., (-1)..., 0...].squeezed(axis: 1))
        return (logits, newCaches)
    }

    /// Allocate per-layer self-attention KV buffers ([B, nHead, capacity, dK])
    /// for buffer-backed incremental decoding. `capacity` should cover the
    /// maximum number of decode steps (plus the SOS token).
    func makeKVBufferCache(batch: Int, capacity: Int) -> [FireRedASR2DecoderKVBufferCache] {
        layerStack.map { layer in
            FireRedASR2DecoderKVBufferCache(
                batch: batch,
                nHead: layer.selfAttn.nHead,
                dK: layer.selfAttn.dK,
                capacity: capacity
            )
        }
    }

    /// Buffer-backed variant of ``decodeOneStep(_:crossKV:cache:offset:)``:
    /// same math, but self-attention K/V are appended in place (slice
    /// assignment into preallocated buffers) instead of being concatenated
    /// and copied on every step.
    ///
    /// With quantized weights the hidden states run in fp16 end to end: cast
    /// once at the embedding output, passed through all layers without
    /// further casts (every projection matmul then also executes in fp16 —
    /// half the activation bandwidth and fp16 ALU rates, with 4-bit weights
    /// dequantizing directly to fp16), and cast back to fp32 for the final
    /// layer norm + logits so log-softmax and beam scoring keep fp32
    /// precision. Unquantized fp32 weights can't take fp16 inputs (MLX
    /// matmul requires matching dtypes), so there the loop stays fp32 and
    /// only the projections' outputs are cast.
    func decodeOneStepBuffered(
        _ token: MLXArray,
        crossKV: [FireRedASR2CrossKVStorage],
        cache: inout [FireRedASR2DecoderKVBufferCache],
        offset: Int,
        crossMask: MLXArray? = nil,
        crossBeamFold: Int = 1
    ) -> MLXArray {
        // QuantizedLinear dequantizes into the input dtype, so fp16 inputs
        // are only valid with quantized weights.
        let fp16Hidden = layerStack.allSatisfy { $0.selfAttn.wQkv is QuantizedLinear }
        var hiddenStates = tgtWordEmb(token) * MLXArray(scale)
            + positionalEncoding(length: token.shape[1], offset: offset)
        if fp16Hidden { hiddenStates = hiddenStates.asType(.float16) }

        for (index, layer) in layerStack.enumerated() {
            hiddenStates = layer.step(
                hiddenStates,
                crossKV: crossKV[index],
                bufferCache: &cache[index],
                crossMask: crossMask,
                crossBeamFold: crossBeamFold
            )
        }

        if fp16Hidden { hiddenStates = hiddenStates.asType(.float32) }
        hiddenStates = layerNormOut(hiddenStates)
        return tgtWordPrj(hiddenStates[0..., (-1)..., 0...].squeezed(axis: 1))
    }

    /// Number of leading entries in the compiled-step input/output layout
    /// before the per-layer arrays (token, peRow, writeMask, attnMask).
    private var compiledStepHeaderCount: Int { 4 }

    /// Compile the whole decode step (embedding -> layers -> layerNorm ->
    /// projection) into a single graph, eliminating per-op dispatch overhead.
    ///
    /// Everything step-dependent is passed as an input array so the graph
    /// structure is identical at every step:
    /// - `arrays[0]`: token `[B, 1]` int32
    /// - `arrays[1]`: positional-encoding row for the current offset `[1, 1, dModel]`
    /// - `arrays[2]`: write mask `[1, 1, capacity, 1]` (true at the write
    ///   position) — KV append becomes `MLX.where(writeMask, newK, keys)`,
    ///   a data dependency instead of slice assignment
    /// - `arrays[3]`: attention mask `[1, 1, capacity]` (true for valid
    ///   positions) — attention runs over the full capacity with masked
    ///   padding instead of a variable-length prefix slice
    /// - `arrays[4 + i]` / `arrays[4 + nLayers + i]`: per-layer self-attn
    ///   K/V buffers `[B, nHead, capacity, dK]`
    /// - `arrays[4 + 2*nLayers + i]` / `arrays[4 + 3*nLayers + i]`: per-layer
    ///   cross-attn K/V `[B, nHead, Tenc, dK]`
    ///
    /// `crossMask` / `crossBeamFold` are the batched beam search's additive
    /// cross-attention mask and beam folding (see
    /// ``FireRedASR2DecoderMultiHeadAttention/attend(queries:keys:values:mask:additiveMask:beamFold:)``);
    /// both are graph constants — captured at trace time, one copy per
    /// traced shape.
    ///
    /// Outputs: `[logits, keys0..., values0...]` (1 + 2 * nLayers arrays);
    /// the updated K/V are full new buffers produced by the where-scatter.
    ///
    /// The graph is traced on the first call and re-traced whenever an input
    /// shape changes (i.e. once per audio, since capacity/Tenc/beam derive
    /// from the encoder length).
    func makeCompiledDecodeStep(
        crossMask: MLXArray? = nil,
        crossBeamFold: Int = 1
    ) -> @Sendable ([MLXArray]) -> [MLXArray] {
        let header = compiledStepHeaderCount
        let n = nLayers
        // Same rule as decodeOneStepBuffered: fp16 hidden states only with
        // quantized weights (MLX matmul requires matching dtypes).
        let fp16Hidden = layerStack.allSatisfy { $0.selfAttn.wQkv is QuantizedLinear }
        return compile { [self] arrays in
            let token = arrays[0]
            let peRow = arrays[1]
            let writeMask = arrays[2]
            let attnMask = arrays[3]

            var hiddenStates = tgtWordEmb(token) * MLXArray(scale) + peRow
            if fp16Hidden { hiddenStates = hiddenStates.asType(.float16) }
            var updatedKeys: [MLXArray] = []
            var updatedValues: [MLXArray] = []
            updatedKeys.reserveCapacity(n)
            updatedValues.reserveCapacity(n)

            for index in 0..<n {
                let layer = layerStack[index]
                let keys = arrays[header + index]
                let values = arrays[header + n + index]
                let crossKeys = arrays[header + 2 * n + index]
                let crossValues = arrays[header + 3 * n + index]

                let xNorm = layer.selfAttnNorm(hiddenStates)
                let (queries, newKeys, newValues) = layer.selfAttn.projectQKV(xNorm)
                // Static-shape KV append: the write position is data (the
                // one-hot mask), so the graph shape never changes per step.
                let keysOut = MLX.where(writeMask, newKeys, keys)
                let valuesOut = MLX.where(writeMask, newValues, values)
                updatedKeys.append(keysOut)
                updatedValues.append(valuesOut)

                var y = hiddenStates + layer.selfAttn.attend(
                    queries: queries,
                    keys: keysOut,
                    values: valuesOut,
                    mask: attnMask
                )
                y = y + layer.crossAttn.attend(
                    queries: layer.crossAttn.projectQueries(layer.crossAttnNorm(y)),
                    keys: crossKeys,
                    values: crossValues,
                    additiveMask: crossMask,
                    beamFold: crossBeamFold
                )
                y = y + layer.mlp(layer.mlpNorm(y))
                hiddenStates = y
            }

            if fp16Hidden { hiddenStates = hiddenStates.asType(.float32) }
            hiddenStates = layerNormOut(hiddenStates)
            let logits = tgtWordPrj(hiddenStates[0..., (-1)..., 0...].squeezed(axis: 1))
            return [logits] + updatedKeys + updatedValues
        }
    }

    /// Compiled-graph variant of ``decodeOneStepBuffered(_:crossKV:cache:offset:)``.
    /// `peRow`, `writeMask` and `attnMask` are the per-step input arrays
    /// described in ``makeCompiledDecodeStep()``; `cache` is replaced with the
    /// updated buffers returned by the graph. Returns `nil` if the compiled
    /// call fails (caller should fall back to the buffer path).
    func decodeOneStepCompiled(
        _ token: MLXArray,
        crossKV: [(keys: MLXArray, values: MLXArray)],
        cache: inout [FireRedASR2DecoderKVBufferCache],
        peRow: MLXArray,
        writeMask: MLXArray,
        attnMask: MLXArray,
        compiledStep: ([MLXArray]) -> [MLXArray]
    ) -> MLXArray? {
        let n = nLayers
        var inputs: [MLXArray] = [token, peRow, writeMask, attnMask]
        inputs.reserveCapacity(compiledStepHeaderCount + 4 * n)
        for layerCache in cache { inputs.append(layerCache.keys) }
        for layerCache in cache { inputs.append(layerCache.values) }
        for kv in crossKV { inputs.append(kv.keys) }
        for kv in crossKV { inputs.append(kv.values) }

        let outputs = compiledStep(inputs)
        guard outputs.count == 1 + 2 * n else { return nil }

        for index in 0..<n {
            cache[index].keys = outputs[1 + index]
            cache[index].values = outputs[1 + n + index]
            cache[index].length += 1
        }
        return outputs[0]
    }

    func beamSearch(
        encoderOutput: MLXArray,
        beamSize: Int = 3,
        maxLen: Int = 0,
        softmaxSmoothing: Float = 1.25,
        lengthPenalty: Float = 0.6,
        eosPenalty: Float = 1.0,
        // 中止钩子(iOS 退后台):每个解码步循环顶部检查一次,命中立即 break,
        // 不再提交任何 GPU 工作(后台提交会被 Metal 拒绝、mlx-c 抛 C++ 异常杀进程)。
        // 返回的将是部分结果,调用方约定必须丢弃并视本次识别为已取消。
        shouldAbort: (@Sendable () -> Bool)? = nil,
        // Compiled decode step: correct but not faster than the buffer path
        // in benchmarks (the where-scatter over the full capacity adds GPU
        // work that offsets the dispatch savings), so it stays opt-in.
        // Unsupported in combination with crossKVQuantizeBits.
        useCompiledStep: Bool = false,
        // Quantize cross-attention K/V to int8 (packed, dequantized inside
        // the attention GEMMs). Halves per-step cross-KV read traffic; the
        // decode loop is bandwidth-bound. Opt-in pending accuracy A/B.
        crossKVQuantizeBits: Int? = nil
    ) -> ([Int32], [Float]) {
        let beamCount = max(1, beamSize)
        // Cap the default decode length at the expected token count
        // (encoder is 4x subsampled from 100 fps frames, ~8 tokens/s plus
        // margin) so audio without an EOS (e.g. noise) does not run to the
        // full encoder length.
        let maxDecode = maxLen > 0
            ? maxLen
            : min(encoderOutput.shape[1], encoderOutput.shape[1] * 4 / 100 * 8 + 8)
        // All beams share the same encoder output: project cross-attention
        // K/V once at batch 1. Beams are *not* tiled into the KV batch axis;
        // instead they are folded into the query sequence axis at attention
        // time (crossBeamFold), so each step reads one KV copy instead of
        // beamCount — the same sharing the batched path uses (beamFold).
        let crossKV = crossAttnKVStorage(
            encoderOutput: encoderOutput, quantizedBits: crossKVQuantizeBits)
        // Quantized K/V pad T up to the group size; the padded rows must be
        // masked out (the serial path otherwise runs unmasked).
        let crossMask: MLXArray? = crossKVQuantizeBits.map { _ in
            let t = encoderOutput.shape[1]
            let tPadded = ((t + 63) / 64) * 64
            let valid = MLXArray((0..<tPadded).map { Int32($0) }) .< Int32(t)
            let zero = MLXArray.zeros([tPadded], dtype: .float16)
            // Float16 typed scalars are gated on !arch(x86_64) in mlx-swift —
            // construct as Float and let full()'s dtype cast do the fp16
            // conversion so this also builds for the iOS simulator.
            let negInf = MLXArray.full([tPadded], values: MLXArray(Float(-3e4)), dtype: .float16)
            return MLX.where(valid, zero, negInf)
                .reshaped([1, 1, 1, tPadded])
        }

        var stepToken = MLX.full([beamCount, 1], values: Int32(sosID), type: Int32.self)
        var tokens = stepToken
        var scores = Array(repeating: -Float.greatestFiniteMagnitude, count: beamCount)
        scores[0] = 0
        var isFinished = Array(repeating: false, count: beamCount)
        // Preallocated per-layer KV buffers: each step appends via slice
        // assignment instead of concatenating (and copying) the full cache.
        // +1 covers the SOS step; the layer step grows the buffer if a
        // longer sequence ever exceeds it.
        let capacity = maxDecode + 1
        var caches = makeKVBufferCache(batch: beamCount, capacity: capacity)
        var confidences = Array(repeating: [Float](), count: beamCount)
        // Hoisted scalar arrays used inside the decode loop.
        let smoothingArray = MLXArray(softmaxSmoothing)
        let eosPenaltyArray = MLXArray(eosPenalty)

        // Compiled decode step: the whole step runs as one graph. The write
        // position and valid length are data (one-hot / boolean masks), not
        // graph structure, so the same traced graph serves every step. All
        // steps' masks are precomputed once ([capacity, capacity]); the
        // per-step mask is a row view. Falls back to the buffer path if the
        // compiled call ever fails. Dense cross-KV only — the compiled graph
        // has no quantized-KV inputs.
        let compiledStep = (useCompiledStep && crossKVQuantizeBits == nil)
            ? makeCompiledDecodeStep(crossBeamFold: beamCount)
            : nil
        let crossKVDense = compiledStep != nil
            ? crossAttnKV(encoderOutput: encoderOutput)
            : nil
        var compiledStepActive = compiledStep != nil
        var writeMaskAll: MLXArray?
        var attnMaskAll: MLXArray?
        if compiledStepActive {
            let positions = MLXArray((0..<capacity).map(Int32.init))
            let row = positions.expandedDimensions(axis: 1)
            let col = positions.expandedDimensions(axis: 0)
            writeMaskAll = (row .== col)
            attnMaskAll = (row .>= col)
            eval(writeMaskAll!, attnMaskAll!)
        }

        for step in 0..<maxDecode {
            // 退后台中止:必须在任何 GPU 提交(decodeOneStep*/eval)之前停下。
            if let shouldAbort, shouldAbort() { break }
            let logits: MLXArray
            if compiledStepActive, let compiledStep, let writeMaskAll, let attnMaskAll,
                let crossKVDense {
                let peRow = positionalEncoding(length: 1, offset: step)
                let writeMask = writeMaskAll[step].reshaped([1, 1, capacity, 1])
                let attnMask = attnMaskAll[step].reshaped([1, 1, capacity])
                if let compiledLogits = decodeOneStepCompiled(
                    stepToken,
                    crossKV: crossKVDense,
                    cache: &caches,
                    peRow: peRow,
                    writeMask: writeMask,
                    attnMask: attnMask,
                    compiledStep: compiledStep
                ) {
                    logits = compiledLogits
                } else {
                    // Compiled call failed; use the buffer path from here on.
                    compiledStepActive = false
                    logits = decodeOneStepBuffered(
                        stepToken,
                        crossKV: crossKV,
                        cache: &caches,
                        offset: step,
                        crossMask: crossMask,
                        crossBeamFold: beamCount
                    )
                }
            } else {
                logits = decodeOneStepBuffered(
                    stepToken,
                    crossKV: crossKV,
                    cache: &caches,
                    offset: step,
                    crossMask: crossMask,
                    crossBeamFold: beamCount
                )
            }

            var stepScores = logSoftmax(logits / smoothingArray, axis: -1)
            if eosPenalty != 1.0 {
                let scaledEOS = stepScores[0..., eosID..<(eosID + 1)] * eosPenaltyArray
                var pieces: [MLXArray] = []
                if eosID > 0 {
                    pieces.append(stepScores[0..., 0..<eosID])
                }
                pieces.append(scaledEOS)
                if eosID + 1 < stepScores.shape[1] {
                    pieces.append(stepScores[0..., (eosID + 1)...])
                }
                stepScores = MLX.concatenated(pieces, axis: -1)
            }

            let (topScores, topTokens): (MLXArray, MLXArray)
            if beamCount == 1 {
                // Greedy: a single argMax beats the full sort in topK.
                let indices = stepScores.argMax(axis: -1).asType(.int32)
                    .expandedDimensions(axis: -1)
                topTokens = indices
                topScores = takeAlong(stepScores, indices, axis: -1)
            } else {
                (topScores, topTokens) = Self.topK(stepScores, k: beamCount)
            }
            // Evaluate both in one shot so the two host reads below share a
            // single graph evaluation instead of syncing twice.
            MLX.eval(topScores, topTokens)
            let topScoreValues = topScores.asArray(Float.self)
            let topTokenValues = topTokens.asArray(Int32.self)

            struct Candidate {
                let totalScore: Float
                let beamIndex: Int
                let token: Int32
                let tokenScore: Float
            }

            var candidates: [Candidate] = []
            candidates.reserveCapacity(beamCount * beamCount)

            for beam in 0..<beamCount {
                if isFinished[beam] {
                    candidates.append(
                        Candidate(
                            totalScore: scores[beam],
                            beamIndex: beam,
                            token: Int32(eosID),
                            tokenScore: 0
                        )
                    )
                    for _ in 1..<beamCount {
                        candidates.append(
                            Candidate(
                                totalScore: -Float.greatestFiniteMagnitude,
                                beamIndex: beam,
                                token: Int32(eosID),
                                tokenScore: -Float.greatestFiniteMagnitude
                            )
                        )
                    }
                    continue
                }

                for rank in 0..<beamCount {
                    let flatIndex = beam * beamCount + rank
                    let tokenScore = topScoreValues[flatIndex]
                    candidates.append(
                        Candidate(
                            totalScore: scores[beam] + tokenScore,
                            beamIndex: beam,
                            token: topTokenValues[flatIndex],
                            tokenScore: tokenScore
                        )
                    )
                }
            }

            candidates.sort { lhs, rhs in
                lhs.totalScore > rhs.totalScore
            }
            let chosen = Array(candidates.prefix(beamCount))

            let newTokenArray = MLXArray(chosen.map(\.token)).reshaped([beamCount, 1])

            // Reorder the token history and per-layer KV caches only when the
            // beam order actually changed; beam search often keeps the same
            // order, in which case the gathers are pure overhead. Only the
            // valid prefix of each buffer is gathered and written back; the
            // remaining capacity stays untouched scratch space.
            let beamOrderChanged = chosen.enumerated().contains { $0.element.beamIndex != $0.offset }
            if beamOrderChanged {
                let beamIndices = MLXArray(chosen.map { Int32($0.beamIndex) })
                tokens = take(tokens, beamIndices, axis: 0)
                for index in caches.indices {
                    let prefix = 0..<caches[index].length
                    let reorderedKeys = take(
                        caches[index].keys[0..., 0..., prefix, 0...], beamIndices, axis: 0)
                    let reorderedValues = take(
                        caches[index].values[0..., 0..., prefix, 0...], beamIndices, axis: 0)
                    caches[index].keys[0..., 0..., prefix, 0...] = reorderedKeys
                    caches[index].values[0..., 0..., prefix, 0...] = reorderedValues
                }
            }
            tokens = MLX.concatenated([tokens, newTokenArray], axis: 1)
            stepToken = newTokenArray

            var nextScores = Array(repeating: -Float.greatestFiniteMagnitude, count: beamCount)
            var nextFinished = Array(repeating: false, count: beamCount)
            var nextConfidences = Array(repeating: [Float](), count: beamCount)
            for (index, candidate) in chosen.enumerated() {
                nextScores[index] = candidate.totalScore
                nextFinished[index] = Int(candidate.token) == eosID
                nextConfidences[index] = confidences[candidate.beamIndex]
                nextConfidences[index].append(exp(candidate.tokenScore))
            }

            scores = nextScores
            isFinished = nextFinished
            confidences = nextConfidences

            if isFinished.allSatisfy({ $0 }) {
                break
            }
        }

        let tokenValues = tokens.asArray(Int32.self)
        let seqLen = tokens.shape[1]

        var bestBeam = 0
        var bestScore = -Float.greatestFiniteMagnitude
        for beam in 0..<beamCount {
            let start = beam * seqLen
            let beamTokens = Array(tokenValues[start..<(start + seqLen)])
            let length = beamTokens.reduce(into: 0) { partialResult, token in
                if Int(token) != eosID {
                    partialResult += 1
                }
            }

            let finalScore: Float
            if lengthPenalty > 0 {
                let penalty = pow((5.0 + Float(length)) / 6.0, lengthPenalty)
                finalScore = scores[beam] / penalty
            } else {
                finalScore = scores[beam]
            }

            if finalScore > bestScore {
                bestScore = finalScore
                bestBeam = beam
            }
        }

        let start = bestBeam * seqLen
        let bestTokens = Array(tokenValues[start..<(start + seqLen)])
        let sequence = Array(bestTokens.dropFirst())
        return (sequence, confidences[bestBeam])
    }

    /// Batched beam search over N independent segments at once. Batch rows are
    /// (segment, beam) pairs in segment-major order; cross-attention K/V are
    /// projected once from the padded encoder outputs and padded frames are
    /// masked out of cross-attention. Each segment runs the exact beam logic
    /// of ``beamSearch(encoderOutput:...)``; a segment that finishes (all
    /// beams at EOS) or reaches its own decode cap stops extending while the
    /// rest of the batch continues. Decode is dispatch-bound (~350 tiny
    /// kernels per step), so batching N segments costs about the same per
    /// step as one — the win is N tokens per dispatch.
    ///
    /// - Parameters:
    ///   - encoderOutput: Padded encoder outputs, [N, Tmax, dModel].
    ///   - validMask: Boolean [N, Tmax], true at real (non-padding) frames.
    ///   - maxLens: Optional per-segment decode caps; entries <= 0 derive the
    ///     cap from the segment's valid frame count (same heuristic as the
    ///     single-segment path).
    ///   - useCompiledStep: Run each decode step as one compiled graph
    ///     instead of ~350 individually dispatched kernels. Opt-in: on Mac
    ///     the where-scatter over the full KV capacity offsets the dispatch
    ///     savings, but the trade-off may differ on device. Falls back to
    ///     the buffer path if the compiled call ever fails. Unsupported in
    ///     combination with crossKVQuantizeBits.
    ///   - crossKVQuantizeBits: Quantize cross-attention K/V to int8 (see
    ///     ``beamSearch(encoderOutput:...)``). Opt-in pending accuracy A/B.
    /// - Returns: Per-segment (sequence, confidences), SOS stripped.
    func beamSearchBatch(
        encoderOutput: MLXArray,
        validMask: MLXArray,
        beamSize: Int = 3,
        maxLens: [Int] = [],
        softmaxSmoothing: Float = 1.25,
        lengthPenalty: Float = 0.6,
        eosPenalty: Float = 1.0,
        useCompiledStep: Bool = false,
        crossKVQuantizeBits: Int? = nil,
        // 中止钩子(iOS 退后台):见 beamSearch 同名参数说明。
        shouldAbort: (@Sendable () -> Bool)? = nil
    ) -> [(sequence: [Int32], confidences: [Float])] {
        let segmentCount = encoderOutput.shape[0]
        let beamCount = max(1, beamSize)
        let batch = segmentCount * beamCount

        let validCounts = validMask.asType(.int32).sum(axis: 1).asArray(Int32.self)
        let caps: [Int] = (0..<segmentCount).map { index in
            if index < maxLens.count, maxLens[index] > 0 { return maxLens[index] }
            let t = Int(validCounts[index])
            return min(t, t * 4 / 100 * 8 + 8)
        }
        let maxDecode = caps.max() ?? 0
        guard maxDecode > 0 else {
            return [(sequence: [Int32], confidences: [Float])](
                repeating: ([], []), count: segmentCount)
        }

        // Cross-attention K/V stay one copy per segment ([S, H, Tmax, dK]):
        // beams are folded into the query sequence axis at attention time
        // (see attend's beamFold), so all beams of a segment share the same
        // KV instead of tiled copies. Cross-KV memory and per-step read
        // traffic drop by beamCount (batch4/beam3: ~1.0GB -> ~0.33GB).
        let crossKV = crossAttnKVStorage(
            encoderOutput: encoderOutput, quantizedBits: crossKVQuantizeBits)

        // Additive cross-attention mask, computed once: [S, 1, 1, Tmax];
        // broadcasts over the folded query (head x beam) dimension. fp16 to
        // match the fp16 cross-KV — SDPA requires the mask dtype to promote
        // to the attention output type. Quantized K/V pad Tmax up to the
        // group size; pad the mask to match (padded columns masked out).
        let crossMask: MLXArray? = {
            var mask = validMask
            if crossKVQuantizeBits != nil {
                let t = validMask.shape[1]
                let tPadded = ((t + 63) / 64) * 64
                if tPadded != t {
                    let pad = MLXArray.zeros(
                        [validMask.shape[0], tPadded - t], type: Bool.self)
                    mask = MLX.concatenated([mask, pad], axis: 1)
                }
            }
            let zero = MLXArray.zeros(mask.shape, dtype: .float16)
            let negInf = MLXArray.full(
                mask.shape, values: MLXArray(Float(-3e4)), dtype: .float16)
            let additive = MLX.where(mask, zero, negInf)
                .expandedDimensions(axis: 1)
                .expandedDimensions(axis: 1)
            eval(additive)
            return additive
        }()

        var stepToken = MLX.full([batch, 1], values: Int32(sosID), type: Int32.self)
        var tokens = stepToken
        var scores = [Float](repeating: -Float.greatestFiniteMagnitude, count: batch)
        for segment in 0..<segmentCount { scores[segment * beamCount] = 0 }
        var isFinished = [Bool](repeating: false, count: batch)
        var segmentDone = [Bool](repeating: false, count: segmentCount)
        var caches = makeKVBufferCache(batch: batch, capacity: maxDecode + 1)
        var confidences = [[Float]](repeating: [], count: batch)
        let smoothingArray = MLXArray(softmaxSmoothing)
        let eosPenaltyArray = MLXArray(eosPenalty)

        // Compiled decode step: the whole step runs as one graph (see
        // beamSearch for the full rationale). The cross mask is a graph
        // constant; beams are folded into the query sequence axis inside
        // the graph via crossBeamFold. Falls back to the buffer path if
        // the compiled call ever fails.
        let capacity = maxDecode + 1
        let compiledStep = (useCompiledStep && crossKVQuantizeBits == nil)
            ? makeCompiledDecodeStep(crossMask: crossMask, crossBeamFold: beamCount)
            : nil
        let crossKVDense = compiledStep != nil
            ? crossAttnKV(encoderOutput: encoderOutput)
            : nil
        var compiledStepActive = compiledStep != nil
        var writeMaskAll: MLXArray?
        var attnMaskAll: MLXArray?
        if compiledStepActive {
            let positions = MLXArray((0..<capacity).map(Int32.init))
            let row = positions.expandedDimensions(axis: 1)
            let col = positions.expandedDimensions(axis: 0)
            writeMaskAll = (row .== col)
            attnMaskAll = (row .>= col)
            eval(writeMaskAll!, attnMaskAll!)
        }

        struct Candidate {
            let totalScore: Float
            let beamIndex: Int
            let token: Int32
            let tokenScore: Float
        }

        for step in 0..<maxDecode {
            // 退后台中止:必须在任何 GPU 提交(decodeOneStep*/eval)之前停下。
            if let shouldAbort, shouldAbort() { break }
            let logits: MLXArray
            if compiledStepActive, let compiledStep, let writeMaskAll, let attnMaskAll,
                let crossKVDense {
                let peRow = positionalEncoding(length: 1, offset: step)
                let writeMask = writeMaskAll[step].reshaped([1, 1, capacity, 1])
                let attnMask = attnMaskAll[step].reshaped([1, 1, capacity])
                if let compiledLogits = decodeOneStepCompiled(
                    stepToken,
                    crossKV: crossKVDense,
                    cache: &caches,
                    peRow: peRow,
                    writeMask: writeMask,
                    attnMask: attnMask,
                    compiledStep: compiledStep
                ) {
                    logits = compiledLogits
                } else {
                    // Compiled call failed; use the buffer path from here on.
                    compiledStepActive = false
                    logits = decodeOneStepBuffered(
                        stepToken,
                        crossKV: crossKV,
                        cache: &caches,
                        offset: step,
                        crossMask: crossMask,
                        crossBeamFold: beamCount
                    )
                }
            } else {
                logits = decodeOneStepBuffered(
                    stepToken,
                    crossKV: crossKV,
                    cache: &caches,
                    offset: step,
                    crossMask: crossMask,
                    crossBeamFold: beamCount
                )
            }

            var stepScores = logSoftmax(logits / smoothingArray, axis: -1)
            if eosPenalty != 1.0 {
                let scaledEOS = stepScores[0..., eosID..<(eosID + 1)] * eosPenaltyArray
                var pieces: [MLXArray] = []
                if eosID > 0 {
                    pieces.append(stepScores[0..., 0..<eosID])
                }
                pieces.append(scaledEOS)
                if eosID + 1 < stepScores.shape[1] {
                    pieces.append(stepScores[0..., (eosID + 1)...])
                }
                stepScores = MLX.concatenated(pieces, axis: -1)
            }

            let (topScores, topTokens): (MLXArray, MLXArray)
            if beamCount == 1 {
                let indices = stepScores.argMax(axis: -1).asType(.int32)
                    .expandedDimensions(axis: -1)
                topTokens = indices
                topScores = takeAlong(stepScores, indices, axis: -1)
            } else {
                (topScores, topTokens) = Self.topK(stepScores, k: beamCount)
            }
            MLX.eval(topScores, topTokens)
            let topScoreValues = topScores.asArray(Float.self)
            let topTokenValues = topTokens.asArray(Int32.self)

            var chosenTokens = [Int32](repeating: Int32(eosID), count: batch)
            var chosenBeams = [Int](repeating: 0, count: batch)
            var chosenScores = [Float](repeating: -Float.greatestFiniteMagnitude, count: batch)
            var chosenTokenScores = [Float](repeating: 0, count: batch)
            var beamOrderChanged = false

            for segment in 0..<segmentCount {
                let rowBase = segment * beamCount
                if segmentDone[segment] {
                    // Capped or finished: freeze scores, keep appending EOS.
                    for beam in 0..<beamCount {
                        chosenBeams[rowBase + beam] = beam
                        chosenScores[rowBase + beam] = scores[rowBase + beam]
                    }
                    continue
                }

                var candidates: [Candidate] = []
                candidates.reserveCapacity(beamCount * beamCount)
                for beam in 0..<beamCount {
                    let row = rowBase + beam
                    if isFinished[row] {
                        candidates.append(
                            Candidate(
                                totalScore: scores[row], beamIndex: beam,
                                token: Int32(eosID), tokenScore: 0))
                        for _ in 1..<beamCount {
                            candidates.append(
                                Candidate(
                                    totalScore: -Float.greatestFiniteMagnitude,
                                    beamIndex: beam, token: Int32(eosID),
                                    tokenScore: -Float.greatestFiniteMagnitude))
                        }
                        continue
                    }
                    for rank in 0..<beamCount {
                        let flatIndex = row * beamCount + rank
                        let tokenScore = topScoreValues[flatIndex]
                        candidates.append(
                            Candidate(
                                totalScore: scores[row] + tokenScore,
                                beamIndex: beam,
                                token: topTokenValues[flatIndex],
                                tokenScore: tokenScore))
                    }
                }

                candidates.sort { $0.totalScore > $1.totalScore }
                for (rank, candidate) in candidates.prefix(beamCount).enumerated() {
                    let row = rowBase + rank
                    chosenTokens[row] = candidate.token
                    chosenBeams[row] = candidate.beamIndex
                    chosenScores[row] = candidate.totalScore
                    chosenTokenScores[row] = candidate.tokenScore
                    if candidate.beamIndex != rank { beamOrderChanged = true }
                }
            }

            let newTokenArray = MLXArray(chosenTokens).reshaped([batch, 1])

            // Reorder token history and KV caches only when some segment's
            // beam order changed (see beamSearch for why the gather is gated).
            if beamOrderChanged {
                var flatIndices = [Int32]()
                flatIndices.reserveCapacity(batch)
                for segment in 0..<segmentCount {
                    let rowBase = segment * beamCount
                    for beam in 0..<beamCount {
                        flatIndices.append(Int32(rowBase + chosenBeams[rowBase + beam]))
                    }
                }
                let beamIndices = MLXArray(flatIndices)
                tokens = take(tokens, beamIndices, axis: 0)
                for index in caches.indices {
                    let prefix = 0..<caches[index].length
                    let reorderedKeys = take(
                        caches[index].keys[0..., 0..., prefix, 0...], beamIndices, axis: 0)
                    let reorderedValues = take(
                        caches[index].values[0..., 0..., prefix, 0...], beamIndices, axis: 0)
                    caches[index].keys[0..., 0..., prefix, 0...] = reorderedKeys
                    caches[index].values[0..., 0..., prefix, 0...] = reorderedValues
                }
            }
            tokens = MLX.concatenated([tokens, newTokenArray], axis: 1)
            stepToken = newTokenArray

            var nextFinished = [Bool](repeating: false, count: batch)
            var nextConfidences = [[Float]](repeating: [], count: batch)
            var allDone = true
            for segment in 0..<segmentCount {
                let rowBase = segment * beamCount
                var segmentFinished = true
                for beam in 0..<beamCount {
                    let row = rowBase + beam
                    scores[row] = chosenScores[row]
                    if segmentDone[segment] {
                        nextFinished[row] = true
                        nextConfidences[row] = confidences[row]
                    } else {
                        nextFinished[row] = Int(chosenTokens[row]) == eosID
                        nextConfidences[row] = confidences[rowBase + chosenBeams[row]]
                        nextConfidences[row].append(exp(chosenTokenScores[row]))
                    }
                    if !nextFinished[row] { segmentFinished = false }
                }
                if !segmentDone[segment] {
                    segmentDone[segment] = segmentFinished || (step + 1) >= caps[segment]
                }
                if !segmentDone[segment] { allDone = false }
            }
            isFinished = nextFinished
            confidences = nextConfidences

            if allDone { break }
        }

        let tokenValues = tokens.asArray(Int32.self)
        let seqLen = tokens.shape[1]

        var results: [(sequence: [Int32], confidences: [Float])] = []
        results.reserveCapacity(segmentCount)
        for segment in 0..<segmentCount {
            let rowBase = segment * beamCount
            var bestBeam = 0
            var bestScore = -Float.greatestFiniteMagnitude
            for beam in 0..<beamCount {
                let row = rowBase + beam
                let rowStart = row * seqLen
                let beamTokens = tokenValues[rowStart..<(rowStart + seqLen)]
                let length = beamTokens.reduce(into: 0) { count, token in
                    if Int(token) != eosID { count += 1 }
                }
                let finalScore: Float
                if lengthPenalty > 0 {
                    let penalty = pow((5.0 + Float(length)) / 6.0, lengthPenalty)
                    finalScore = scores[row] / penalty
                } else {
                    finalScore = scores[row]
                }
                if finalScore > bestScore {
                    bestScore = finalScore
                    bestBeam = beam
                }
            }
            let rowStart = (rowBase + bestBeam) * seqLen
            let bestTokens = tokenValues[rowStart..<(rowStart + seqLen)]
            results.append((Array(bestTokens.dropFirst()), confidences[rowBase + bestBeam]))
        }
        return results
    }
}

private struct FireRedASR2CMVN: Decodable {
    let means: [Float]
    let istd: [Float]
}

/// Boxes the per-instance CMVN statistics so MLX's parameter reflection does
/// not pick them up as expected `MLXArray` parameters of `FireRedASR2Model`.
/// Without this indirection, `Module.update(parameters:verify: .all)` rejects
/// the load with `keyNotFound(path: ["cmvnMeans"|"cmvnIstd"], ...)` because the
/// safetensors checkpoint doesn't carry weights at those paths — they're
/// computed at runtime from `cmvn.json` via `loadAssets(from:)`.
private final class FireRedASR2CMVNStats {
    var means: MLXArray?
    var istd: MLXArray?
}

/// Wall-clock breakdown of the most recent `generateBatch` call. Always
/// recorded (a handful of `CFAbsoluteTimeGetCurrent` calls per batch,
/// negligible), so callers without access to stderr — e.g. an iOS app —
/// can log where batch time goes.
public struct FireRedASR2BatchTiming: Sendable {
    public let segmentCount: Int
    public let fbank: Double
    public let pad: Double
    public let encoder: Double
    public let decode: Double
}

public final class FireRedASR2Model: Module, STTGenerationModel {
    public let config: FireRedASR2Config

    /// Timing breakdown of the most recent `generateBatch` call.
    public private(set) var lastBatchTiming: FireRedASR2BatchTiming?

    @ModuleInfo(key: "encoder") public var encoder: FireRedASR2Encoder
    @ModuleInfo(key: "decoder") var decoder: FireRedASR2TransformerDecoder

    var tokenizer: FireRedASR2Tokenizer?
    private let cmvnStats = FireRedASR2CMVNStats()

    public var cmvnMeans: MLXArray? {
        get { cmvnStats.means }
        set { cmvnStats.means = newValue }
    }

    public var cmvnIstd: MLXArray? {
        get { cmvnStats.istd }
        set { cmvnStats.istd = newValue }
    }

    public var vocabulary: [String] {
        tokenizer?.vocabulary ?? []
    }

    public var defaultGenerationParameters: STTGenerateParameters {
        STTGenerateParameters(
            maxTokens: 0,
            temperature: 0.0,
            topP: 0.95,
            topK: 0,
            verbose: false,
            language: "English"
        )
    }

    public init(_ config: FireRedASR2Config) {
        self.config = config
        self._encoder.wrappedValue = FireRedASR2Encoder(config: config)
        self._decoder.wrappedValue = FireRedASR2TransformerDecoder(config: config)
    }

    public func encode(_ features: MLXArray) -> MLXArray {
        encoder(features)
    }

    public func callAsFunction(_ features: MLXArray, tokens: MLXArray) -> MLXArray {
        let encoderOutput = encode(features)
        return decoder(tokens, encoderOutput: encoderOutput)
    }

    /// Precompute per-layer cross-attention K/V ([B, nHead, T, dK]) for
    /// incremental decoding with ``decodeOneStep(_:crossKV:cache:offset:)``.
    public func crossAttnKV(encoderOutput: MLXArray) -> [(keys: MLXArray, values: MLXArray)] {
        decoder.crossAttnKV(encoderOutput: encoderOutput)
    }

    /// Incremental decode step. `token` holds only the newest token ([B, 1])
    /// at absolute position `offset`; `cache` carries per-layer self-attention
    /// K/V from previous steps.
    public func decodeOneStep(
        _ token: MLXArray,
        crossKV: [(keys: MLXArray, values: MLXArray)],
        cache: [FireRedASR2DecoderKVCache?] = [],
        offset: Int = 0
    ) -> (MLXArray, [FireRedASR2DecoderKVCache?]) {
        let preparedCache = cache.count == decoder.nLayers
            ? cache
            : Array(repeating: Optional<FireRedASR2DecoderKVCache>.none, count: decoder.nLayers)
        return decoder.decodeOneStep(token, crossKV: crossKV, cache: preparedCache, offset: offset)
    }

    public func generate(
        audio: MLXArray,
        generationParameters: STTGenerateParameters
    ) -> STTOutput {
        generate(
            audio: audio,
            beamSize: 3,
            softmaxSmoothing: 1.25,
            lengthPenalty: 0.6,
            eosPenalty: 1.0,
            maxLen: max(generationParameters.maxTokens, 0),
            language: generationParameters.language
        )
    }

    public func generate(
        audio: MLXArray,
        beamSize: Int = 3,
        softmaxSmoothing: Float = 1.25,
        lengthPenalty: Float = 0.6,
        eosPenalty: Float = 1.0,
        maxLen: Int = 0,
        language: String? = nil,
        crossKVQuantizeBits: Int? = nil,
        // 中止钩子(iOS 退后台):encoder 之后/每个解码步循环顶部检查,命中立即停,
        // 不再提交 GPU 工作;返回部分结果,调用方必须丢弃并视本次识别为已取消。
        shouldAbort: (@Sendable () -> Bool)? = nil
    ) -> STTOutput {
        let startTime = CFAbsoluteTimeGetCurrent()
        let timingEnabled = ProcessInfo.processInfo.environment["FIRERED_TIMING"] == "1"

        var features = FireRedASR2Audio.extractFbank(audio)
        if let cmvnMeans, let cmvnIstd {
            features = FireRedASR2Audio.applyCMVN(features, means: cmvnMeans, istd: cmvnIstd)
        }
        let fbankTime = CFAbsoluteTimeGetCurrent()

        let batchedFeatures = features.expandedDimensions(axis: 0)
        let encoderBuildTime = CFAbsoluteTimeGetCurrent()
        let encoderOutput = encoder(batchedFeatures)
        let encoderGraphTime = CFAbsoluteTimeGetCurrent()
        eval(encoderOutput)
        let encoderTime = CFAbsoluteTimeGetCurrent()

        // encoder 输出已就位、解码开始前:若已退后台,在此停下,不进解码循环。
        if let shouldAbort, shouldAbort() {
            return STTOutput(text: "", language: language,
                             totalTime: CFAbsoluteTimeGetCurrent() - startTime)
        }

        let (sequence, confidenceScores) = decoder.beamSearch(
            encoderOutput: encoderOutput,
            beamSize: beamSize,
            maxLen: maxLen,
            softmaxSmoothing: softmaxSmoothing,
            lengthPenalty: lengthPenalty,
            eosPenalty: eosPenalty,
            shouldAbort: shouldAbort,
            crossKVQuantizeBits: crossKVQuantizeBits
        )
        if timingEnabled {
            let decodeTime = CFAbsoluteTimeGetCurrent()
            let line = String(
                format: "TIMING fbank=%.3f encoder=%.3f enc_build=%.3f enc_eval=%.3f decode=%.3f",
                fbankTime - startTime, encoderTime - fbankTime,
                encoderGraphTime - encoderBuildTime, encoderTime - encoderGraphTime,
                decodeTime - encoderTime)
            FileHandle.standardError.write((line + "\n").data(using: .utf8)!)
        }

        let trimmedSequence: [Int32]
        if let eosIndex = sequence.firstIndex(where: { Int($0) == config.eosID }) {
            trimmedSequence = Array(sequence[..<eosIndex])
        } else {
            trimmedSequence = sequence
        }

        let text = tokenizer?.decode(tokenIds: trimmedSequence.map(Int.init)) ?? ""
        let confidence: Float
        if trimmedSequence.isEmpty {
            confidence = 0
        } else {
            let count = min(trimmedSequence.count, confidenceScores.count)
            confidence = confidenceScores.prefix(count).reduce(0, +) / Float(max(count, 1))
        }

        let roundedConfidence = (confidence * 1000).rounded() / 1000

        return STTOutput(
            text: text,
            segments: text.isEmpty ? nil : [[
                "text": text,
                "confidence": Double(roundedConfidence)
            ]],
            language: language,
            generationTokens: trimmedSequence.count,
            totalTokens: trimmedSequence.count,
            totalTime: CFAbsoluteTimeGetCurrent() - startTime
        )
    }

    /// Batched variant of ``generate(audio:beamSize:...)``: encodes each
    /// segment separately (the conformer encoder has no padding mask), then
    /// decodes all segments in one batched beam search — padded encoder
    /// frames are masked out of cross-attention. Autoregressive decoding is
    /// dispatch-bound, so one batched step costs about the same as a
    /// single-segment step; batching N segments multiplies throughput by up
    /// to N at the price of ~N x the per-segment KV memory (~330 MB per
    /// 20-second segment at beam 3).
    ///
    /// Results are positionally aligned with the input segments.
    public func generateBatch(
        audio segments: [MLXArray],
        beamSize: Int = 3,
        softmaxSmoothing: Float = 1.25,
        lengthPenalty: Float = 0.6,
        eosPenalty: Float = 1.0,
        maxLen: Int = 0,
        language: String? = nil,
        useCompiledStep: Bool = false,
        crossKVQuantizeBits: Int? = nil,
        // 中止钩子(iOS 退后台):逐段 encode 循环与每个解码步循环顶部检查,命中立即停,
        // 不再提交 GPU 工作;返回部分结果,调用方必须丢弃并视本次识别为已取消。
        shouldAbort: (@Sendable () -> Bool)? = nil
    ) -> [STTOutput] {
        let startTime = CFAbsoluteTimeGetCurrent()
        let timingEnabled = ProcessInfo.processInfo.environment["FIRERED_TIMING"] == "1"
        guard !segments.isEmpty else { return [] }
        if segments.count == 1 {
            return [generate(
                audio: segments[0], beamSize: beamSize,
                softmaxSmoothing: softmaxSmoothing, lengthPenalty: lengthPenalty,
                eosPenalty: eosPenalty, maxLen: maxLen, language: language,
                crossKVQuantizeBits: crossKVQuantizeBits, shouldAbort: shouldAbort)]
        }

        // Per-segment encode (unpadded, so no encoder mask needed).
        var fbankSecs = 0.0
        var encoderSecs = 0.0
        var encoderOutputs: [MLXArray] = []
        encoderOutputs.reserveCapacity(segments.count)
        for segment in segments {
            // 退后台中止:必须在下一段 encoder(GPU 工作)开始之前停下。
            if let shouldAbort, shouldAbort() { break }
            let t0 = CFAbsoluteTimeGetCurrent()
            var features = FireRedASR2Audio.extractFbank(segment)
            if let cmvnMeans, let cmvnIstd {
                features = FireRedASR2Audio.applyCMVN(features, means: cmvnMeans, istd: cmvnIstd)
            }
            let t1 = CFAbsoluteTimeGetCurrent()
            let output = encoder(features.expandedDimensions(axis: 0))
            eval(output)
            let t2 = CFAbsoluteTimeGetCurrent()
            fbankSecs += t1 - t0
            encoderSecs += t2 - t1
            encoderOutputs.append(output)
        }

        // encode 阶段被退后台中止:本批识别作废,返回空结果(调用方约定丢弃)。
        if encoderOutputs.count < segments.count {
            return segments.map { _ in STTOutput(text: "", totalTime: CFAbsoluteTimeGetCurrent() - startTime) }
        }
        // 解码开始前最后一道闸:pad/beam search 会产生大量 GPU 提交,后台必须停。
        if let shouldAbort, shouldAbort() {
            return segments.map { _ in STTOutput(text: "", totalTime: CFAbsoluteTimeGetCurrent() - startTime) }
        }

        // Pad to a common frame count and build the cross-attention mask.
        let padStart = CFAbsoluteTimeGetCurrent()
        let dModel = encoderOutputs[0].shape[2]
        let maxFrames = encoderOutputs.map { $0.shape[1] }.max() ?? 0
        var padded = MLXArray.zeros([segments.count, maxFrames, dModel], type: Float.self)
        var validMask = MLXArray.zeros([segments.count, maxFrames], type: Bool.self)
        for (index, output) in encoderOutputs.enumerated() {
            let frames = output.shape[1]
            padded[index, 0..<frames, 0...] = output[0]
            validMask[index, 0..<frames] = MLXArray(true)
        }
        eval(padded, validMask)
        let padSecs = CFAbsoluteTimeGetCurrent() - padStart

        let decodeStart = CFAbsoluteTimeGetCurrent()
        let results = decoder.beamSearchBatch(
            encoderOutput: padded,
            validMask: validMask,
            beamSize: beamSize,
            maxLens: segments.map { _ in maxLen },
            softmaxSmoothing: softmaxSmoothing,
            lengthPenalty: lengthPenalty,
            eosPenalty: eosPenalty,
            useCompiledStep: useCompiledStep,
            crossKVQuantizeBits: crossKVQuantizeBits,
            shouldAbort: shouldAbort
        )
        let decodeSecs = CFAbsoluteTimeGetCurrent() - decodeStart
        lastBatchTiming = FireRedASR2BatchTiming(
            segmentCount: segments.count,
            fbank: fbankSecs, pad: padSecs, encoder: encoderSecs, decode: decodeSecs)
        if timingEnabled {
            let line = String(
                format: "TIMING-BATCH n=%d fbank=%.3f encoder=%.3f pad=%.3f decode=%.3f",
                segments.count, fbankSecs, encoderSecs, padSecs, decodeSecs)
            FileHandle.standardError.write((line + "\n").data(using: .utf8)!)
        }

        return results.map { sequence, confidenceScores in
            let trimmedSequence: [Int32]
            if let eosIndex = sequence.firstIndex(where: { Int($0) == config.eosID }) {
                trimmedSequence = Array(sequence[..<eosIndex])
            } else {
                trimmedSequence = sequence
            }
            let text = tokenizer?.decode(tokenIds: trimmedSequence.map(Int.init)) ?? ""
            let confidence: Float
            if trimmedSequence.isEmpty {
                confidence = 0
            } else {
                let count = min(trimmedSequence.count, confidenceScores.count)
                confidence = confidenceScores.prefix(count).reduce(0, +) / Float(max(count, 1))
            }
            let roundedConfidence = (confidence * 1000).rounded() / 1000
            return STTOutput(
                text: text,
                segments: text.isEmpty ? nil : [[
                    "text": text,
                    "confidence": Double(roundedConfidence)
                ]],
                language: language,
                generationTokens: trimmedSequence.count,
                totalTokens: trimmedSequence.count,
                totalTime: CFAbsoluteTimeGetCurrent() - startTime
            )
        }
    }

    /// Warms up the inference paths (encoder + incremental decoder) so the
    /// first real transcription does not pay one-time Metal pipeline (PSO)
    /// compilation and first-eval costs. Runs `rounds` dummy generations on
    /// a short synthetic input and discards the results.
    ///
    /// Empirically the first ~2 calls in a fresh process carry ~0.5s
    /// (encoder) and ~3.7s (decoder) of warm-up overhead; steady state is
    /// reached after ~2 calls regardless of input shape. Call this right
    /// after loading the model (e.g. at server startup) to move that cost
    /// off the first user request. Pass the same `beamSize` you plan to
    /// transcribe with — greedy (1) and beam (>1) use different kernels.
    public func warmUp(rounds: Int = 2, beamSize: Int = 3, crossKVQuantizeBits: Int? = nil) {
        // 1.5s of low-amplitude noise at 16kHz. Silence decodes to ~0 tokens
        // and leaves the decode-loop kernels half cold; noise drives a
        // realistic number of decode steps, warming the loop properly.
        var dummy = MLXRandom.normal([16000 * 3 / 2]) * MLXArray(Float(0.01))
        eval(dummy)
        for _ in 0..<max(rounds, 1) {
            _ = generate(audio: dummy, beamSize: beamSize, crossKVQuantizeBits: crossKVQuantizeBits)
        }
    }

    /// Warms the batched-decode path (`generateBatch`): the padded-encoder
    /// projection, cross-attention mask, and N-row decode kernels use shapes
    /// the serial warmUp never touches, and their one-time Metal pipeline
    /// (PSO) compilation is expensive (~30 s on Mac for a cold 10-segment
    /// batch). GEMM kernel selection depends on the row count's alignment
    /// class, so pass the same `segmentCount` you plan to batch with.
    public func warmUpBatch(beamSize: Int = 3, segmentCount: Int = 4, useCompiledStep: Bool = false, crossKVQuantizeBits: Int? = nil) {
        var dummies: [MLXArray] = []
        for index in 0..<max(segmentCount, 2) {
            // Varying lengths exercise both the padding mask and the
            // equal-length paths.
            let samples = 16000 * (3 + index) / 4
            dummies.append(MLXRandom.normal([samples]) * MLXArray(Float(0.01)))
        }
        eval(dummies)
        _ = generateBatch(
            audio: dummies, beamSize: beamSize, useCompiledStep: useCompiledStep,
            crossKVQuantizeBits: crossKVQuantizeBits)
    }

    public func generateStream(
        audio: MLXArray,
        generationParameters: STTGenerateParameters
    ) -> AsyncThrowingStream<STTGeneration, Error> {
        AsyncThrowingStream { continuation in
            let output = generate(audio: audio, generationParameters: generationParameters)
            continuation.yield(.result(output))
            continuation.finish()
        }
    }

    private func loadAssets(from modelDirectory: URL) throws {
        let cmvnURL = modelDirectory.appendingPathComponent("cmvn.json")
        if FileManager.default.fileExists(atPath: cmvnURL.path) {
            let data = try Data(contentsOf: cmvnURL)
            let cmvn = try JSONDecoder().decode(FireRedASR2CMVN.self, from: data)
            cmvnMeans = MLXArray(cmvn.means)
            cmvnIstd = MLXArray(cmvn.istd)
        }

        let dictURL = modelDirectory.appendingPathComponent("dict.txt")
        if FileManager.default.fileExists(atPath: dictURL.path) {
            tokenizer = try FireRedASR2Tokenizer(modelDirectory: modelDirectory)
        }
    }

    static func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count + 1)

        for (key, value) in weights {
            var newKey = key
            var newValue = value

            newKey = newKey.replacingOccurrences(
                of: "encoder.input_preprocessor.conv.0.",
                with: "encoder.input_preprocessor.conv1."
            )
            newKey = newKey.replacingOccurrences(
                of: "encoder.input_preprocessor.conv.2.",
                with: "encoder.input_preprocessor.conv2."
            )
            newKey = newKey.replacingOccurrences(
                of: #"\.net\.(\d+)\."#,
                with: ".net_$1.",
                options: .regularExpression
            )

            if (
                newKey.contains("pointwise_conv1.weight")
                    || newKey.contains("pointwise_conv2.weight")
            ) && newValue.ndim == 3 {
                // Pointwise convs are Linear now; community weights store the
                // PyTorch Conv1d layout [O, I, 1] -> reshape to [O, I].
                newValue = newValue.reshaped(newValue.shape[0], newValue.shape[1])
            } else if newKey.contains("depthwise_conv.weight"), newValue.ndim == 3,
                newValue.shape[1] == 1
            {
                // PyTorch depthwise layout [O, 1, K] -> MLX [O, K, 1].
                // Already-converted (re-exported) weights have K in shape[1]
                // and pass through untouched, keeping sanitize idempotent.
                newValue = newValue.transposed(0, 2, 1)
            } else if newKey.contains("input_preprocessor.conv"), newKey.contains("weight"),
                newValue.ndim == 4, newValue.shape[3] == 3
            {
                // PyTorch Conv2d layout [O, I, H, W] -> MLX [O, H, W, I].
                // shape[3] == 3 means the last axis is still the 3x3 kernel;
                // re-exported weights already have in-channels last and skip.
                newValue = newValue.transposed(0, 2, 3, 1)
            }

            sanitized[newKey] = newValue
        }

        if sanitized["decoder.tgt_word_prj.weight"] == nil,
           let tied = sanitized["decoder.tgt_word_emb.weight"]
        {
            sanitized["decoder.tgt_word_prj.weight"] = tied
        }

        return fuseDecoderQKV(weights: sanitized)
    }

    /// Fuse decoder self-attention Q/K/V projections into a single `w_qkv`
    /// weight so each incremental decode step runs one projection matmul per
    /// layer instead of three. Handles both dense and int4-packed
    /// checkpoints: per-row-group quantization concatenates exactly along
    /// the output dim (packed weights, scales and quant biases alike).
    /// `w_ks` carries no linear bias, so the fused bias inserts zeros for
    /// the K block. Idempotent: fused checkpoints have no `w_qs` keys left.
    static func fuseDecoderQKV(weights: [String: MLXArray]) -> [String: MLXArray] {
        var out = weights
        for key in weights.keys where key.hasSuffix("self_attn.w_qs.weight") {
            let base = String(key.dropLast("w_qs.weight".count))
            guard let qWeight = weights[base + "w_qs.weight"],
                let kWeight = weights[base + "w_ks.weight"],
                let vWeight = weights[base + "w_vs.weight"]
            else { continue }

            out[base + "w_qkv.weight"] = MLX.concatenated([qWeight, kWeight, vWeight], axis: 0)

            if let qBias = weights[base + "w_qs.bias"],
                let vBias = weights[base + "w_vs.bias"]
            {
                let zeroBias = MLXArray.zeros([qBias.shape[0]], dtype: qBias.dtype)
                out[base + "w_qkv.bias"] = MLX.concatenated([qBias, zeroBias, vBias], axis: 0)
            }
            if let qScales = weights[base + "w_qs.scales"],
                let kScales = weights[base + "w_ks.scales"],
                let vScales = weights[base + "w_vs.scales"],
                let qBiases = weights[base + "w_qs.biases"],
                let kBiases = weights[base + "w_ks.biases"],
                let vBiases = weights[base + "w_vs.biases"]
            {
                out[base + "w_qkv.scales"] = MLX.concatenated([qScales, kScales, vScales], axis: 0)
                out[base + "w_qkv.biases"] = MLX.concatenated([qBiases, kBiases, vBiases], axis: 0)
            }

            for proj in ["w_qs", "w_ks", "w_vs"] {
                for suffix in ["weight", "bias", "scales", "biases"] {
                    out[base + proj + "." + suffix] = nil
                }
            }
        }
        return out
    }

    public static func fromDirectory(_ modelDirectory: URL) throws -> FireRedASR2Model {
        let configURL = modelDirectory.appendingPathComponent("config.json")
        let configData = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(FireRedASR2Config.self, from: configData)
        let quantConfig = try JSONDecoder().decode(FireRedASR2QuantizationConfig.self, from: configData)

        let model = FireRedASR2Model(config)
        try model.loadAssets(from: modelDirectory)

        let files = try FileManager.default.contentsOfDirectory(
            at: modelDirectory,
            includingPropertiesForKeys: nil
        )
        let safetensors = files
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        var weights: [String: MLXArray] = [:]
        for file in safetensors {
            let shard = try MLX.loadArrays(url: file)
            weights.merge(shard) { _, new in new }
        }

        let sanitized = sanitize(weights: weights)

        // Instantiate QuantizedLinear only for layers whose checkpoint carries
        // quantized weights (`<path>.scales`), leaving everything else untouched.
        // The fused `self_attn.w_qkv` must resolve its constituents' settings
        // BEFORE the generic lookup — the config carries an 8-bit default that
        // would otherwise win over the constituents' 4-bit entries.
        if let perLayerQuant = quantConfig.perLayerQuantization {
            quantize(model: model) { path, _ in
                guard sanitized["\(path).scales"] != nil else { return nil }
                if path.hasSuffix("self_attn.w_qkv") {
                    let qsPath = path.replacingOccurrences(of: "w_qkv", with: "w_qs")
                    return perLayerQuant.quantization(layer: qsPath)?.asTuple
                }
                return perLayerQuant.quantization(layer: path)?.asTuple
            }
        }

        try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .all)
        eval(model)
        return model
    }

    public static func fromPretrained(
        _ modelPath: String,
        cache: HubCache = .default
    ) async throws -> FireRedASR2Model {
        guard let repoID = Repo.ID(rawValue: modelPath) else {
            throw NSError(
                domain: "FireRedASR2Model",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Invalid repository ID: \(modelPath)"]
            )
        }

        let modelDirectory = try await ModelUtils.resolveOrDownloadModel(
            repoID: repoID,
            requiredExtension: "safetensors",
            cache: cache
        )
        return try fromDirectory(modelDirectory)
    }
}

private struct FireRedASR2QuantizationConfig: Decodable {
    let perLayerQuantization: BaseConfiguration.PerLayerQuantization?

    init(from decoder: Decoder) throws {
        // FireRedASR2 configs carry a `model_type`, so BaseConfiguration decodes
        // directly and understands both the flat form
        // ("quantization": {"group_size": N, "bits": N}) and interleaved
        // per-layer overrides ("quantization": {..., "decoder.": {...}}).
        if let base = try? BaseConfiguration(from: decoder) {
            self.perLayerQuantization = base.perLayerQuantization
            return
        }

        // Fall back to reading a flat 'quantization' object directly.
        struct FlatQuantization: Decodable {
            let groupSize: Int
            let bits: Int
            enum CodingKeys: String, CodingKey {
                case groupSize = "group_size"
                case bits
            }
        }
        enum Keys: String, CodingKey { case quantization }
        let container = try decoder.container(keyedBy: Keys.self)
        if let q = try? container.decode(FlatQuantization.self, forKey: .quantization) {
            self.perLayerQuantization = BaseConfiguration.PerLayerQuantization(
                quantization: BaseConfiguration.Quantization(groupSize: q.groupSize, bits: q.bits),
                perLayerQuantization: [:]
            )
        } else {
            self.perLayerQuantization = nil
        }
    }
}

private extension Array {
    subscript(safe index: Int) -> Element? {
        guard indices.contains(index) else { return nil }
        return self[index]
    }
}
