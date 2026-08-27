import Foundation
@preconcurrency import MLX
import MLXFast
import MLXNN

/// Sinusoidal PE matching the FunASR ONNX-export variant
/// (SinusoidalPositionEncoder.encode, used by sherpa-onnx ct-transformer
/// punc models): 1-based positions, timescale increment
/// log(10000) / (d/2 - 1), half-half concat layout
/// pe = [sin(t * inv), cos(t * inv)], output = x * sqrt(d) + pe.
/// NOTE: differs from FunASR's standard interleaved/0-based variant;
/// verified numerically against src/onnx/model.onnx
/// (`/encoder/embed/Add_1_output_0`, maxdiff ~2e-6).
final class PuncSinusoidalPositionEncoder {
    let dModel: Int
    let xscale: Float

    init(dModel: Int) {
        self.dModel = dModel
        self.xscale = Float(dModel).squareRoot()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let t = x.shape[1]
        let position = MLX.arange(1, t + 1, dtype: .float32).expandedDimensions(axis: 1)
        let logTimescaleIncrement = log(10000.0) / (Float(dModel) / 2 - 1)
        let invTimescales = MLX.exp(
            MLX.arange(0, dModel / 2, dtype: .float32)
                * MLXArray(-logTimescaleIncrement))
        let angles = position * invTimescales.expandedDimensions(axis: 0)  // [t, d/2]
        // half-half concat: pe = [sin(angles), cos(angles)]
        let pe = MLX.concatenated([MLX.sin(angles), MLX.cos(angles)], axis: 1)
        return x * MLXArray(xscale) + pe.expandedDimensions(axis: 0).asType(x.dtype)
    }
}

final class PuncPositionwiseFeedForward: Module {
    @ModuleInfo(key: "w_1") var w1: Linear
    @ModuleInfo(key: "w_2") var w2: Linear

    init(idim: Int, hiddenUnits: Int) {
        self._w1.wrappedValue = Linear(idim, hiddenUnits)
        self._w2.wrappedValue = Linear(hiddenUnits, idim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        w2(relu(w1(x)))
    }
}

/// SANM self-attention: MHSA + FSMN memory block. Ported from
/// Sources/MLXAudioSTT/Models/SenseVoice/SenseVoiceModel.swift
/// (SenseVoiceMultiHeadedAttentionSANM), itself aligned with FunASR.
final class PuncMultiHeadedAttentionSANM: Module {
    let dK: Int
    let heads: Int
    let nFeat: Int
    let leftPadding: Int
    let rightPadding: Int

    @ModuleInfo(key: "linear_out") var linearOut: Linear
    @ModuleInfo(key: "linear_q_k_v") var linearQKV: Linear
    @ModuleInfo(key: "fsmn_block") var fsmnBlock: Conv1d

    init(nHead: Int, inFeat: Int, nFeat: Int, kernelSize: Int = 11, sanmShift: Int = 0) {
        self.dK = nFeat / nHead
        self.heads = nHead
        self.nFeat = nFeat

        self._linearOut.wrappedValue = Linear(nFeat, nFeat)
        self._linearQKV.wrappedValue = Linear(inFeat, nFeat * 3)
        self._fsmnBlock.wrappedValue = Conv1d(
            inputChannels: nFeat,
            outputChannels: nFeat,
            kernelSize: kernelSize,
            stride: 1,
            padding: 0,
            groups: nFeat,
            bias: false
        )

        var leftPadding = (kernelSize - 1) / 2
        if sanmShift > 0 {
            leftPadding += sanmShift
        }
        self.leftPadding = leftPadding
        self.rightPadding = kernelSize - 1 - leftPadding
    }

    private func forwardFSMN(_ inputs: MLXArray) -> MLXArray {
        let padded = MLX.padded(
            inputs,
            widths: [.init(0), .init((leftPadding, rightPadding)), .init(0)]
        )
        let memory = fsmnBlock(padded)
        return memory + inputs
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.shape[0]
        let time = x.shape[1]

        let qkv = linearQKV(x)
        let split = MLX.split(qkv, parts: 3, axis: -1)

        let fsmnMemory = forwardFSMN(split[2])

        let qHeads = split[0].reshaped([batch, time, heads, dK]).transposed(0, 2, 1, 3)
        let kHeads = split[1].reshaped([batch, time, heads, dK]).transposed(0, 2, 1, 3)
        let vHeads = split[2].reshaped([batch, time, heads, dK]).transposed(0, 2, 1, 3)

        let attOut = MLXFast.scaledDotProductAttention(
            queries: qHeads,
            keys: kHeads,
            values: vHeads,
            scale: 1.0 / sqrt(Float(dK)),
            mask: nil
        )

        var merged = attOut.transposed(0, 2, 1, 3).reshaped([batch, time, nFeat])
        merged = linearOut(merged)
        return merged + fsmnMemory
    }
}

final class PuncEncoderLayerSANM: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: PuncMultiHeadedAttentionSANM
    @ModuleInfo(key: "feed_forward") var feedForward: PuncPositionwiseFeedForward
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm

    init(size: Int, heads: Int, linearUnits: Int, kernelSize: Int, sanmShift: Int) {
        self._selfAttn.wrappedValue = PuncMultiHeadedAttentionSANM(
            nHead: heads, inFeat: size, nFeat: size,
            kernelSize: kernelSize, sanmShift: sanmShift)
        self._feedForward.wrappedValue = PuncPositionwiseFeedForward(
            idim: size, hiddenUnits: linearUnits)
        self._norm1.wrappedValue = LayerNorm(dimensions: size)
        self._norm2.wrappedValue = LayerNorm(dimensions: size)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // normalize_before = true
        var y = x + selfAttn(norm1(x))
        y = y + feedForward(norm2(y))
        return y
    }
}

final class PuncSANMEncoder: Module {
    let pe: PuncSinusoidalPositionEncoder

    @ModuleInfo(key: "encoders") var encoders: [PuncEncoderLayerSANM]
    @ModuleInfo(key: "after_norm") var afterNorm: LayerNorm

    init(config: CTTransformerPunctConfig) {
        self.pe = PuncSinusoidalPositionEncoder(dModel: config.embedDim)
        self._encoders.wrappedValue = (0..<config.numBlocks).map { _ in
            PuncEncoderLayerSANM(
                size: config.embedDim,
                heads: config.attentionHeads,
                linearUnits: config.linearUnits,
                kernelSize: config.kernelSize,
                sanmShift: config.sanmShift)
        }
        self._afterNorm.wrappedValue = LayerNorm(dimensions: config.embedDim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var hidden = pe(x)
        for layer in encoders {
            hidden = layer(hidden)
        }
        return afterNorm(hidden)
    }
}
