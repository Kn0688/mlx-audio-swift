import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// dumpenc <model_dir> <wav> <out_prefix>
// Dumps the fbank features (post-CMVN) and the encoder output for one wav
// as .npy files (<out_prefix>_fbank.npy [1,T,80] fp32,
// <out_prefix>_enc.npy [1,T',dModel] fp32). Used to cross-check the PyTorch /
// CoreML encoder against the MLX encoder on identical inputs.

let args = CommandLine.arguments
guard args.count >= 4 else {
    err("usage: dumpenc <model_dir> <wav> <out_prefix>")
    exit(1)
}
let modelDir = args[1]
let wavPath = args[2]
let outPrefix = args[3]

func writeNpy(_ array: MLXArray, path: String) throws {
    let a = array.asType(.float32)
    eval(a)
    let shape = a.shape
    let shapeStr = shape.count == 1
        ? "(\(shape[0]),)"
        : "(" + shape.map(String.init).joined(separator: ", ") + ")"
    var header = "{'descr': '<f4', 'fortran_order': False, 'shape': \(shapeStr), }"
    // Magic: literal 0x93 byte + "NUMPY" (a Swift "\u{93}" string would
    // UTF-8-encode to TWO bytes and corrupt the header).
    let magic: [UInt8] = [0x93] + Array("NUMPY".utf8)
    let version: [UInt8] = [1, 0]
    let padLen = 16 - ((magic.count + version.count + 2 + header.count + 1) % 16)
    header += String(repeating: " ", count: padLen % 16) + "\n"
    var data = Data()
    data.append(contentsOf: magic)
    data.append(contentsOf: version)
    var headerLen = UInt16(header.count).littleEndian
    data.append(Data(bytes: &headerLen, count: 2))
    data.append(header.data(using: .utf8)!)
    let floats = a.asArray(Float.self)
    data.append(floats.withUnsafeBytes { Data($0) })
    try data.write(to: URL(fileURLWithPath: path))
}

do {
    err("loading model \(modelDir) ...")
    let model = try FireRedASR2Model.fromDirectory(URL(fileURLWithPath: modelDir))
    let (sr, audio) = try loadAudioArray(from: URL(fileURLWithPath: wavPath))
    err("audio: \(audio.shape[0]) samples @ \(sr) Hz")

    var features = FireRedASR2Audio.extractFbank(audio)
    if let means = model.cmvnMeans, let istd = model.cmvnIstd {
        features = FireRedASR2Audio.applyCMVN(features, means: means, istd: istd)
    }
    let batched = features.expandedDimensions(axis: 0)
    let encOut = model.encode(batched)
    eval(encOut)
    err("fbank \(batched.shape) -> enc \(encOut.shape)")

    try writeNpy(batched, path: outPrefix + "_fbank.npy")
    try writeNpy(encOut, path: outPrefix + "_enc.npy")

    // Intermediate stages for cross-implementation bisection:
    // after Conv2d subsampling and after encoder layer 0.
    let encoder = model.encoder
    let padRight = MLXArray.zeros(
        [batched.shape[0], encoder.inputPreprocessor.context - 1, batched.shape[2]],
        type: Float.self
    )
    let padded = MLX.concatenated([batched, padRight], axis: 1)
    let sub = encoder.inputPreprocessor(padded)
    eval(sub)
    try writeNpy(sub, path: outPrefix + "_sub.npy")
    let posEmb = encoder.positionalEncoding(sub)
    let bdIdx = FireRedASR2RelPosMultiHeadAttention.relShiftIndices(sub.shape[1])
    let layer0 = encoder.layerStack[0](sub, posEmb: posEmb, bdIndices: bdIdx)
    eval(layer0)
    try writeNpy(layer0, path: outPrefix + "_layer0.npy")
    err("wrote sub/layer0 intermediates")
    err("wrote \(outPrefix)_fbank.npy / \(outPrefix)_enc.npy")
} catch {
    err("FATAL: \(error)")
    exit(1)
}
