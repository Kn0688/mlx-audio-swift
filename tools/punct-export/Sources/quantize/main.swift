import Foundation
import MLX
import MLXAudioCore
import MLXAudioPunct
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// quantize <out_dir> [bits=8] [group=64] <model_dir>
// Loads an fp32 CT-Transformer punctuation model, applies MLX weight-only
// int8 quantization to all eligible Linear layers plus the token Embedding,
// and writes model.safetensors + config.json (with a flat "quantization"
// object) + tokens.json into out_dir, ready for
// CTTransformerPunctModel.fromDirectory. LayerNorm and FSMN conv weights
// stay full precision.

let args = CommandLine.arguments
guard args.count >= 2 else {
    err("usage: quantize <out_dir> [bits] [group_size] <model_dir>")
    exit(1)
}
let outDir = args[1]
let bits = args.count > 2 ? Int(args[2])! : 8
let group = args.count > 3 ? Int(args[3])! : 64
let modelArg = args.count > 4 ? args[4] : "out/fp32"

do {
    let sourceDir = URL(fileURLWithPath: modelArg)
    err("loading \(sourceDir.path) ...")
    let model = try CTTransformerPunctModel.fromDirectory(sourceDir)

    err("quantizing: bits=\(bits) group_size=\(group)")
    quantize(model: model) { _, module in
        // Only quantize Linear layers whose input dim is divisible by the
        // group size; Embedding is always quantized.
        if let linear = module as? Linear {
            guard linear.weight.shape[1] % group == 0 else { return nil }
            return (groupSize: group, bits: bits, mode: .affine)
        }
        if module is Embedding {
            return (groupSize: group, bits: bits, mode: .affine)
        }
        return nil
    }
    eval(model)

    var arrays: [String: MLXArray] = [:]
    for (key, value) in model.parameters().flattened() {
        // fsmn_block.weight lives transposed inside the model; write it back
        // in checkpoint layout so load-time sanitize() transposes it again.
        if key.contains("fsmn_block.weight"), value.ndim == 3 {
            arrays[key] = value.transposed(0, 2, 1)
        } else {
            arrays[key] = value
        }
    }

    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    let outURL = URL(fileURLWithPath: outDir)
    try save(arrays: arrays, url: outURL.appendingPathComponent("model.safetensors"))

    // config.json with a flat "quantization" object for the load-time
    // QuantizedLinear/QuantizedEmbedding instantiation predicate.
    let configURL = sourceDir.appendingPathComponent("config.json")
    var config = try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as! [String: Any]
    config["quantization"] = ["group_size": group, "bits": bits]
    let data = try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: outURL.appendingPathComponent("config.json"))

    try FileManager.default.copyItem(
        at: sourceDir.appendingPathComponent("tokens.json"),
        to: outURL.appendingPathComponent("tokens.json"))

    let size = try FileManager.default.attributesOfItem(
        atPath: outURL.appendingPathComponent("model.safetensors").path)[.size] as! Int
    err("done: \(arrays.count) tensors, model.safetensors \(size / 1_000_000) MB -> \(outDir)")
} catch {
    err("error: \(error)")
    exit(1)
}
