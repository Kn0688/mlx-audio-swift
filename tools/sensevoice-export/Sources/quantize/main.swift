import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// quantize <out_dir> [bits=8] [group=64] [model_dir_or_repo=mlx-community/SenseVoiceSmall]
// Loads the model, applies MLX weight-only quantization to all eligible
// Linear layers (uniform bits), and writes model.safetensors + config.json
// (with a flat "quantization" object) + am.mvn + the SentencePiece *.model
// tokenizer into out_dir, ready for SenseVoiceModel.fromDirectory /
// STT.loadModel. Embedding, conv (FSMN block) and LayerNorm weights are left
// untouched.

let args = CommandLine.arguments
guard args.count >= 2 else {
    err("usage: quantize <out_dir> [bits] [group_size] [model_dir_or_repo]")
    exit(1)
}
let outDir = args[1]
let bits = args.count > 2 ? Int(args[2])! : 8
let group = args.count > 3 ? Int(args[3])! : 64
let modelArg = args.count > 4 ? args[4] : "mlx-community/SenseVoiceSmall"

do {
    // Accept either a local directory (e.g. a manually downloaded snapshot)
    // or a HuggingFace repo id resolved through the hub cache.
    var isDir: ObjCBool = false
    let isLocalDir = FileManager.default.fileExists(atPath: modelArg, isDirectory: &isDir)
        && isDir.boolValue
    let sourceDir: URL
    let model: SenseVoiceModel
    if isLocalDir {
        sourceDir = URL(fileURLWithPath: modelArg)
        err("loading \(sourceDir.path) ...")
        model = try SenseVoiceModel.fromDirectory(sourceDir)
    } else {
        err("loading \(modelArg) ...")
        model = try await SenseVoiceModel.fromPretrained(modelArg)
        sourceDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/mlx-audio/"
                    + modelArg.replacingOccurrences(of: "/", with: "_"))
    }

    err("quantizing: bits=\(bits) group_size=\(group)")
    // Only quantize Linear layers whose input dim is divisible by the group
    // size; everything else (LayerNorm, FSMN conv weights, biases) stays
    // full precision.
    quantize(model: model) { _, module in
        guard let linear = module as? Linear, linear.weight.shape[1] % group == 0 else {
            return nil
        }
        return (groupSize: group, bits: bits, mode: .affine)
    }
    eval(model)

    let params = model.parameters().flattened()
    var arrays: [String: MLXArray] = [:]
    arrays.reserveCapacity(params.count)
    for (key, value) in params {
        // cmvnMeans/cmvnIstd are runtime assets (loaded from am.mvn), not
        // checkpoint weights — saving them would break `verify: .all` on load.
        if key == "cmvnMeans" || key == "cmvnIstd" { continue }
        // fsmn_block.weight lives transposed inside the model; write it back
        // in checkpoint layout so load-time sanitize() transposes it again.
        if key.contains("fsmn_block.weight"), value.ndim == 3 {
            arrays[key] = value.transposed(0, 2, 1)
            continue
        }
        arrays[key] = value
    }

    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    let outURL = URL(fileURLWithPath: outDir)
    try save(arrays: arrays, url: outURL.appendingPathComponent("model.safetensors"))

    // Assets: CMVN stats + SentencePiece tokenizer model.
    let assets = try FileManager.default.contentsOfDirectory(atPath: sourceDir.path)
        .filter { $0.hasSuffix(".mvn") || $0.hasSuffix(".model") }
    for f in assets {
        try FileManager.default.copyItem(
            at: sourceDir.appendingPathComponent(f),
            to: outURL.appendingPathComponent(f))
    }

    let configData = try Data(contentsOf: sourceDir.appendingPathComponent("config.json"))
    var obj = try JSONSerialization.jsonObject(with: configData) as! [String: Any]
    obj["quantization"] = ["group_size": group, "bits": bits]
    try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted])
        .write(to: outURL.appendingPathComponent("config.json"))

    let size = try FileManager.default.attributesOfItem(
        atPath: outURL.appendingPathComponent("model.safetensors").path)[.size] as! Int
    err("done: \(arrays.count) tensors, model.safetensors \(size / 1_000_000) MB -> \(outDir)")
} catch {
    err("FATAL: \(error)")
    exit(1)
}
