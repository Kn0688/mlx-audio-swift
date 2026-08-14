import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// quantize <out_dir> [bits=8] [group=64] [repo=mlx-community/parakeet-tdt-0.6b-v3]
// Loads the model (bf16), applies MLX weight-only quantization to all
// Linear/Embedding layers, writes model.safetensors + patched config.json +
// tokenizer files into out_dir, ready for STT.loadModel.

let args = CommandLine.arguments
guard args.count >= 2 else {
    err("usage: quantize <out_dir> [bits] [group_size] [repo]")
    exit(1)
}
let outDir = args[1]
let bits = args.count > 2 ? Int(args[2])! : 8
let group = args.count > 3 ? Int(args[3])! : 64
let repo = args.count > 4 ? args[4] : "mlx-community/parakeet-tdt-0.6b-v3"

do {
    err("loading \(repo) ...")
    let model = try await STT.loadModel(modelRepo: repo)
    guard let module = model as? Module else {
        err("model is not a Module")
        exit(1)
    }
    err("quantizing: bits=\(bits) group_size=\(group)")
    quantize(model: module, groupSize: group, bits: bits)
    eval(module)

    let params = module.parameters().flattened()
    var arrays: [String: MLXArray] = [:]
    arrays.reserveCapacity(params.count)
    for (key, value) in params {
        arrays[key] = value
    }

    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    let outURL = URL(fileURLWithPath: outDir)
    try save(arrays: arrays, url: outURL.appendingPathComponent("model.safetensors"))

    let cacheDir = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(
            ".cache/huggingface/hub/mlx-audio/" + repo.replacingOccurrences(of: "/", with: "_"))
    for f in ["tokenizer.model", "vocab.txt"] {
        try FileManager.default.copyItem(
            at: cacheDir.appendingPathComponent(f),
            to: outURL.appendingPathComponent(f))
    }
    let configData = try Data(contentsOf: cacheDir.appendingPathComponent("config.json"))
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
