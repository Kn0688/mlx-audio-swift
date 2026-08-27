import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// fp16cast <out_dir> [model_dir_or_repo=mlx-community/SenseVoiceSmall]
// Loads the model, casts every float32 parameter to float16, and writes
// model.safetensors + config.json + am.mvn + the SentencePiece *.model
// tokenizer into out_dir. No "quantization" object is written — the model
// follows the weight dtype at runtime (SenseVoiceModel casts activations
// to float16 when the ctc_lo weight is fp16).

let args = CommandLine.arguments
guard args.count >= 2 else {
    err("usage: fp16cast <out_dir> [model_dir_or_repo]")
    exit(1)
}
let outDir = args[1]
let modelArg = args.count > 2 ? args[2] : "mlx-community/SenseVoiceSmall"

do {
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

    err("casting to fp16 ...")
    var arrays: [String: MLXArray] = [:]
    for (key, value) in model.parameters().flattened() {
        // cmvnMeans/cmvnIstd are runtime assets (loaded from am.mvn), not
        // checkpoint weights — saving them would break `verify: .all` on load.
        if key == "cmvnMeans" || key == "cmvnIstd" { continue }
        var v = value
        // fsmn_block.weight lives transposed inside the model; write it back
        // in checkpoint layout so load-time sanitize() transposes it again.
        if key.contains("fsmn_block.weight"), v.ndim == 3 {
            v = v.transposed(0, 2, 1)
        }
        arrays[key] = v.dtype == .float32 ? v.asType(.float16) : v
    }
    eval(arrays.values.map { $0 })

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
    try FileManager.default.copyItem(
        at: sourceDir.appendingPathComponent("config.json"),
        to: outURL.appendingPathComponent("config.json"))

    let size = try FileManager.default.attributesOfItem(
        atPath: outURL.appendingPathComponent("model.safetensors").path)[.size] as! Int
    err("done: \(arrays.count) tensors, model.safetensors \(size / 1_000_000) MB -> \(outDir)")
} catch {
    err("FATAL: \(error)")
    exit(1)
}
