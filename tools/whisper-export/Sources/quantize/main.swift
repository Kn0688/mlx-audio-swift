import Foundation
import MLX
import MLXAudioCore
import MLXAudioSTT
import MLXNN

func err(_ s: String) {
    FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

// quantize <out_dir> [encoder_bits=8] [decoder_bits=4] [group=64] [model_dir_or_repo=mlx-community/whisper-medium-mlx]
// Loads the model, applies MLX weight-only quantization to Linear layers —
// encoder at encoder_bits, decoder at decoder_bits (mirrors the sherpa-onnx
// deployment recipe of an int8 encoder + int4 decoder; pass the same bits
// twice for uniform quantization). The decoder token embedding is quantized
// at decoder_bits as well: it doubles as the logits projection (tied
// weights), which is the single largest per-step weight transfer during
// decoding. Conv1d (encoder stem) and LayerNorm are left untouched.
// Decoder layers are recorded as per-layer overrides in config.json's
// "quantization" object (the interleaved form BaseConfiguration understands),
// and model.safetensors + config.json + tokenizer assets are written into
// out_dir, ready for WhisperModel.fromDirectory / STT.loadModel.

let args = CommandLine.arguments
guard args.count >= 2 else {
    err("usage: quantize <out_dir> [encoder_bits] [decoder_bits] [group_size] [model_dir_or_repo]")
    exit(1)
}
let outDir = args[1]
let encoderBits = args.count > 2 ? Int(args[2])! : 8
let decoderBits = args.count > 3 ? Int(args[3])! : 4
let group = args.count > 4 ? Int(args[4])! : 64
let modelArg = args.count > 5 ? args[5] : "mlx-community/whisper-medium-mlx"

let auxFiles = [
    "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt",
    "normalizer.json", "preprocessor_config.json",
]

do {
    // Accept either a local directory (e.g. a manually downloaded snapshot)
    // or a HuggingFace repo id resolved through the hub cache.
    var isDir: ObjCBool = false
    let isLocalDir = FileManager.default.fileExists(atPath: modelArg, isDirectory: &isDir)
        && isDir.boolValue
    let sourceDir: URL
    let model: WhisperModel
    if isLocalDir {
        sourceDir = URL(fileURLWithPath: modelArg)
        err("loading \(sourceDir.path) ...")
        model = try await WhisperModel.fromDirectory(sourceDir)
    } else {
        err("loading \(modelArg) ...")
        model = try await WhisperModel.fromPretrained(modelArg)
        sourceDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(
                ".cache/huggingface/hub/mlx-audio/"
                    + modelArg.replacingOccurrences(of: "/", with: "_"))
    }

    err("quantizing: encoder_bits=\(encoderBits) decoder_bits=\(decoderBits) group_size=\(group)")
    // Only quantize Linear layers whose input dim is divisible by the group
    // size, plus the tied decoder token embedding (the logits projection).
    // Decoder layers get decoder_bits; everything else encoder_bits.
    var decoderQuantizedPaths: [String] = []
    quantize(model: model) { path, module in
        let isTiedEmbedding = module is Embedding && path.hasSuffix("decoder.embed_tokens")
        let inputDim: Int
        if let linear = module as? Linear {
            inputDim = linear.weight.shape[1]
        } else if isTiedEmbedding, let embedding = module as? Embedding {
            inputDim = embedding.weight.shape[1]
        } else {
            return nil
        }
        guard inputDim % group == 0 else { return nil }
        if path.hasPrefix("model.decoder") {
            decoderQuantizedPaths.append(path)
            return (groupSize: group, bits: decoderBits, mode: .affine)
        }
        return (groupSize: group, bits: encoderBits, mode: .affine)
    }
    eval(model)

    let params = model.parameters().flattened()
    var arrays: [String: MLXArray] = [:]
    arrays.reserveCapacity(params.count)
    for (key, value) in params {
        arrays[key] = value
    }

    try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
    let outURL = URL(fileURLWithPath: outDir)
    try save(arrays: arrays, url: outURL.appendingPathComponent("model.safetensors"))

    for f in auxFiles {
        let src = sourceDir.appendingPathComponent(f)
        if FileManager.default.fileExists(atPath: src.path) {
            try FileManager.default.copyItem(at: src, to: outURL.appendingPathComponent(f))
        }
    }
    let configData = try Data(contentsOf: sourceDir.appendingPathComponent("config.json"))
    var obj = try JSONSerialization.jsonObject(with: configData) as! [String: Any]
    var quantization: [String: Any] = ["group_size": group, "bits": encoderBits]
    if decoderBits != encoderBits {
        // Interleaved per-layer overrides, decoded by BaseConfiguration /
        // WhisperQuantizationConfig at load time.
        for path in decoderQuantizedPaths.sorted() {
            quantization[path] = ["group_size": group, "bits": decoderBits]
        }
    }
    obj["quantization"] = quantization
    try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted])
        .write(to: outURL.appendingPathComponent("config.json"))

    let size = try FileManager.default.attributesOfItem(
        atPath: outURL.appendingPathComponent("model.safetensors").path)[.size] as! Int
    err("done: \(arrays.count) tensors, model.safetensors \(size / 1_000_000) MB -> \(outDir)")
} catch {
    err("FATAL: \(error)")
    exit(1)
}
